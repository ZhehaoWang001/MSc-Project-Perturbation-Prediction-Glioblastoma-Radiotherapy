"""Read the Myriad exports and reconstruct the two native prediction paths."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import torch


RUNS = {
    "scgpt_mmd": "v13_regularise_34037",
    "scgenept_mmd": "scGenePT_MMD_adamson_Nov02-051548_34000",
}
CONDITIONS = ("ctrl", "IR-24h", "IR-1week")
CHECKPOINT_METRICS = ("exported", "mmd", "pearson_delta")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(path: Path, split: str) -> pd.DataFrame:
    table = pd.read_csv(path / f"{split}_metadata.csv").rename(columns={"Unnamed: 0": "cell_id"})
    columns = ["cell_id", "Sample", "condition", "cell_type"]
    if missing := set(columns) - set(table.columns):
        raise ValueError(f"{path.name}/{split}: metadata missing {sorted(missing)}")
    if table[columns].isna().any().any() or not table["cell_id"].is_unique:
        raise ValueError(f"{path.name}/{split}: missing metadata or duplicate nucleus IDs")
    table[columns] = table[columns].astype(str)
    unknown = set(table["condition"]) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"{path.name}/{split}: unrecognised condition labels {sorted(unknown)}")
    return table


def _mask(path: Path, width: int) -> np.ndarray:
    mask = np.load(path, allow_pickle=False)
    if mask.shape != (width,) or mask.dtype != np.bool_:
        raise ValueError(f"Expected a boolean vector with {width} entries in {path}")
    return mask


def _read_state(checkpoint: Path) -> dict[str, torch.Tensor]:
    import torch

    state = torch.load(str(checkpoint), weights_only=True, map_location="cpu", mmap=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict) or not state or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor)
        for name, tensor in state.items()
    ):
        raise ValueError(f"{checkpoint} does not contain a model state dictionary")
    if all(name.startswith("module.") for name in state):
        state = {name.removeprefix("module."): tensor for name, tensor in state.items()}
    return state


@dataclass
class Run:
    key: str
    path: Path
    metadata: pd.DataFrame
    expression: np.ndarray
    genes: tuple[str, ...]
    gene_ids: np.ndarray
    biological: np.ndarray
    valid_biological: np.ndarray
    checkpoint: Path
    selection_metric: str
    selected_epoch: int
    mmd_weight: float
    run_args: dict
    condition_positions: dict[str, int]
    _device_gene_ids: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    @property
    def family(self) -> str:
        return self.key.split("_", 1)[0]

    def build_model(self, device: str | torch.device) -> torch.nn.Module:
        state = _read_state(self.checkpoint)
        if self.family == "scgpt":
            from scgpt.model import TransformerGenerator

            config = json.loads((self.path / "args.json").read_text())
            vocab = json.loads((self.path / "vocab.json").read_text())
            if any(vocab.get(gene) != token for gene, token in zip(self.genes, self.gene_ids)):
                raise ValueError(f"Exported gene IDs disagree with the run vocabulary in {self.path}")
            model = TransformerGenerator(
                len(vocab), config["embsize"], config["nheads"], config["d_hid"], config["nlayers"],
                nlayers_cls=config["n_layers_cls"], n_cls=1, vocab=vocab, dropout=0,
                pad_token="<pad>", pad_value=0, pert_pad_id=0, use_fast_transformer=False,
            )
        else:
            if __package__:
                from .scgenept_model import GOAllScGenePT
            else:
                from scgenept_model import GOAllScGenePT

            pad_ids = np.unique(self.gene_ids[self.biological & ~self.valid_biological])
            if len(pad_ids) != 1:
                raise ValueError(f"Expected one shared vocabulary padding ID, found {pad_ids}")
            go_lookup = state["gopt_encoder_f.embedding.weight"]
            if int(self.gene_ids.max()) >= go_lookup.shape[0]:
                raise ValueError("Exported token ID exceeds the checkpoint GO lookup table")
            model = GOAllScGenePT(go_lookup, int(pad_ids[0]))
        model.load_state_dict(state, strict=True)
        return model.to(device=device).float().eval()

    def forward(self, model: torch.nn.Module, values: torch.Tensor, label: str) -> torch.Tensor:
        """Predict on held-out control profiles using the requested model flag."""
        import torch

        if label not in CONDITIONS:
            raise ValueError(f"Unknown condition {label!r}")
        if values.ndim != 2 or values.shape[1] != len(self.genes):
            raise ValueError("Forward requires [batch, native feature positions]")
        device = str(values.device)
        if device not in self._device_gene_ids:
            self._device_gene_ids[device] = torch.as_tensor(
                self.gene_ids, dtype=torch.long, device=values.device
            )
        gene_ids = self._device_gene_ids[device].expand(values.shape[0], -1)
        flags = torch.zeros_like(values, dtype=torch.long)
        if label != "ctrl":
            flags[:, self.condition_positions[label]] = 1
        # Both native evaluation paths use the full sequence and all-false key
        # mask, including scGenePT vocabulary-missing positions. Filter those
        # positions in the reported network after the forward.
        key_mask = torch.zeros_like(values, dtype=torch.bool)
        return model(gene_ids, values, flags, src_key_padding_mask=key_mask)["mlm_output"]

    def go_prior(self, model: torch.nn.Module, positions: np.ndarray) -> np.ndarray | None:
        """Projected GO embeddings after the GO encoder, without other inputs."""
        if self.family != "scgenept":
            return None

        import torch

        device = next(model.parameters()).device
        ids = torch.as_tensor(self.gene_ids[positions], dtype=torch.long, device=device)
        with torch.inference_mode():
            return model.gopt_encoder_f(ids).float().cpu().numpy()

    def verify_export(self, model: torch.nn.Module) -> dict:
        """Compare the declared checkpoint with native prediction export rows."""
        import torch

        if self.selection_metric != self.run_args["selection_metric"]:
            return {
                "status": "no_native_export_for_checkpoint",
                "tested": False,
            }

        with np.load(self.path / "test_results.npz", allow_pickle=False) as export:
            labels = export["pert_cat"].astype(str)
            if self.family == "scgpt":
                rows = _sample_export_rows(labels, CONDITIONS, (0,))
                indexed = pd.Index(self.metadata["row_id"])
                if not indexed.is_unique:
                    raise ValueError("scGPT metadata row IDs are not unique")
                source = indexed.get_indexer(export["source_row_id"][rows])
                target = indexed.get_indexer(export["row_id"][rows])
                if np.any(source < 0) or np.any(target < 0):
                    raise ValueError("scGPT export source or target row ID missing from test metadata")
            else:
                rows = _sample_export_rows(labels, CONDITIONS[1:], (0, 1, 101))
                source, target = self._replay_genept_test_graphs(labels, rows)
            prediction = export["pred"]
            if prediction.shape != (len(labels), len(self.genes)):
                raise ValueError("Saved native predictions do not match export labels and gene positions")
            expected = prediction[np.ix_(rows, self.valid_biological)]
            truth = export["truth"][np.ix_(rows, self.valid_biological)]

        if not np.isfinite(expected).all():
            raise ValueError("Sampled native predictions contain non-finite values")
        if not np.array_equal(truth, self.expression[np.ix_(target, self.valid_biological)]):
            raise ValueError("Sampled native targets disagree with the test expression export")
        if not self.metadata.iloc[source]["condition"].eq("ctrl").all():
            raise ValueError("Predicted source rows are not held-out controls")
        if not np.array_equal(self.metadata.iloc[target]["condition"].to_numpy(), labels[rows]):
            raise ValueError("Predicted target metadata do not match the native labels")

        device = next(model.parameters()).device

        def forward_rows(indices: np.ndarray) -> np.ndarray:
            outputs = []
            for index, row in zip(indices, rows):
                values = torch.tensor(
                    self.expression[index:index + 1], dtype=torch.float32, device=device
                )
                output = self.forward(model, values, labels[row])
                outputs.append(output.detach().float().cpu().numpy()[0, self.valid_biological])
            return np.stack(outputs)

        with torch.inference_mode():
            actual = forward_rows(source)
            error = actual - expected
            report = {
                "tested": True,
                "status": "completed",
                "native_rows": rows.tolist(),
                "source_cell_ids": self.metadata.iloc[source]["cell_id"].tolist(),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "max_abs": float(np.max(np.abs(error))),
                "min_pearson": float(min(np.corrcoef(a, b)[0, 1] for a, b in zip(actual, expected))),
            }
            report["passed"] = (
                report["rmse"] <= 0.012 and report["max_abs"] <= 0.12 and report["min_pearson"] >= 0.998
            )
            if self.family == "scgenept":
                # The export does not include source IDs. The replay is accepted
                # only if it predicts the export better than a different source.
                different_source = np.flatnonzero(self.metadata["condition"].eq("ctrl"))[-1]
                from_other_source = forward_rows(np.full(len(rows), different_source))
                report["other_control_rmse"] = float(np.sqrt(np.mean((from_other_source - expected) ** 2)))
                report["passed"] &= report["rmse"] < 0.4 * report["other_control_rmse"]
        if not report["passed"]:
            raise RuntimeError(f"{self.key} failed native prediction parity: {report}")
        return report

    def _replay_genept_test_graphs(
        self, labels: np.ndarray, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Reproduce the documented GEARS control draws across train, validation,
        # and test in their original order. This replay is used only for parity.
        rng = np.random.RandomState(42)
        n_draws = int(self.run_args["graph_num_samples"])
        for split in ("train", "val", "test"):
            meta = self.metadata if split == "test" else _metadata(self.path, split)
            condition = meta["condition"].to_numpy()
            controls = np.flatnonzero(condition == "ctrl")
            source, target = [], []
            for label in CONDITIONS[1:]:
                treated = np.flatnonzero(condition == label)
                source.extend(controls[rng.randint(0, len(controls), size=(len(treated), n_draws))].ravel())
                target.extend(np.repeat(treated, n_draws))
        if not np.array_equal(labels, condition[target]):
            raise ValueError("scGenePT export graph ordering does not match replay")
        return np.asarray(source)[rows], np.asarray(target)[rows]


def _sample_export_rows(
    labels: np.ndarray, conditions: tuple[str, ...], positions: tuple[int, ...]
) -> np.ndarray:
    rows = []
    for label in conditions:
        candidates = np.flatnonzero(labels == label)
        if len(candidates) <= max(positions):
            raise ValueError(f"Native export has insufficient rows for {label}")
        rows.extend(candidates[list(positions)])
    return np.asarray(rows)


def load_run(root: Path, key: str, checkpoint_metric: str = "exported", *, run_dir: Path | None = None) -> Run:
    if key not in RUNS:
        raise ValueError(f"Unknown run {key!r}; choose from {', '.join(RUNS)}")
    if checkpoint_metric not in CHECKPOINT_METRICS:
        raise ValueError(f"Unsupported checkpoint metric {checkpoint_metric!r}")

    path = Path(run_dir if run_dir is not None else Path(root) / RUNS[key]).resolve()
    args = json.loads((path / "run_args.json").read_text())
    selection = json.loads((path / "checkpoint_selection.json").read_text())
    weight = float(args["mmd_weight"])
    if weight != 0.1:
        raise ValueError(f"{key}: expected MMD weight 0.1, got {weight}")
    exported_metric = selection["selection_metric"]
    if args["selection_metric"] != exported_metric:
        raise ValueError(f"{key}: run args and export disagree on checkpoint selection metric")
    metric = exported_metric if checkpoint_metric == "exported" else checkpoint_metric
    checkpoint = path / ("best_model.pt" if metric == exported_metric else f"best_{metric}_model.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    genes = tuple(json.loads((path / "gene_names.json").read_text()))
    gene_ids = np.load(path / "gene_ids.npy", allow_pickle=False)
    if not genes or gene_ids.shape != (len(genes),) or gene_ids.dtype.kind not in "iu" or int(gene_ids.min()) < 0:
        raise ValueError(f"{key}: invalid native gene ID array")
    if not all(isinstance(gene, str) and gene for gene in genes):
        raise ValueError(f"{key}: invalid native gene names")
    biological = _mask(path / "biological_gene_mask.npy", len(genes))
    if key.startswith("scgenept"):
        if (
            args.get("model_type") != "scgenept_go_all_gpt_concat"
            or args.get("use_fast_transformer", True)
            or args.get("include_zero_gene") != "all"
        ):
            raise ValueError(f"{key}: unsupported scGenePT architecture or inference configuration")
        valid_biological = _mask(path / "distribution_gene_mask.npy", len(genes))
        if np.any(valid_biological & ~biological):
            raise ValueError(f"{key}: non-biological positions in distribution gene mask")
    else:
        if args.get("fast_transformer", True):
            raise ValueError(f"{key}: this scGPT adapter requires the standard transformer")
        valid_biological = biological.copy()
    if not valid_biological.any():
        raise ValueError(f"{key}: no usable biological positions")

    condition_positions = {label: genes.index(label) for label in CONDITIONS[1:]}
    if (
        any(genes.count(label) != 1 for label in condition_positions)
        or set(np.flatnonzero(~biological)) != set(condition_positions.values())
    ):
        raise ValueError(f"{key}: unexpected condition-token positions or biological mask")
    metadata = _metadata(path, "test")
    expression = np.load(path / "test_expression.npy", allow_pickle=False, mmap_mode="r")
    if expression.shape != (len(metadata), len(genes)) or expression.dtype.kind != "f":
        raise ValueError(f"{key}: expression, metadata and native feature positions disagree")
    control_rows = np.flatnonzero(metadata["condition"].eq("ctrl"))
    if not len(control_rows) or np.any(expression[np.ix_(control_rows, ~biological)] != 0):
        raise ValueError(f"{key}: expected held-out control profiles with zero-valued condition tokens")

    return Run(
        key=key, path=path, metadata=metadata, expression=expression, genes=genes, gene_ids=gene_ids,
        biological=biological, valid_biological=valid_biological, checkpoint=checkpoint,
        selection_metric=metric, selected_epoch=int(selection["best_epochs"][metric]),
        mmd_weight=weight, run_args=args, condition_positions=condition_positions,
    )
