"""Select the population NPZ and checkpoint metadata as one unit."""
from pathlib import Path
import hashlib
import json


def check_reference(report):
    """Require the original held-out design and the matched 128-input panel."""
    for label, (targets, sources, overlap) in {'IR-24h': (453, 1062, 106),
                                               'IR-1week': (187, 657, 73)}.items():
        s = report['validation'][label]
        if (s['unique_targets'], s['draws'], s['unique_sources'], s['matched_sources'],
                s['checked_features']) != (targets, 5 * targets, sources, overlap, 2498):
            raise ValueError(f'Unexpected population or reference coverage for {label}')
        if not (s['rmse'] <= 0.012 and s['max_abs'] <= 0.12 and s['min_pearson'] >= 0.998):
            raise ValueError(f'Prediction discrepancies exceed attention adapter tolerances for {label}')


def _check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Replay does not match the supplied {path.name}")


def add_population_args(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scgenept-mmd-export", type=Path,
                        help="Directory produced by export_population_mmd.py for epoch 57")
    source.add_argument("--original-exports", action="store_true",
                        help="Reproduce the historical population analysis with epoch 28")


def population_source(run, replay):
    if replay is None or run.name != "scGenePT_MMD_adamson_Nov02-051548_34000":
        return run
    report = json.loads((replay / "population_replay.json").read_text())
    selected = json.loads((replay / "checkpoint_selection.json").read_text())
    if (report["run"] != run.name or report["epoch"] != 57 or report["selection_metric"] != "mmd"
            or report["mmd_weight"] != 0.1 or selected["selection_metric"] != "mmd"
            or selected["selected_epoch"] != 57 or selected["best_epochs"]["mmd"] != 57):
        raise ValueError("Expected the MMD-selected scGenePT population export from epoch 57")
    if report["checkpoint"] != "best_mmd_model.pt":
        raise ValueError("Unexpected checkpoint for epoch 57")
    check_reference(report)
    _check_file(run / report["checkpoint"], report["sha256"])
    _check_file(replay / "test_results.npz", report["predictions_sha256"])
    return replay
