"""Adaptive tuning code retained from the original Louvain notebook."""

from dataclasses import dataclass, field
import hashlib
from itertools import combinations
from typing import Sequence

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, silhouette_score


@dataclass
class LouvainAnalysisConfig:
    """Configuration for the notebook's checkpoint-aligned Louvain workflow."""

    seed: int = 42
    neighbor_grid: Sequence[int] = field(default_factory=lambda: (10, 15, 20, 30, 50))
    louvain_resolution_grid: Sequence[float] = field(
        default_factory=lambda: (
            0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0,
            2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 40.0,
        )
    )
    tuning_seeds: Sequence[int] = field(default_factory=lambda: (7, 19, 42, 73, 101))
    min_program_size: int = 5
    min_fraction_genes_in_programs: float = 0.90
    max_largest_program_fraction: float = 0.20
    seed_plateau_tolerance: float = 0.03
    local_plateau_tolerance: float = 0.03
    silhouette_sample_size: int = 1000



def build_embedding_programs_louvain(
    config: LouvainAnalysisConfig,
    embedding_result: dict,
) -> dict:
    """Tune Louvain partitions on Scanpy cosine-neighbour graphs.

    The partition is selected by reproducibility across random seeds, continuity
    across adjacent hyperparameters, and cosine silhouette.  Program count and
    pathway annotations are deliberately excluded from selection.
    """

    import scanpy as sc

    embeddings = np.asarray(embedding_result["embeddings"], dtype=np.float32)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    features = embedding_result["eligible_features"].copy().reset_index(drop=True)
    n_nodes = len(features)
    tune_seeds = tuple(sorted(int(seed) for seed in config.tuning_seeds))
    neighbor_grid = tuple(sorted({min(int(k), n_nodes - 1) for k in config.neighbor_grid}))
    resolution_grid = tuple(sorted({float(r) for r in config.louvain_resolution_grid}))

    rng = np.random.default_rng(config.seed)
    silhouette_n = min(int(config.silhouette_sample_size), n_nodes)
    silhouette_indices = np.sort(rng.choice(n_nodes, size=silhouette_n, replace=False))
    sampled_embeddings = embeddings[silhouette_indices]
    sampled_distances = 1.0 - np.clip(sampled_embeddings @ sampled_embeddings.T, -1.0, 1.0)
    np.fill_diagonal(sampled_distances, 0.0)

    def best_program_jaccards(reference: np.ndarray, comparison: np.ndarray) -> dict[str, float]:
        """Best comparison-program Jaccard for every reference program."""

        ref_codes, ref_labels = pd.factorize(reference, sort=True)
        cmp_codes, _ = pd.factorize(comparison, sort=True)
        overlap = np.zeros((ref_codes.max() + 1, cmp_codes.max() + 1), dtype=np.int32)
        np.add.at(overlap, (ref_codes, cmp_codes), 1)
        ref_sizes = overlap.sum(axis=1, keepdims=True)
        cmp_sizes = overlap.sum(axis=0, keepdims=True)
        union = ref_sizes + cmp_sizes - overlap
        jaccard = np.divide(
            overlap,
            union,
            out=np.zeros_like(overlap, dtype=float),
            where=union > 0,
        )
        return {
            str(label): float(jaccard[index].max())
            for index, label in enumerate(ref_labels)
        }

    tuning_rows = []
    partition_runs: dict[tuple[int, float], dict[int, np.ndarray]] = {}
    medoid_partitions: dict[tuple[int, float], np.ndarray] = {}
    medoid_seeds: dict[tuple[int, float], int] = {}
    connectivities_by_k: dict[int, sparse.csr_matrix] = {}

    for n_neighbors in neighbor_grid:
        gdata = ad.AnnData(X=embeddings.copy())
        gdata.obs_names = features["model_gene"].astype(str).tolist()
        sc.pp.neighbors(
            gdata,
            n_neighbors=n_neighbors,
            use_rep="X",
            metric="cosine",
            random_state=config.seed,
        )
        connectivities = gdata.obsp["connectivities"].tocsr().astype(np.float32)
        connectivities_by_k[n_neighbors] = connectivities.copy()
        graph = nx.from_scipy_sparse_array(
            connectivities,
            create_using=nx.Graph,
            edge_attribute="weight",
        )
        graph.remove_edges_from(nx.selfloop_edges(graph))
        upper_edges = sparse.triu(connectivities, k=1).tocoo()
        total_edge_weight = float(upper_edges.data.sum())

        for resolution in resolution_grid:
            runs: dict[int, np.ndarray] = {}
            for seed in tune_seeds:
                communities = nx.algorithms.community.louvain_communities(
                    graph,
                    weight="weight",
                    resolution=resolution,
                    seed=seed,
                )
                communities = sorted(
                    communities,
                    key=lambda community: (-len(community), min(community)),
                )
                labels = np.full(n_nodes, -1, dtype=int)
                for community_index, community in enumerate(communities):
                    labels[np.fromiter(community, dtype=int)] = community_index
                if (labels < 0).any():
                    raise RuntimeError("Louvain left at least one embedding node unassigned")
                runs[seed] = labels.astype(str)
            grid_key = (n_neighbors, resolution)
            partition_runs[grid_key] = runs

            pair_ari = {
                (first, second): float(adjusted_rand_score(runs[first], runs[second]))
                for first, second in combinations(tune_seeds, 2)
            }
            mean_ari_by_seed = {
                seed: float(
                    np.mean(
                        [
                            pair_ari[tuple(sorted((seed, other)))]
                            for other in tune_seeds
                            if other != seed
                        ]
                    )
                )
                for seed in tune_seeds
            }
            medoid_seed = sorted(
                tune_seeds,
                key=lambda seed: (-mean_ari_by_seed[seed], seed),
            )[0]
            medoid_labels = runs[medoid_seed]
            medoid_seeds[grid_key] = medoid_seed
            medoid_partitions[grid_key] = medoid_labels
            counts = pd.Series(medoid_labels).value_counts().to_numpy(dtype=int)

            program_jaccards = []
            for seed in tune_seeds:
                if seed == medoid_seed:
                    continue
                program_jaccards.extend(
                    best_program_jaccards(medoid_labels, runs[seed]).values()
                )

            sampled_labels = medoid_labels[silhouette_indices]
            try:
                cosine_silhouette = float(
                    silhouette_score(sampled_distances, sampled_labels, metric="precomputed")
                )
            except ValueError:
                cosine_silhouette = np.nan

            within_edge_weight = float(
                upper_edges.data[
                    medoid_labels[upper_edges.row] == medoid_labels[upper_edges.col]
                ].sum()
            )
            pairwise_values = np.fromiter(pair_ari.values(), dtype=float)
            coverage_ge_min = float(
                counts[counts >= int(config.min_program_size)].sum() / n_nodes
            )
            tuning_rows.append(
                {
                    "n_neighbors": n_neighbors,
                    "resolution": resolution,
                    "medoid_seed": medoid_seed,
                    "n_programs": int(len(counts)),
                    "min_size": int(counts.min()),
                    "median_size": float(np.median(counts)),
                    "max_size": int(counts.max()),
                    "largest_program_fraction": float(counts.max() / n_nodes),
                    "fraction_genes_in_programs_size_ge_min": coverage_ge_min,
                    "median_pairwise_seed_ari": float(np.median(pairwise_values)),
                    "q10_pairwise_seed_ari": float(np.quantile(pairwise_values, 0.10)),
                    "min_pairwise_seed_ari": float(pairwise_values.min()),
                    "program_jaccard_median": float(np.median(program_jaccards)),
                    "program_jaccard_q10": float(np.quantile(program_jaccards, 0.10)),
                    "cosine_silhouette": cosine_silhouette,
                    "within_graph_weight_fraction_descriptive": (
                        within_edge_weight / total_edge_weight
                        if total_edge_weight > 0
                        else np.nan
                    ),
                }
            )

    tuning = pd.DataFrame(tuning_rows)
    local_plateau_ari = []
    local_neighbor_count = []
    for row in tuning.itertuples(index=False):
        k_index = neighbor_grid.index(int(row.n_neighbors))
        r_index = resolution_grid.index(float(row.resolution))
        adjacent_keys = []
        if k_index > 0:
            adjacent_keys.append((neighbor_grid[k_index - 1], float(row.resolution)))
        if k_index + 1 < len(neighbor_grid):
            adjacent_keys.append((neighbor_grid[k_index + 1], float(row.resolution)))
        if r_index > 0:
            adjacent_keys.append((int(row.n_neighbors), resolution_grid[r_index - 1]))
        if r_index + 1 < len(resolution_grid):
            adjacent_keys.append((int(row.n_neighbors), resolution_grid[r_index + 1]))
        labels = medoid_partitions[(int(row.n_neighbors), float(row.resolution))]
        adjacent_ari = [
            adjusted_rand_score(labels, medoid_partitions[key])
            for key in adjacent_keys
        ]
        local_plateau_ari.append(float(np.median(adjacent_ari)))
        local_neighbor_count.append(len(adjacent_ari))
    tuning["local_plateau_ari"] = local_plateau_ari
    tuning["local_plateau_neighbor_count"] = local_neighbor_count

    tuning["admissible"] = (
        tuning["fraction_genes_in_programs_size_ge_min"].ge(
            config.min_fraction_genes_in_programs
        )
        & tuning["largest_program_fraction"].le(
            config.max_largest_program_fraction
        )
        & tuning["median_size"].ge(config.min_program_size)
        & tuning["cosine_silhouette"].notna()
    )
    candidates = tuning[tuning["admissible"]].copy()
    if candidates.empty:
        raise RuntimeError(
            "No Louvain setting passed the prespecified coverage, largest-program, "
            "median-size and finite-silhouette constraints"
        )

    seed_cutoff = float(candidates["q10_pairwise_seed_ari"].max()) - float(
        config.seed_plateau_tolerance
    )
    seed_plateau = candidates[candidates["q10_pairwise_seed_ari"] >= seed_cutoff].copy()
    local_cutoff = float(seed_plateau["local_plateau_ari"].max()) - float(
        config.local_plateau_tolerance
    )
    local_plateau = seed_plateau[
        seed_plateau["local_plateau_ari"] >= local_cutoff
    ].copy()
    local_plateau["distance_from_k15"] = (local_plateau["n_neighbors"] - 15).abs()
    chosen_row = local_plateau.sort_values(
        [
            "cosine_silhouette",
            "program_jaccard_median",
            "fraction_genes_in_programs_size_ge_min",
            "resolution",
            "distance_from_k15",
            "n_neighbors",
        ],
        ascending=[False, False, False, True, True, True],
    ).iloc[0]
    chosen_neighbors = int(chosen_row["n_neighbors"])
    chosen_resolution = float(chosen_row["resolution"])
    chosen_seed = int(chosen_row["medoid_seed"])
    tuning["on_seed_stability_plateau"] = (
        tuning["admissible"] & tuning["q10_pairwise_seed_ari"].ge(seed_cutoff)
    )
    tuning["on_local_hyperparameter_plateau"] = (
        tuning["on_seed_stability_plateau"]
        & tuning["local_plateau_ari"].ge(local_cutoff)
    )
    tuning["selected"] = (
        tuning["n_neighbors"].eq(chosen_neighbors)
        & tuning["resolution"].eq(chosen_resolution)
    )

    selected_key = (chosen_neighbors, chosen_resolution)
    selected_runs = partition_runs[selected_key]
    selected_labels = medoid_partitions[selected_key]
    selected_connectivities = connectivities_by_k[chosen_neighbors]

    uid_communities = []
    for label in pd.unique(selected_labels):
        indices = np.flatnonzero(selected_labels == label)
        genes = sorted(features.iloc[indices]["model_gene"].astype(str).tolist())
        digest = hashlib.sha256("|".join(genes).encode()).hexdigest()[:12]
        uid_communities.append((f"GP_{digest}", digest, indices))
    uid_communities.sort(key=lambda item: (-len(item[2]), item[0]))

    display_width = max(2, len(str(len(uid_communities))))
    internal_labels = np.empty(n_nodes, dtype=object)
    display_labels = np.empty(n_nodes, dtype=object)
    membership_hashes = np.empty(n_nodes, dtype=object)
    for rank, (program_uid, digest, indices) in enumerate(uid_communities, start=1):
        internal_labels[indices] = program_uid
        display_labels[indices] = f"P{rank:0{display_width}d}"
        membership_hashes[indices] = digest
    features["module_id"] = internal_labels
    features["program_id"] = display_labels
    features["membership_hash"] = membership_hashes

    central_genes = {}
    for program_uid, _, indices in uid_communities:
        within = selected_connectivities[indices][:, indices]
        degree = np.asarray(within.sum(axis=1)).ravel()
        ordered = sorted(
            range(len(indices)),
            key=lambda offset: (
                -degree[offset],
                str(features.iloc[int(indices[offset])]["human_symbol"]),
            ),
        )
        symbols = []
        for offset in ordered:
            symbol = str(features.iloc[int(indices[offset])]["human_symbol"])
            if symbol not in symbols:
                symbols.append(symbol)
            if len(symbols) == 5:
                break
        central_genes[program_uid] = ";".join(symbols)

    selected_program_stability_rows = []
    for program_uid, _, indices in uid_communities:
        reference_label = selected_labels[int(indices[0])]
        values = []
        for seed in tune_seeds:
            if seed == chosen_seed:
                continue
            score = best_program_jaccards(selected_labels, selected_runs[seed])[
                str(reference_label)
            ]
            values.append(score)
            selected_program_stability_rows.append(
                {
                    "module_id": program_uid,
                    "comparison_seed": seed,
                    "best_jaccard": score,
                }
            )

    module_sizes = (
        features.groupby(
            ["module_id", "program_id", "membership_hash"],
            sort=False,
        )
        .agg(
            n_features=("model_gene", "size"),
            n_human_symbols=("human_symbol", "nunique"),
            genes=("model_gene", lambda x: ";".join(sorted(x.astype(str)))),
            human_symbols=("human_symbol", lambda x: ";".join(sorted(set(x.astype(str))))),
        )
        .reset_index()
    )
    module_sizes["central_genes"] = module_sizes["module_id"].map(central_genes)
    program_stability = pd.DataFrame(selected_program_stability_rows)
    stability_summary = (
        program_stability.groupby("module_id", as_index=False)
        .agg(
            median_seed_jaccard=("best_jaccard", "median"),
            min_seed_jaccard=("best_jaccard", "min"),
        )
    )
    module_sizes = module_sizes.merge(stability_summary, on="module_id", how="left")

    upper = sparse.triu(selected_connectivities, k=1).tocoo()
    edges = pd.DataFrame(
        {
            "source_index": upper.row.astype(int),
            "target_index": upper.col.astype(int),
            "connectivity_weight": upper.data.astype(float),
        }
    )
    edges["source_gene"] = features.iloc[edges["source_index"].to_numpy()][
        "model_gene"
    ].to_numpy()
    edges["target_gene"] = features.iloc[edges["target_index"].to_numpy()][
        "model_gene"
    ].to_numpy()
    edges["source_program"] = features.iloc[edges["source_index"].to_numpy()][
        "program_id"
    ].to_numpy()
    edges["target_program"] = features.iloc[edges["target_index"].to_numpy()][
        "program_id"
    ].to_numpy()
    edges["within_program"] = edges["source_program"].eq(edges["target_program"])

    stability_rows = []
    for first, second in combinations(tune_seeds, 2):
        stability_rows.append(
            {
                "seed_1": first,
                "seed_2": second,
                "adjusted_rand_index": float(
                    adjusted_rand_score(selected_runs[first], selected_runs[second])
                ),
            }
        )
    if (
        chosen_row["median_pairwise_seed_ari"] >= 0.80
        and chosen_row["q10_pairwise_seed_ari"] >= 0.70
        and chosen_row["program_jaccard_median"] >= 0.70
        and chosen_row["cosine_silhouette"] > 0
    ):
        stability_interpretation = "stable"
    elif (
        chosen_row["median_pairwise_seed_ari"] >= 0.60
        and chosen_row["q10_pairwise_seed_ari"] >= 0.50
        and chosen_row["cosine_silhouette"] > 0
    ):
        stability_interpretation = "moderate"
    else:
        stability_interpretation = "exploratory"

    selection = pd.DataFrame(
        [
            {
                "selected_n_neighbors": chosen_neighbors,
                "selected_resolution": chosen_resolution,
                "selected_medoid_seed": chosen_seed,
                "selected_n_programs": int(chosen_row["n_programs"]),
                "fraction_genes_in_programs_size_ge_min": float(
                    chosen_row["fraction_genes_in_programs_size_ge_min"]
                ),
                "largest_program_fraction": float(chosen_row["largest_program_fraction"]),
                "median_pairwise_seed_ari": float(chosen_row["median_pairwise_seed_ari"]),
                "q10_pairwise_seed_ari": float(chosen_row["q10_pairwise_seed_ari"]),
                "local_plateau_ari": float(chosen_row["local_plateau_ari"]),
                "program_jaccard_median": float(chosen_row["program_jaccard_median"]),
                "cosine_silhouette": float(chosen_row["cosine_silhouette"]),
                "stability_interpretation": stability_interpretation,
                "stability_interpretation_rule": (
                    "stable/moderate requires the prespecified seed-ARI thresholds and "
                    "positive cosine silhouette; otherwise exploratory"
                ),
                "selection_rule": (
                    "structural admissibility; q10 seed-ARI plateau; adjacent-hyperparameter "
                    "ARI plateau; maximum cosine silhouette; deterministic tie-breaks"
                ),
                "pathway_labels_used_for_tuning": False,
                "target_program_count_used_for_tuning": False,
            }
        ]
    )
    return {
        "nodes": features,
        "edges": edges,
        "module_sizes": module_sizes,
        "tuning": tuning.sort_values(["n_neighbors", "resolution"]).reset_index(drop=True),
        "selection": selection,
        "stability": pd.DataFrame(stability_rows),
        "program_stability": program_stability,
        "chosen_neighbors": chosen_neighbors,
        "chosen_resolution": chosen_resolution,
        "chosen_seed": chosen_seed,
        "connectivities": selected_connectivities,
    }
