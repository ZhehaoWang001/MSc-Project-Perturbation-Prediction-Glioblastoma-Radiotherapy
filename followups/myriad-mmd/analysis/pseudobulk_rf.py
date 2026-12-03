"""Training-only pseudobulk baselines used in the Myriad population comparison."""

import argparse
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

TIME_HOURS = {"ctrl": 0.0, "IR-24h": 24.0, "IR-1week": 168.0}
GROUP_COLUMNS = ["Sample", "condition", "cell_type", "Batch", "Sex"]


def aggregate_pseudobulk(expression: np.ndarray, metadata: pd.DataFrame):
    metadata = metadata.reset_index(drop=True).copy()
    rows = []
    means = []
    grouped = metadata.groupby(GROUP_COLUMNS, observed=True, sort=True).indices
    for key, positions in grouped.items():
        positions = np.asarray(positions, dtype=int)
        row = dict(zip(GROUP_COLUMNS, key))
        row["n_cells"] = int(len(positions))
        rows.append(row)
        means.append(expression[positions].mean(axis=0))
    return pd.DataFrame(rows), np.asarray(means, dtype=np.float32)


def build_control_references(
    group_metadata: pd.DataFrame, group_expression: np.ndarray
) -> dict[str, np.ndarray]:
    control_mask = group_metadata["condition"].eq("ctrl").to_numpy()
    if not np.any(control_mask):
        raise ValueError("No control pseudobulks are present in the training fold")

    global_control = group_expression[control_mask].mean(axis=0)
    references = {}
    for cell_type in group_metadata["cell_type"].unique():
        mask = control_mask & group_metadata["cell_type"].eq(cell_type).to_numpy()
        references[str(cell_type)] = (
            group_expression[mask].mean(axis=0) if np.any(mask) else global_control
        )
    return references


def subtract_control_reference(
    group_metadata: pd.DataFrame,
    group_expression: np.ndarray,
    references: dict[str, np.ndarray],
) -> np.ndarray:
    return np.asarray(
        [
            expression - references[str(cell_type)]
            for expression, cell_type in zip(
                group_expression, group_metadata["cell_type"], strict=True
            )
        ],
        dtype=np.float32,
    )


def add_control_reference(
    group_metadata: pd.DataFrame,
    predicted_delta: np.ndarray,
    references: dict[str, np.ndarray],
) -> np.ndarray:
    return np.asarray(
        [
            delta + references[str(cell_type)]
            for delta, cell_type in zip(
                predicted_delta, group_metadata["cell_type"], strict=True
            )
        ],
        dtype=np.float32,
    )


def encode_features(
    train_metadata: pd.DataFrame, test_metadata: pd.DataFrame
):
    categorical_columns = ["condition", "cell_type", "Batch", "Sex"]
    train_categories = train_metadata[categorical_columns].fillna("missing").astype(str)
    test_categories = test_metadata[categorical_columns].fillna("missing").astype(str)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_encoded = encoder.fit_transform(train_categories)
    test_encoded = encoder.transform(test_categories)
    train_time = train_metadata["condition"].map(TIME_HOURS).to_numpy(float)[:, None]
    test_time = test_metadata["condition"].map(TIME_HOURS).to_numpy(float)[:, None]

    train_features = np.column_stack([train_time, train_encoded])
    test_features = np.column_stack([test_time, test_encoded])
    feature_names = ["time_hours"] + encoder.get_feature_names_out(
        categorical_columns
    ).tolist()
    return train_features, test_features, feature_names


def fit_predict_rf_pca(
    train_metadata: pd.DataFrame,
    train_delta: np.ndarray,
    test_metadata: pd.DataFrame,
    args: argparse.Namespace,
):
    train_features, test_features, feature_names = encode_features(
        train_metadata, test_metadata
    )
    n_components = min(
        args.n_components,
        train_delta.shape[0] - 1,
        train_delta.shape[1],
    )
    if n_components < 1:
        raise ValueError("Not enough pseudobulk observations to fit PCA")

    pca = PCA(n_components=n_components, random_state=args.random_state)
    train_scores = pca.fit_transform(train_delta)
    forest = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        bootstrap=True,
        n_jobs=-1,
        random_state=args.random_state,
    )
    forest.fit(train_features, train_scores)
    predicted_delta = pca.inverse_transform(forest.predict(test_features))
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": forest.feature_importances_}
    )
    diagnostics = {
        "n_train_pseudobulks": len(train_metadata),
        "n_components": n_components,
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
    }
    return predicted_delta.astype(np.float32), importance, diagnostics


def predict_delta_mean(
    train_metadata: pd.DataFrame,
    train_delta: np.ndarray,
    test_metadata: pd.DataFrame,
    match_columns: Iterable[str],
) -> np.ndarray:
    match_columns = list(match_columns)
    train_frame = train_metadata[match_columns].copy()
    train_frame["_row"] = np.arange(len(train_frame))
    lookup = {}
    for key, positions in train_frame.groupby(
        match_columns, observed=True, sort=False
    ).indices.items():
        if not isinstance(key, tuple):
            key = (key,)
        lookup[key] = train_delta[np.asarray(positions, dtype=int)].mean(axis=0)

    predictions = []
    for _, row in test_metadata.iterrows():
        key = tuple(row[column] for column in match_columns)
        predictions.append(lookup.get(key, np.zeros(train_delta.shape[1])))
    return np.asarray(predictions, dtype=np.float32)
