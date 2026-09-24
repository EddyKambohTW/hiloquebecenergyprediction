"""
Shared helpers for training, tuning and inference.

The model predicts consumption PER CLIENT, then the prediction is rescaled by
`clients_connectes`. Tree models cannot extrapolate above the targets seen in
training, so predicting the total directly caps predictions on high-client /
extreme-cold peaks (> 800 kWh). The per-client target is scale-invariant.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET_COL = "energie_totale_consommee"
CLIENTS_COL = "clients_connectes"

# Columns kept in the processed CSVs but never used as features:
# - target, timestamp (only used for splitting), sample weights
# - consommation_par_client / column_1: target leakage and row id (dropped in
#   features.py, listed here as a safeguard for older processed files)
NON_FEATURE_COLS = [TARGET_COL, "ts", "sample_weight", "consommation_par_client", "column_1"]

CATEGORICAL_FEATURES = ["poste_code"]
# Colder outside => more consumption
MONOTONIC_CONSTRAINTS = {"temperature_exterieure_moyenne": -1, "hdd": 1}

TAIL_BINS = [0, 400, 800, 1000, np.inf]
TAIL_LABELS = ["le400", "400_800", "800_1000", "gt1000"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features, total target and per-client target."""
    X = df[feature_columns(df)]
    y = df[TARGET_COL]
    y_per_client = y / df[CLIENTS_COL]
    return X, y, y_per_client


def build_model(feature_names: list[str], **params) -> HistGradientBoostingRegressor:
    categorical = [f in CATEGORICAL_FEATURES for f in feature_names]
    monotonic = [MONOTONIC_CONSTRAINTS.get(f, 0) for f in feature_names]
    return HistGradientBoostingRegressor(
        categorical_features=categorical if any(categorical) else None,
        monotonic_cst=monotonic,
        **params,
    )


def predict_total(model, X: pd.DataFrame) -> np.ndarray:
    """Predict per-client consumption and rescale to total consumption."""
    return model.predict(X) * X[CLIENTS_COL].to_numpy()


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Global metrics plus MAE / bias / MAPE per consumption range."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    metrics = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }

    err = y_pred - y_true
    bins = pd.cut(y_true, TAIL_BINS, labels=TAIL_LABELS)
    for label in TAIL_LABELS:
        mask = np.asarray(bins == label)
        if not mask.any():
            continue
        metrics[f"MAE_{label}"] = float(np.abs(err[mask]).mean())
        metrics[f"bias_{label}"] = float(err[mask].mean())
        metrics[f"MAPE_{label}"] = float((np.abs(err[mask]) / y_true[mask]).mean() * 100)
        metrics[f"n_{label}"] = int(mask.sum())

    tail = y_true > 800
    if tail.any():
        metrics["MAE_tail_800"] = float(np.abs(err[tail]).mean())
    return metrics
