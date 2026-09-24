"""
Hyperparameter tuning pipeline using Optuna.
Searches for the best parameters for HistGradientBoostingRegressor.

Validation uses blocked temporal folds (winters held out, with a gap on each
side) and the objective penalizes the error on each fold's peak hours. The
> 800 kWh peaks all sit in the held-out test winter, so the top `PEAK_QUANTILE`
of each validation fold is used as a proxy.
"""
import json
import optuna
import numpy as np
import pandas as pd
import joblib
import typer
from loguru import logger

from hilo_quebec_energy_prediction.config import PROCESSED_DATA_DIR, MODELS_DIR
from hilo_quebec_energy_prediction.modeling.common import (
    build_model, predict_total, prepare_xy
)

app = typer.Typer()
optuna.logging.set_verbosity(optuna.logging.WARNING) # Keep console clean

# Winters inside train.csv (the default test window is winter 2022-23)
VALIDATION_FOLDS = [
    ("2022-01-01", "2022-03-01"),
    ("2023-12-01", "2024-03-01"),
]
GAP_HOURS = 48
PEAK_QUANTILE = 0.98


def make_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Blocked temporal folds: validate on a window, train on the rest minus a gap."""
    folds = []
    gap = GAP_HOURS * 3600
    for start, end in VALIDATION_FOLDS:
        s = pd.Timestamp(start, tz="UTC").value // 10**9
        e = pd.Timestamp(end, tz="UTC").value // 10**9
        val = ((df["ts"] >= s) & (df["ts"] < e)).to_numpy()
        train = ((df["ts"] < s - gap) | (df["ts"] >= e + gap)).to_numpy()
        if val.any():
            folds.append((train, val))
    return folds


def objective(trial: optuna.Trial, df: pd.DataFrame, folds, tail_weight: float) -> float:
    """Optuna objective: mean over folds of MAE + tail_weight * MAE on peak hours."""

    # Define the search space for hyperparameters
    param = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-5, 1.0, log=True),
        "max_bins": trial.suggest_int("max_bins", 64, 255),
        "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
    }

    X, y, y_pc = prepare_xy(df)
    scores = []
    for train_mask, val_mask in folds:
        model = build_model(X.columns.tolist(), **param, random_state=42, early_stopping=False)
        model.fit(X[train_mask], y_pc[train_mask])
        y_val = y[val_mask].to_numpy()
        abs_err = np.abs(predict_total(model, X[val_mask]) - y_val)
        peak = y_val >= np.quantile(y_val, PEAK_QUANTILE)
        scores.append(abs_err.mean() + tail_weight * abs_err[peak].mean())
    return float(np.mean(scores))

@app.command()
def main(
    n_trials: int = 50,  # Number of optimization trials
    tail_weight: float = 1.0,  # Weight of the peak-hours MAE in the objective
    seed: int = 42,
):
    """Run hyperparameter tuning and save the best model."""

    train_path = PROCESSED_DATA_DIR / "train.csv"
    if not train_path.exists():
        logger.error("train.csv not found. Run feature engineering first.")
        raise typer.Exit(code=1)

    df = pd.read_csv(train_path)
    folds = make_folds(df)
    for (s, e), (_, val) in zip(VALIDATION_FOLDS, folds):
        logger.info(f"Fold {s} -> {e}: {val.sum()} rows")

    logger.info(f"Starting Optuna tuning for {n_trials} trials...")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(
        lambda trial: objective(trial, df, folds, tail_weight),
        n_trials=n_trials,
        show_progress_bar=True
    )

    logger.success(f"Tuning complete! Best score: {study.best_value:.4f}")
    logger.info(f"Best Parameters: {study.best_params}")

    # Train final model with best parameters on the FULL training set
    logger.info("Retraining final model with best parameters on full training set...")
    X, _, y_pc = prepare_xy(df)
    best_model = build_model(X.columns.tolist(), **study.best_params, random_state=seed)
    best_model.fit(X, y_pc)

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "energy_model_tuned.pkl"
    joblib.dump(best_model, model_path)
    logger.success(f"Saved tuned model to {model_path}")

    params_path = MODELS_DIR / "best_params.json"
    with open(params_path, "w") as f:
        json.dump({**study.best_params, "target": "per_client", "cv_score": study.best_value}, f, indent=4)
    logger.success(f"Saved best parameters to {params_path}")

if __name__ == "__main__":
    app()
