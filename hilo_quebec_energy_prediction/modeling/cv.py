"""
Blocked temporal cross-validation for Hydro-Quebec energy prediction.

Each calendar quarter of train.csv is held out in turn (with a gap on each
side, since lag / rolling features would otherwise leak across the boundary)
and the model is trained on the rest. Reports the project metrics per fold
plus their mean and standard deviation.

The held-out test winter is never touched here, and it holds almost all the
> 800 kWh peaks: this measures stability across periods, not peak performance.
"""
import json
import numpy as np
import pandas as pd
import mlflow
import typer
from loguru import logger

from hilo_quebec_energy_prediction.config import (
    PROCESSED_DATA_DIR, MODELS_DIR,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
)
from hilo_quebec_energy_prediction.modeling.common import (
    build_model, compute_metrics, make_folds, predict_total, prepare_xy, quarterly_windows
)

app = typer.Typer()

# Configure MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

# Keys of best_params.json that are not model hyperparameters
NON_MODEL_PARAMS = ["target", "cv_score"]


def aggregate(fold_metrics: dict[str, dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    """Mean / std of each metric over the folds where it exists (row counts excluded)."""
    names = sorted({k for m in fold_metrics.values() for k in m if not k.startswith("n_")})
    mean, std = {}, {}
    for name in names:
        values = [m[name] for m in fold_metrics.values() if name in m]
        mean[name] = float(np.mean(values))
        std[name] = float(np.std(values))
    return mean, std


@app.command()
def main(
    max_iter: int = 500,
    learning_rate: float = 0.08,
    max_depth: int = 6,
    use_best_params: bool = False,  # Use models/best_params.json instead of the options above
    gap_hours: int = 48,
    min_rows: int = 500,  # Quarters with fewer rows are not used as validation folds
):
    """Run blocked quarterly cross-validation on the training set and log to MLflow."""

    train_path = PROCESSED_DATA_DIR / "train.csv"
    if not train_path.exists():
        logger.error("train.csv not found. Run feature engineering first.")
        raise typer.Exit(code=1)

    df = pd.read_csv(train_path)
    X, y, y_pc = prepare_xy(df)

    if use_best_params:
        params_path = MODELS_DIR / "best_params.json"
        if not params_path.exists():
            logger.error("best_params.json not found. Run tuning first.")
            raise typer.Exit(code=1)
        with open(params_path) as f:
            params = {k: v for k, v in json.load(f).items() if k not in NON_MODEL_PARAMS}
        params["random_state"] = 42
    else:
        params = {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "random_state": 42,
            "early_stopping": True
        }

    windows = quarterly_windows(df, min_rows=min_rows)
    folds = make_folds(df, windows, gap_hours)
    logger.info(f"Cross-validating on {len(folds)} quarterly folds (gap: {gap_hours}h)")

    with mlflow.start_run(run_name="cv_blocked_quarterly") as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")
        mlflow.log_params({
            **params, "target": "per_client", "monotonic_temperature": True,
            "cv_folds": len(folds), "cv_gap_hours": gap_hours,
            "cv_use_best_params": use_best_params,
        })

        fold_metrics = {}
        for i, ((start, end), (train_mask, val_mask)) in enumerate(zip(windows, folds)):
            model = build_model(X.columns.tolist(), **params)
            if "sample_weight" in df.columns:
                model.fit(X[train_mask], y_pc[train_mask], sample_weight=df["sample_weight"][train_mask])
            else:
                model.fit(X[train_mask], y_pc[train_mask])

            metrics = compute_metrics(y[val_mask], predict_total(model, X[val_mask]))
            fold_metrics[f"{start}_{end}"] = metrics
            mlflow.log_metrics({f"fold_{k}": v for k, v in metrics.items()}, step=i)
            logger.info(
                f"Fold {start} -> {end}: train={train_mask.sum()} val={val_mask.sum()} "
                f"MAE={metrics['MAE']:.2f} RMSE={metrics['RMSE']:.2f} R2={metrics['R2']:.4f}"
            )

        mean, std = aggregate(fold_metrics)
        mlflow.log_metrics({f"cv_{k}_mean": v for k, v in mean.items()})
        mlflow.log_metrics({f"cv_{k}_std": v for k, v in std.items()})
        for name in ["MAE", "RMSE", "R2"]:
            logger.success(f"{name} = {mean[name]:.4f} +/- {std[name]:.4f}")

    # Save metrics locally so they can be tracked by DVC (dvc.yaml metrics)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = MODELS_DIR / "cv_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"mean": mean, "std": std, "folds": fold_metrics}, f, indent=4)
    logger.success(f"Saved CV metrics to {metrics_path}")

if __name__ == "__main__":
    app()
