"""
Model training pipeline for Hydro-Quebec energy prediction.
Integrated with MLflow for experiment tracking.
"""
import json
from pathlib import Path
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import typer
from loguru import logger

from hilo_quebec_energy_prediction.config import (
    PROCESSED_DATA_DIR, MODELS_DIR,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
)
from hilo_quebec_energy_prediction.modeling.common import (
    build_model, compute_metrics, predict_total, prepare_xy
)

app = typer.Typer()

# Configure MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = PROCESSED_DATA_DIR / "train.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    
    if not train_path.exists() or not test_path.exists():
        logger.error("Processed train/test files not found. Run feature engineering first.")
        raise typer.Exit(code=1)
        
    return pd.read_csv(train_path), pd.read_csv(test_path)

@app.command()
def main(
    max_iter: int = 500,
    learning_rate: float = 0.08,
    max_depth: int = 6,
):
    """Run the full training pipeline and log to MLflow."""

    # 1. Load Data (model is trained on consumption per client)
    train_df, test_df = load_data()
    X_train, _, y_train_pc = prepare_xy(train_df)
    X_test, y_test, _ = prepare_xy(test_df)

    # 2. Start MLflow Run
    with mlflow.start_run(run_name="per_client_hist_gradient") as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")
        
        # Log hyperparameters
        params = {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "random_state": 42,
            "early_stopping": True
        }
        mlflow.log_params({**params, "target": "per_client", "monotonic_temperature": True})

        # 3. Train Model
        logger.info("Training model...")
        model = build_model(X_train.columns.tolist(), **params)

        # Handle sample weights if they exist in the dataframe
        if "sample_weight" in train_df.columns:
            model.fit(X_train, y_train_pc, sample_weight=train_df["sample_weight"])
        else:
            model.fit(X_train, y_train_pc)

        # 4. Evaluate & Log Metrics (on total consumption, incl. per-range errors)
        y_pred = predict_total(model, X_test)
        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)
        logger.info(f"Metrics: {metrics}")
        
        # 5. Log Model to MLflow
        # HistGradientBoostingRegressor's TreePredictor is flagged untrusted by skops
        # since it does unchecked array indexing on load; safe here since we just trained it.
        # The partial/check_array types come from HGB's internal categorical preprocessor.
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                "functools.partial",
                "sklearn.utils.validation.check_array",
            ],
        )
        logger.success("Model logged to MLflow.")
        
        # 6. Save locally as fallback (per CCDS convention)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODELS_DIR / "energy_model.pkl")
        
        # Save feature names for local inference
        with open(MODELS_DIR / "feature_names.txt", "w") as f:
            f.write("\n".join(X_train.columns.tolist()))

        # Save metrics locally so they can be tracked by DVC (dvc.yaml metrics)
        with open(MODELS_DIR / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    app()