"""
Model inference pipeline for Hydro-Quebec energy prediction.
Loads a trained model and generates predictions on a given dataset.
"""
import json
import pandas as pd
import joblib
import typer
from loguru import logger
from pathlib import Path

from hilo_quebec_energy_prediction.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from hilo_quebec_energy_prediction.modeling.common import predict_total

app = typer.Typer()

@app.command()
def main(
    input_file: str = "test.csv",
    output_file: str = "predictions.csv",
    model_name: str = "energy_model.pkl",
):
    """Load model and generate predictions."""
    
    model_path = MODELS_DIR / model_name
    features_path = MODELS_DIR / "feature_names.txt"
    
    if not model_path.exists():
        logger.error(f"Model not found at {model_path}. Run 'make train' first.")
        raise typer.Exit(code=1)
        
    # 1. Load Model and Expected Features
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    with open(features_path, "r") as f:
        expected_features = [line.strip() for line in f.readlines()]
        
    # 2. Load Input Data
    # Check if it's a processed file or a raw file needing processing
    input_path = PROCESSED_DATA_DIR / input_file
    if not input_path.exists():
        logger.warning(f"Processed file {input_path} not found. Trying raw data path...")
        # Fallback logic could go here, but for now we assume processed data
        raise FileNotFoundError(f"Cannot find {input_path}")
        
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    
    # 3. Validate Features
    missing_features = set(expected_features) - set(df.columns)
    if missing_features:
        logger.error(f"Missing features in input data: {missing_features}")
        raise typer.Exit(code=1)
        
    X = df[expected_features]
    
    # 4. Generate Predictions
    logger.info("Generating predictions...")
    # Model predicts consumption per client; rescale to total consumption
    predictions = predict_total(model, X)
    
    # 5. Save Output
    output_path = REPORTS_DIR / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # If target exists in df, append predictions; otherwise create new DF
    if "energie_totale_consommee" in df.columns:
        df["predicted_energie"] = predictions
        df["absolute_error"] = abs(df["energie_totale_consommee"] - predictions)
    else:
        df["predicted_energie"] = predictions
        
    df.to_csv(output_path, index=False)
    logger.success(f"Predictions saved to {output_path} ({len(df)} rows)")

if __name__ == "__main__":
    app()