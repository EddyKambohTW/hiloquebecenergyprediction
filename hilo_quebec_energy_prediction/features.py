"""
Feature engineering for Hydro-Quebec energy prediction.
"""
import numpy as np
import pandas as pd
import typer
from loguru import logger
from pathlib import Path

from hilo_quebec_energy_prediction.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

def load_raw(path: Path) -> pd.DataFrame:
    logger.info(f"Loading raw data from {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting feature engineering...")
    df = df.copy()
    
    # --- 1. Handle 'poste' column for grouping ---
    if "poste" not in df.columns:
        logger.warning("Column 'poste' not found. Creating dummy 'poste' = 'GLOBAL' for grouping.")
        df["poste"] = "GLOBAL"
    else:
        df["poste"] = df["poste"].astype(str)
    # Keep the substation as a (categorical) feature: postes have very different client counts
    df["poste_code"] = df["poste"].astype("category").cat.codes

    # --- 2. Base types for indicators ---
    for col in ["indicateur_weekend", "indicateur_jour_ferie", "indicateur_weekend_ferie"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # --- 3. Consumption per client ---
    df["clients_connectes"] = pd.to_numeric(df["clients_connectes"], errors="coerce").replace(0, np.nan)
    df["energie_totale_consommee"] = pd.to_numeric(df["energie_totale_consommee"], errors="coerce")
    df["consommation_par_client"] = df["energie_totale_consommee"] / df["clients_connectes"]

    # --- 4. Remove extreme outliers ---
    before_len = len(df)
    df = df[df["consommation_par_client"].fillna(0) <= 20].copy()
    logger.info(f"Outliers removed: {before_len - len(df)} rows (threshold: 20 kWh/client/h)")

    # --- 5. Chronological sorting ---
    if "horodatage_local" in df.columns:
        df["horodatage_local"] = pd.to_datetime(df["horodatage_local"], errors="coerce", utc=True)
        df = df.sort_values(["poste", "horodatage_local"]).reset_index(drop=True)
        # Numeric timestamp, used for the temporal split only (not a feature)
        df["ts"] = df["horodatage_local"].astype("int64") // 10**9
    else:
        logger.error("Missing 'horodatage_local' column.")
        raise ValueError("Missing 'horodatage_local' column")

       # --- 6. Lags and Rolling features BY POSTE ---
    group = df.groupby("poste", group_keys=False)
    
    # Existing Lags
    df["energie_lag_1h"] = group["energie_totale_consommee"].shift(1)
    df["energie_lag_24h"] = group["energie_totale_consommee"].shift(24)
    df["conso_client_lag_1h"] = group["consommation_par_client"].shift(1)
    df["conso_client_lag_24h"] = group["consommation_par_client"].shift(24)
    
    if "temperature_exterieure_moyenne" in df.columns:
        df["temperature_exterieure_moyenne"] = pd.to_numeric(
            df["temperature_exterieure_moyenne"].astype(str).str.replace("C", "", regex=False).str.strip(), 
            errors="coerce"
        )
        df["temp_ext_lag_1h"] = group["temperature_exterieure_moyenne"].shift(1)
        df["temp_ext_lag_24h"] = group["temperature_exterieure_moyenne"].shift(24)
        
    # Existing Rolling Means
    df["energie_roll_mean_3h"] = group["energie_totale_consommee"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    df["energie_roll_mean_24h"] = group["energie_totale_consommee"].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).mean()
    )
    df["conso_client_roll_mean_24h"] = group["consommation_par_client"].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).mean()
    )

    # ---  NEW ADVANCED FEATURES ---
    
    # 1. Event Lags (Crucial for predicting recurring daily peaks)
    if "indicateur_evenement" in df.columns:
        df["event_lag_24h"] = group["indicateur_evenement"].shift(24)
        df["event_lag_1h"] = group["indicateur_evenement"].shift(1)
        
    # 2. Rolling Volatility (Standard Deviation of last 24h)
    # High volatility often precedes or accompanies extreme peak events
    df["energie_roll_std_24h"] = group["energie_totale_consommee"].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).std()
    ).fillna(0)

    # 3. Interaction Feature: Cold Night Effect
    # "heure_cos" is -1 at midnight and 1 at noon. 
    # Multiplying by temperature creates a strong signal for extreme cold at night.
    if "temperature_exterieure_moyenne" in df.columns and "heure_cos" in df.columns:
        df["temp_x_night_interaction"] = df["temperature_exterieure_moyenne"] * df["heure_cos"]

    # 4. Heating physics: consumption grows with heating degrees, and cold that
    # lasts (cumulated over 24h) drives the extreme peaks
    if "temperature_exterieure_moyenne" in df.columns:
        df["hdd"] = np.clip(18 - df["temperature_exterieure_moyenne"], 0, None)
        temp_group = df.groupby("poste", group_keys=False)["temperature_exterieure_moyenne"]
        df["temp_roll_mean_24h"] = temp_group.transform(
            lambda x: x.shift(1).rolling(24, min_periods=1).mean()
        )
        df["temp_roll_min_24h"] = temp_group.transform(
            lambda x: x.shift(1).rolling(24, min_periods=1).min()
        )
        if "heure_cos" in df.columns:
            # (1 - heure_cos) / 2 is 1 at midnight and 0 at noon
            df["hdd_x_night"] = df["hdd"] * (1 - df["heure_cos"]) / 2

    # --- 7. Drop rows where 24h lags are not yet available ---
    before_drop = len(df)
    # Add the new event lag to the dropna subset if it exists
    dropna_subset = ["energie_lag_24h", "conso_client_lag_24h"]
    if "event_lag_24h" in df.columns:
        dropna_subset.append("event_lag_24h")
        
    df = df.dropna(subset=dropna_subset).reset_index(drop=True)
    logger.info(f"Dropped {before_drop - len(df)} rows due to missing 24h lag initialization.")

    # --- 8. Drop columns not needed for training ---
    # consommation_par_client is the target divided by clients at the same hour
    # (leakage): it is only used above to build its lags.
    drop_cols = [
        "Column 1", "column_1", "date", "horodatage_local", "type_evenement", "poste",
        "consommation_par_client",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    
    # --- 9. SAFEGUARD: Force ALL remaining columns to be strictly numeric ---
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.fillna(0)
    
    logger.success(f"Feature engineering complete. Final shape: {df.shape}")
    return df
@app.command()
def main(
    input_file: str = "hydro_quebec_consumption_raw.csv",
    test_start: str = "2022-12-01",
    test_end: str = "2023-03-01",
    gap_hours: int = 48,
):
    """
    Temporal split shared by all postes: the test set is the [test_start, test_end)
    window, the train set is everything else minus a `gap_hours` buffer on each side
    (lag / rolling features would otherwise leak across the boundary).
    The default window is winter 2022-23, which holds almost all the > 800 kWh peaks.
    """
    raw_path = RAW_DATA_DIR / input_file

    if not raw_path.exists():
        logger.error(f"Raw data not found at {raw_path}. Run 'make data' first.")
        raise typer.Exit(code=1)

    df = load_raw(raw_path)
    df_engineered = create_features(df)

    start = pd.Timestamp(test_start, tz="UTC").value // 10**9
    end = pd.Timestamp(test_end, tz="UTC").value // 10**9
    gap = gap_hours * 3600
    ts = df_engineered["ts"]

    test_df = df_engineered[(ts >= start) & (ts < end)]
    train_df = df_engineered[(ts < start - gap) | (ts >= end + gap)]
    train_df = train_df.sort_values("ts").reset_index(drop=True)
    test_df = test_df.sort_values("ts").reset_index(drop=True)

    target = "energie_totale_consommee"
    logger.info(
        f"Test window {test_start} -> {test_end}: "
        f"{(test_df[target] > 800).sum()} test hours > 800 kWh, "
        f"{(train_df[target] > 800).sum()} train hours > 800 kWh"
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    train_path = PROCESSED_DATA_DIR / "train.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.success(f"Saved train set: {len(train_df):,} rows -> {train_path}")
    logger.success(f"Saved test set:  {len(test_df):,} rows -> {test_path}")

if __name__ == "__main__":
    app()