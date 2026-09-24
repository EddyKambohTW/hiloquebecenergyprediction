from pathlib import Path
import requests
import pandas as pd
from loguru import logger
from tqdm import tqdm
import typer

from hilo_quebec_energy_prediction.config import RAW_DATA_DIR, HYDRO_QUEBEC_API_URL

app = typer.Typer()

@app.command()
def main(
    limit: int = -1,
):
    """Download ALL Hydro-Quebec consumption data using the JSON Export endpoint."""
    
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DATA_DIR / "hydro_quebec_consumption_raw.csv"
    
    # Use the EXPORT endpoint instead of RECORDS to bypass 10k limit
    EXPORT_URL = HYDRO_QUEBEC_API_URL.replace("/records", "/exports/json")
    
    params = {
        "timezone": "America/Toronto",
        # The export endpoint returns ALL records by default; 
        # no offset/limit needed for full download
    }
    
    logger.info(f"Fetching full dataset from export endpoint...")
    logger.info(f"URL: {EXPORT_URL}")
    
    try:
        resp = requests.get(EXPORT_URL, params=params, timeout=300)
        resp.raise_for_status()
        
        data = resp.json()
        
        # Export endpoint may return list directly or wrapped object
        if isinstance(data, dict) and "results" in data:
            all_records = data["results"]
        elif isinstance(data, list):
            all_records = data
        else:
            raise ValueError(f"Unexpected response format: {type(data)}")
        
        if not all_records:
            logger.error("No data returned from export endpoint.")
            raise typer.Exit(code=1)
            
        df = pd.DataFrame(all_records)
        df.to_csv(output_path, index=False)
        logger.success(f"✅ Saved {len(df):,} records to {output_path}")
        
    except requests.exceptions.Timeout:
        logger.error("Request timed out. The export endpoint can be slow for large datasets.")
        logger.info("Tip: Try running during off-peak hours or add retry logic.")
        raise typer.Exit(code=1)
    except requests.exceptions.HTTPError as e:
        logger.error(f"API HTTP Error: {e}")
        logger.info("Fallback: Try the CSV export endpoint instead:")
        logger.info(f"  {HYDRO_QUEBEC_API_URL.replace('/records', '/exports/csv')}")
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()