
import sys
import os
import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("nb_cusum_analysis.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("NB_CUSUM")

sys.path.append(os.getcwd())

from src.data.loader import load_data
from src.anomaly import NegativeBinomialCUSUM, analyze_pincode_anomalies

def run_nb_cusum():
    logger.info("Starting NB-CUSUM (Statistical Baseline) Analysis...")

    # 1. Load Data
    logger.info("Loading Demographic Update Data (High Variance targets)...")
    try:
        data = load_data(cleaned=True)
        # Use demographic updates as they are prone to fraud spikes
        if 'demographic' in data:
            df = data['demographic']
        else:
            logger.warning("Demographic data missing, falling back to enrolment")
            df = data['enrolment']
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return

    # 2. Preprocess
    df['date'] = pd.to_datetime(df['date'])
    df['pincode'] = df['pincode'].astype(str)
    
    # Target column: 'total_updates' usually correlates with fraud/spikes
    # If not present, sum appropriate columns
    target_col = 'total_updates'
    if target_col not in df.columns:
        # Create a proxy target
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cols_to_sum = [c for c in numeric_cols if 'age' in c or 'update' in c]
        df[target_col] = df[cols_to_sum].sum(axis=1)

    logger.info(f"Analyzing target variable: {target_col}")

    # 3. Analysis Configuration
    # We analyze a subset of high-volume districts to save time/compute for this demo script
    # In production, this runs on all pincodes distributedly
    top_districts = df.groupby('district')[target_col].sum().nlargest(5).index.tolist()
    logger.info(f"Focusing on top 5 high-volume districts: {top_districts}")
    
    subset_df = df[df['district'].isin(top_districts)].copy()
    
    # 4. Run Analysis
    logger.info("Running CUSUM detection...")
    
    # Using the library function we inspected in src.anomaly
    # Note: Corrected argument name 'value_col'
    results_dict = analyze_pincode_anomalies(
        subset_df,
        value_col=target_col,
        cusum_threshold=5.0
    )
    
    # Extract the DataFrame from the results dictionary
    results = results_dict['anomalies_df']
    
    # 5. Save Results
    output_path = "outputs/reports/cusum_anomalies.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not results.empty:
        results.to_csv(output_path, index=False)
        n_anomalies = len(results)
    else:
        # Create empty CSV with headers if possible, or just skip
        pd.DataFrame(columns=['pincode', 'date', 'value', 'expected', 'direction', 'severity']).to_csv(output_path, index=False)
        n_anomalies = 0
    
    # Log summary
    logger.info(f"Analysis Complete. Found {n_anomalies} anomalous days.")
    logger.info(f"Results saved to {output_path}")

if __name__ == "__main__":
    run_nb_cusum()
