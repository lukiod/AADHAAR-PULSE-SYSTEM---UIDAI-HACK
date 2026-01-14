
import sys
import os
import torch
import logging
import pandas as pd
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("gat_training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("GAT_Training")

# Add project root to path
sys.path.append(os.getcwd())

from src.data.loader import load_data
from src.anomaly import SpatioTemporalAnomalyDetector

def train_gat():
    logger.info("Initializing GAT (Graph Attention Network) Training...")
    
    # Check GPU
    if torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        device = "cuda"
    else:
        logger.warning("GPU not found. GAT training might be slow.")
        device = "cpu"

    # 1. Load Data
    logger.info("Loading Enrolment Data...")
    try:
        data = load_data(cleaned=True)
        df = data['enrolment']
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return

    # 2. Preprocess
    logger.info("Preprocessing Data...")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # Select features for anomaly detection (High Volume + Demographics)
    feature_cols = [
        'age_0_5', 
        'age_5_17', 
        'age_18_greater', 
        'resident_male', 
        'resident_female'
    ]
    
    # Verify cols exist
    existing_cols = [c for c in feature_cols if c in df.columns]
    logger.info(f"Features selected: {existing_cols}")

    # 3. Configure GAT Model
    # We use a latent_dim of 16 to bottleneck "normal" patterns
    detector = SpatioTemporalAnomalyDetector(
        feature_cols=existing_cols,
        latent_dim=16,
        hidden_dim=32,
        seq_length=7,      # Look at 1 week patterns
        learning_rate=0.001,
        epochs=50          # Sufficient for convergence on small graph
    )

    # 4. Train
    logger.info("Starting GAT Training (fitting spatial graph)...")
    try:
        detector.fit(
            df,
            pincode_col='pincode',
            district_col='district',
            date_col='date'
        )
        
        # SAVE MODEL FOR REAL-TIME INFERENCE
        os.makedirs("deployment_hf/models", exist_ok=True)
        torch.save(detector.model.state_dict(), "deployment_hf/models/gat_model.pt")
        logger.info("Saved trained GAT model to deployment_hf/models/gat_model.pt")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # 5. Detect and Save Results
    logger.info("Detecting Anomalies on full dataset...")
    results = detector.detect(df)
    
    output_path = "outputs/reports/gat_anomalies.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results.to_csv(output_path, index=False)
    
    # Log top anomalies
    logger.info("Top 5 Anomalies Detected:")
    logger.info("\n" + str(results.head(5)[['pincode', 'date', 'district', 'anomaly_score']]))
    logger.info(f"Full results saved to {output_path}")

if __name__ == "__main__":
    train_gat()
