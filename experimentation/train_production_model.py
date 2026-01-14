
import sys
import os
import logging
import json
from pathlib import Path
import torch
import pandas as pd

# Add project root to path
sys.path.append(os.getcwd())

from src.data.loader import load_data
from src.forecasting.tft_model import AadhaarForecaster, ForecastConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("production_tuning.log", mode='w'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)
logger = logging.getLogger("ProductionPipeline")

def main():
    logger.info("Initializing Production Training Pipeline...")
    
    # 1. Hardware Setup
    if torch.cuda.is_available():
        accelerator = "cuda"
        torch.set_float32_matmul_precision('medium')
        batch_size = 128
        num_workers = 0
        precision = "bf16-mixed"
    else:
        accelerator = "cpu"
        batch_size = 64
        num_workers = 0
        precision = "32"
        
    logger.info(f"Using accelerator: {accelerator}")

    # 2. Load Data
    logger.info("Loading biometric data...")
    data = load_data(cleaned=True)
    if 'biometric' not in data or data['biometric'].empty:
        logger.error("Biometric data missing!")
        return
    df = data['biometric']
    
    # Ensure types
    df['pincode'] = df['pincode'].astype(str)
    df['date'] = pd.to_datetime(df['date'])

    # 3. Initial Config (Placeholder, will be overwritten by tuning)
    base_config = ForecastConfig(
        target='bio_age_5_17',
        max_encoder_length=60,
        max_prediction_length=30,
        batch_size=batch_size,
        max_epochs=50,  # Full training length
        accelerator=accelerator,
        num_workers=num_workers,
        precision=precision,
        early_stopping_patience=15,
        hidden_size=64, # Starting point
        attention_heads=4
    )
    
    forecaster = AadhaarForecaster(base_config)
    
    # 4. Prepare Data
    logger.info("Preparing datasets...")
    train_ds, val_ds = forecaster.prepare_data(
        df,
        pincode_col='pincode',
        date_col='date',
        additional_static_categoricals=['state', 'district'],
        additional_time_varying_known_reals=['total_updates'] if 'total_updates' in df.columns else []
    )
    
    # 5. Hyperparameter Tuning
    logger.info("Step 1: Hyperparameter Tuning (Optuna)...")
    logger.info("This will run multiple trials to find the best configuration.")
    
    # Depending on time constraints, you might adjust n_trials
    best_params = forecaster.tune_hyperparameters(
        train_ds.to_dataloader(train=True, batch_size=batch_size, num_workers=num_workers),
        val_ds.to_dataloader(train=False, batch_size=batch_size*4, num_workers=num_workers),
        n_trials=15,         # Run 15 trials
        max_epochs=15,       # Validating quickly
        model_path="outputs/tuning/optuna_study"
    )
    
    logger.info(f"Tuning complete. Best params: {best_params}")
    
    # Update config with best params
    # Note: Optuna returns some params that match our config directly, others might need mapping
    # The pytorch-forecasting tuner returns a dict compatible with TFT init, but our Config object is a wrapper.
    # We'll map the critical ones.
    
    final_config = base_config # Copy base
    final_config.hidden_size = best_params.get('hidden_size', 64)
    final_config.hidden_continuous_size = best_params.get('hidden_continuous_size', 16)
    final_config.attention_heads = best_params.get('attention_head_size', 4)
    final_config.dropout = best_params.get('dropout', 0.1)
    final_config.learning_rate = best_params.get('learning_rate', 0.03)
    
    # Re-initialize forecaster with BEST config
    forecaster = AadhaarForecaster(final_config)
    
    # 6. Final Production Training
    logger.info("Step 2: Training Final Production Model...")
    results = forecaster.train(
        train_ds, 
        val_ds,
        checkpoint_dir="outputs/models/production_checkpoints"
    )
    
    # 7. Comprehensive Evaluation
    logger.info("Step 3: Final Evaluation...")
    eval_metrics = forecaster.evaluate(val_ds)
    
    save_path = "outputs/models/production_tft_model_bio_age.pt"
    forecaster.save_model(save_path)
    logger.info(f"READY FOR DEPLOYMENT. Model saved to: {save_path}")
    
    # 8. Generate Artifacts
    predictions = forecaster.predict(val_ds)
    forecaster.plot_predictions(predictions, save_path="outputs/figures/production_predictions.png")
    forecaster.plot_metrics_summary(predictions, save_path="outputs/figures/production_metrics.png")
    
    # 9. Verify Deployment Criteria
    smape = eval_metrics['metrics']['smape']
    if smape > 50.0:
        logger.warning(f"WARNING: SMAPE is {smape:.2f}%. This may still be too high for production.")
        logger.warning("Consider: 1. Cleaning data (outliers) 2. Increasing features 3. Checking for sparsity.")
    else:
        logger.info("Model performance looks solid for production.")

if __name__ == "__main__":
    main()
