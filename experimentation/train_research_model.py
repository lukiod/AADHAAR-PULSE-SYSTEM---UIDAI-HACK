
import sys
import os
import logging
from pathlib import Path
import torch

# Add project root to path
sys.path.append(os.getcwd())

from src.data.loader import load_data
from src.forecasting.tft_model import AadhaarForecaster, ForecastConfig

# Configure logging to file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("research_training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ResearchTraining")

def main():
    logger.info("Initializing Research-Grade Training Pipeline on RTX 3090...")
    
    # 1. Check GPU and Setup for Maximum Performance
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"Generated for GPU: {gpu_name} ({vram:.2f} GB VRAM)")
        accelerator = "cuda"
        
       
        
        torch.set_float32_matmul_precision('medium')
        batch_size = 128       # Maximizing throughput for tiny model
        num_workers = 8        # User has good CPU
        precision = "bf16-mixed"  
    else:
        logger.warning("No GPU found! Falling back to CPU.")
        accelerator = "cpu"
        batch_size = 64
        num_workers = 4
        precision = "32"

    config = ForecastConfig(
        target='bio_age_5_17',
        
        # User requested settings
        max_encoder_length=60,      
        max_prediction_length=30,   
        
        batch_size=batch_size,      
        learning_rate=0.03,          
        max_epochs=100,             # User requested 100
        
        # Lightweight Architecture (Fastest possible)
        hidden_size=16,             # Default small size
        attention_heads=4,          
        dropout=0.1,
        hidden_continuous_size=8,   # Scaled down to match hidden_size
        output_size=7,
        
        # Hardware optimization
        accelerator=accelerator,
        num_workers=num_workers,
        precision=precision,      
        
        gradient_clip_val=0.0,
        early_stopping_patience=10, 
        reduce_on_plateau_patience=5
    )
    
    logger.info(f"Configuration: \n{config.to_dict()}")

    # 3. Load Data
    logger.info("Loading cleaned biometric data...")
    # Loading all data but we only need biometric for this target
    data = load_data(cleaned=True)
    
    if 'biometric' not in data or data['biometric'].empty:
        logger.error("Biometric data not found or empty!")
        return
        
    df = data['biometric']
    
    # Ensure correct types just in case loader didn't catch everything
    df['pincode'] = df['pincode'].astype(str)
    df['date'] = pd.to_datetime(df['date'])
    
    logger.info(f"Dataset loaded: {len(df):,} rows from {df['date'].min()} to {df['date'].max()}")

    # 4. Initialize Forecaster
    forecaster = AadhaarForecaster(config)

    # 5. Prepare Data (Feature Engineering & Split)
    logger.info("Preparing data for TFT (creating TimeSeriesDataSet)...")
    try:
        train_ds, val_ds = forecaster.prepare_data(
            df,
            pincode_col='pincode',
            date_col='date',
            additional_static_categoricals=['state', 'district'],
            additional_time_varying_known_reals=['total_updates'] if 'total_updates' in df.columns else []
        )
    except Exception as e:
        logger.error(f"Data preparation failed: {e}")
        return

    # 6. Train Model
    logger.info("Starting Training...")
    results = forecaster.train(
        train_ds, 
        val_ds,
        checkpoint_dir="outputs/models/checkpoints_research"
    )
    
    logger.info(f"Training Complete. Best Validation Loss: {results['best_val_loss']:.4f}")

    # 7. Evaluate and Save
    logger.info("Evaluating Best Model...")
    eval_metrics = forecaster.evaluate(val_ds)
    
    # Save optimized model
    save_path = "outputs/models/research_tft_model_bio_age.pt"
    forecaster.save_model(save_path)
    logger.info(f"Final Model Saved to: {save_path}")
    
    # Generate Plots
    logger.info("Generating Analysis Plots...")
    predictions = forecaster.predict(val_ds)
    
    forecaster.plot_predictions(
        predictions, 
        n_samples=6, 
        save_path="outputs/figures/research_predictions_sample.png"
    )
    
    forecaster.plot_metrics_summary(
        predictions,
        save_path="outputs/figures/research_metrics_summary.png"
    )
    
    logger.info("Pipeline Finished Successfully.")

if __name__ == "__main__":
    import pandas as pd # Ensure pandas is available in main
    main()
