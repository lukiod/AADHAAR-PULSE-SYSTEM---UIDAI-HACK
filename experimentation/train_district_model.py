"""
District-Level Production Forecasting Pipeline

Advantages of district-level over pincode:
1. ~700 districts vs ~19,000 pincodes = much simpler
2. Higher volume per series = more signal, less noise
3. More consistent patterns = better predictions
4. Easier to interpret and act upon

Target: MAE ≤ 10% mean, SMAPE ≤ 25%, Coverage ≈ 80%
"""

import sys
import os
import logging
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.append(os.getcwd())

from src.data.loader import load_data
from src.forecasting.tft_model import AadhaarForecaster, ForecastConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("district_training.log", mode='w'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)
logger = logging.getLogger("DistrictPipeline")


def aggregate_to_district_weekly(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Aggregate daily pincode data to weekly district level.
    Double aggregation = maximum noise reduction.
    """
    logger.info("Aggregating to district-level weekly data...")
    
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Create week identifier
    df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.dayofweek, unit='D')
    
    # Aggregate by district and week
    agg_dict = {
        target: 'sum',
        'pincode': 'nunique',  # Count of pincodes in district
    }
    
    if 'total_updates' in df.columns:
        agg_dict['total_updates'] = 'sum'
    
    # Keep state for hierarchy
    if 'state' in df.columns:
        agg_dict['state'] = 'first'
    
    district_df = df.groupby(['district', 'week_start']).agg(agg_dict).reset_index()
    district_df = district_df.rename(columns={
        'week_start': 'date',
        'pincode': 'pincode_count'
    })
    
    logger.info(f"  Daily pincode rows: {len(df):,}")
    logger.info(f"  Weekly district rows: {len(district_df):,}")
    logger.info(f"  Unique districts: {district_df['district'].nunique()}")
    
    return district_df


def preprocess_district_data(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Production preprocessing for district-level data.
    """
    logger.info("Applying district-level preprocessing...")
    df = df.copy()
    
    # 1. Outlier capping at 99th percentile
    cap = df[target].quantile(0.99)
    outliers = (df[target] > cap).sum()
    df[target] = df[target].clip(upper=cap)
    logger.info(f"  Capped {outliers:,} outliers at {cap:.0f}")
    
    # 2. Remove districts with insufficient history (need at least 12 weeks for encoder+decoder)
    counts = df.groupby('district').size()
    valid_districts = counts[counts >= 12].index
    removed = df['district'].nunique() - len(valid_districts)
    df = df[df['district'].isin(valid_districts)].reset_index(drop=True)
    logger.info(f"  Removed {removed} districts with insufficient history")
    
    # 3. Add lag and rolling features
    df = df.sort_values(['district', 'date']).reset_index(drop=True)
    
    df['lag_1'] = df.groupby('district')[target].shift(1)
    df['lag_2'] = df.groupby('district')[target].shift(2)
    df['lag_4'] = df.groupby('district')[target].shift(4)  # 1 month ago
    
    df['rolling_4w'] = df.groupby('district')[target].transform(
        lambda x: x.rolling(4, min_periods=1).mean()
    )
    df['rolling_8w'] = df.groupby('district')[target].transform(
        lambda x: x.rolling(8, min_periods=1).mean()
    )
    
    # Fill NaN lags
    for col in ['lag_1', 'lag_2', 'lag_4']:
        df[col] = df[col].fillna(df[target].mean())
    
    logger.info(f"  Final: {len(df):,} rows, {df['district'].nunique()} districts")
    
    return df


def calculate_strict_metrics(predictions: np.ndarray, actuals: np.ndarray, mean_y: float) -> dict:
    """Calculate metrics with strict production thresholds."""
    pred_flat = predictions.flatten()
    actual_flat = actuals.flatten()
    
    mae = mean_absolute_error(actual_flat, pred_flat)
    rmse = np.sqrt(mean_squared_error(actual_flat, pred_flat))
    
    # MAPE
    nonzero = actual_flat != 0
    mape = np.mean(np.abs((actual_flat[nonzero] - pred_flat[nonzero]) / actual_flat[nonzero])) * 100 if nonzero.sum() > 0 else np.nan
    
    # SMAPE
    denom = np.abs(actual_flat) + np.abs(pred_flat)
    nonzero_denom = denom != 0
    smape = np.mean(2 * np.abs(actual_flat[nonzero_denom] - pred_flat[nonzero_denom]) / denom[nonzero_denom]) * 100 if nonzero_denom.sum() > 0 else np.nan
    
    mae_threshold = 0.10 * mean_y
    
    return {
        'mae': mae,
        'mae_pct': (mae / mean_y) * 100,
        'mae_threshold': mae_threshold,
        'mae_pass': mae <= mae_threshold,
        'rmse': rmse,
        'rmse_pass': rmse <= 1.5 * mae_threshold,
        'mape': mape,
        'mape_pass': mape <= 20,
        'smape': smape,
        'smape_pass': smape <= 25,
    }


def main():
    logger.info("=" * 70)
    logger.info("DISTRICT-LEVEL PRODUCTION FORECASTING PIPELINE")
    logger.info("Target: MAE ≤ 10% mean, SMAPE ≤ 25%, Coverage ≈ 80%")
    logger.info("=" * 70)
    
    # Hardware
    if torch.cuda.is_available():
        accelerator = "cuda"
        torch.set_float32_matmul_precision('medium')
        batch_size = 32  # Smaller batch for fewer series
        precision = "bf16-mixed"
    else:
        accelerator = "cpu"
        batch_size = 16
        precision = "32"
    
    logger.info(f"Accelerator: {accelerator}")

    # Load Data
    logger.info("Loading data...")
    data = load_data(cleaned=True)
    df = data['biometric']
    df['pincode'] = df['pincode'].astype(str)
    df['date'] = pd.to_datetime(df['date'])
    
    if 'district' not in df.columns:
        logger.error("District column not found! Cannot proceed.")
        return
    
    target = 'bio_age_5_17'
    
    # STEP 1: Aggregate to district weekly
    district_df = aggregate_to_district_weekly(df, target)
    
    # STEP 2: Preprocess
    district_df = preprocess_district_data(district_df, target)
    
    # Calculate mean
    mean_y = district_df[target].mean()
    logger.info(f"District weekly mean: {mean_y:.2f}")
    logger.info(f"Required MAE: ≤ {0.10 * mean_y:.2f} (10% of mean)")
    
    # STEP 3: Configure TFT
    config = ForecastConfig(
        target=target,
        
        # 6 weeks history, 2 weeks ahead (fits in 20 weeks with validation split)
        max_encoder_length=6,
        max_prediction_length=2,
        
        batch_size=batch_size,
        learning_rate=0.0003,  # Very low for stability
        max_epochs=150,        # More epochs for fewer series
        
        # Large model - we have compute budget with fewer series
        hidden_size=256,
        attention_heads=8,
        dropout=0.15,
        hidden_continuous_size=64,
        output_size=7,
        
        gradient_clip_val=0.5,
        early_stopping_patience=30,
        reduce_on_plateau_patience=12,
        
        accelerator=accelerator,
        num_workers=0,
        precision=precision,
    )
    
    logger.info(f"Model config: hidden={config.hidden_size}, heads={config.attention_heads}")

    # Initialize
    forecaster = AadhaarForecaster(config)
    
    # Prepare with lag features
    additional_reals = ['lag_1', 'lag_2', 'lag_4', 'rolling_4w', 'rolling_8w', 'pincode_count']
    if 'total_updates' in district_df.columns:
        additional_reals.append('total_updates')
    
    # Use district as group_id instead of pincode
    train_ds, val_ds = forecaster.prepare_data(
        district_df,
        pincode_col='district',  # Using district as the group identifier
        date_col='date',
        additional_static_categoricals=['state'] if 'state' in district_df.columns else [],
        additional_time_varying_known_reals=additional_reals
    )
    
    # Train
    logger.info("Training district-level model...")
    results = forecaster.train(
        train_ds, 
        val_ds,
        checkpoint_dir="outputs/models/district_checkpoints"
    )
    
    logger.info(f"Training Complete. Best Val Loss: {results['best_val_loss']:.4f}")

    # Evaluate
    logger.info("Evaluating with strict thresholds...")
    prediction_result = forecaster.predict(val_ds)
    
    median_idx = prediction_result.predictions.shape[2] // 2
    median_preds = prediction_result.predictions[:, :, median_idx]
    actuals = prediction_result.actuals
    
    metrics = calculate_strict_metrics(median_preds, actuals, mean_y)
    
    # Coverage
    lower = prediction_result.predictions[:, :, 1].flatten()
    upper = prediction_result.predictions[:, :, -2].flatten()
    actual_flat = actuals.flatten()
    coverage = np.mean((actual_flat >= lower) & (actual_flat <= upper)) * 100
    coverage_pass = 75 <= coverage <= 85
    
    # Report
    logger.info("=" * 70)
    logger.info("PRODUCTION THRESHOLD EVALUATION - DISTRICT LEVEL")
    logger.info("=" * 70)
    logger.info(f"  District Weekly Mean: {mean_y:.2f}")
    logger.info("")
    logger.info(f"  MAE:      {metrics['mae']:.2f} ({metrics['mae_pct']:.1f}% of mean) [threshold: ≤10%] {'✅' if metrics['mae_pass'] else '❌'}")
    logger.info(f"  RMSE:     {metrics['rmse']:.2f} [threshold: ≤{1.5 * metrics['mae_threshold']:.2f}] {'✅' if metrics['rmse_pass'] else '❌'}")
    logger.info(f"  MAPE:     {metrics['mape']:.1f}% [threshold: ≤20%] {'✅' if metrics['mape_pass'] else '❌'}")
    logger.info(f"  SMAPE:    {metrics['smape']:.1f}% [threshold: ≤25%] {'✅' if metrics['smape_pass'] else '❌'}")
    logger.info(f"  Coverage: {coverage:.1f}% [threshold: 75-85%] {'✅' if coverage_pass else '❌'}")
    logger.info("")
    
    passed = sum([metrics['mae_pass'], metrics['mape_pass'], metrics['smape_pass'], coverage_pass])
    
    if passed == 4:
        logger.info("🏆 DISTRICT MODEL IS PRODUCTION READY!")
    elif passed >= 3:
        logger.info(f"✅ Passed {passed}/4 - Close to production ready")
    else:
        logger.info(f"⚠️ Passed {passed}/4 - Needs more work")
    
    logger.info("=" * 70)
    
    # Save
    save_path = "outputs/models/district_tft_model.pt"
    forecaster.save_model(save_path)
    logger.info(f"Model saved: {save_path}")
    
    # Plots
    forecaster.plot_predictions(prediction_result, save_path="outputs/figures/district_predictions.png")
    forecaster.plot_metrics_summary(prediction_result, save_path="outputs/figures/district_metrics.png")


if __name__ == "__main__":
    main()
