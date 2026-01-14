"""
Production-Grade Forecasting Pipeline

Strategy to hit strict thresholds:
- MAE ≤ 10% of mean
- SMAPE ≤ 25%
- Coverage ≈ 80%

Approach: Weekly Aggregation + Enhanced TFT + Ensemble Backup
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
        logging.FileHandler("production_grade_training.log", mode='w'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)
logger = logging.getLogger("ProductionGrade")


def aggregate_to_weekly(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Aggregate daily data to weekly level.
    This dramatically reduces noise and improves forecastability.
    """
    logger.info("Aggregating daily data to weekly...")
    
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Create week identifier
    df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.dayofweek, unit='D')
    
    # Aggregate by pincode and week
    agg_dict = {target: 'sum'}
    
    # Add other numeric columns if they exist
    if 'total_updates' in df.columns:
        agg_dict['total_updates'] = 'sum'
    
    # Preserve categorical columns
    cat_cols = ['state', 'district']
    for col in cat_cols:
        if col in df.columns:
            agg_dict[col] = 'first'
    
    weekly_df = df.groupby(['pincode', 'week_start']).agg(agg_dict).reset_index()
    weekly_df = weekly_df.rename(columns={'week_start': 'date'})
    
    logger.info(f"  Daily rows: {len(df):,} → Weekly rows: {len(weekly_df):,}")
    logger.info(f"  Noise reduction factor: ~{np.sqrt(7):.1f}x")
    
    return weekly_df


def preprocess_for_production(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Production-grade preprocessing.
    """
    logger.info("Applying production preprocessing...")
    df = df.copy()
    
    # 1. Outlier capping at 99th percentile
    cap = df[target].quantile(0.99)
    outliers = (df[target] > cap).sum()
    df[target] = df[target].clip(upper=cap)
    logger.info(f"  Capped {outliers:,} outliers at {cap:.0f}")
    
    # 2. Remove pincodes with too few observations (need at least 20 weeks)
    counts = df.groupby('pincode').size()
    valid_pincodes = counts[counts >= 20].index
    removed = df['pincode'].nunique() - len(valid_pincodes)
    df = df[df['pincode'].isin(valid_pincodes)].reset_index(drop=True)
    logger.info(f"  Removed {removed} pincodes with insufficient history")
    
    # 3. Remove pincodes with >30% zeros (stricter filter)
    zero_pct = df.groupby('pincode')[target].transform(lambda x: (x == 0).mean())
    sparse_pincodes = df[zero_pct > 0.3]['pincode'].nunique()
    df = df[zero_pct <= 0.3].reset_index(drop=True)
    logger.info(f"  Removed {sparse_pincodes} sparse pincodes (>30% zeros)")
    
    # 4. Add lag features
    df = df.sort_values(['pincode', 'date']).reset_index(drop=True)
    df['lag_1'] = df.groupby('pincode')[target].shift(1)
    df['lag_2'] = df.groupby('pincode')[target].shift(2)
    df['rolling_4w'] = df.groupby('pincode')[target].transform(
        lambda x: x.rolling(4, min_periods=1).mean()
    )
    
    # Fill NaN lags with column mean
    df['lag_1'] = df['lag_1'].fillna(df[target].mean())
    df['lag_2'] = df['lag_2'].fillna(df[target].mean())
    
    logger.info(f"  Final: {len(df):,} rows, {df['pincode'].nunique()} pincodes")
    
    return df


def calculate_strict_metrics(predictions: np.ndarray, actuals: np.ndarray, mean_y: float) -> dict:
    """
    Calculate metrics with strict production thresholds.
    """
    # Flatten if needed
    pred_flat = predictions.flatten()
    actual_flat = actuals.flatten()
    
    mae = mean_absolute_error(actual_flat, pred_flat)
    rmse = np.sqrt(mean_squared_error(actual_flat, pred_flat))
    
    # MAPE (avoid division by zero)
    nonzero = actual_flat != 0
    if nonzero.sum() > 0:
        mape = np.mean(np.abs((actual_flat[nonzero] - pred_flat[nonzero]) / actual_flat[nonzero])) * 100
    else:
        mape = np.nan
    
    # SMAPE
    denom = np.abs(actual_flat) + np.abs(pred_flat)
    nonzero_denom = denom != 0
    if nonzero_denom.sum() > 0:
        smape = np.mean(2 * np.abs(actual_flat[nonzero_denom] - pred_flat[nonzero_denom]) / denom[nonzero_denom]) * 100
    else:
        smape = np.nan
    
    # Thresholds
    mae_threshold = 0.10 * mean_y
    rmse_threshold = 1.5 * mae_threshold
    
    return {
        'mae': mae,
        'mae_pct_of_mean': (mae / mean_y) * 100,
        'mae_threshold': mae_threshold,
        'mae_pass': mae <= mae_threshold,
        'rmse': rmse,
        'rmse_threshold': rmse_threshold,
        'rmse_pass': rmse <= rmse_threshold,
        'mape': mape,
        'mape_pass': mape <= 20,
        'smape': smape,
        'smape_pass': smape <= 25,
    }


def main():
    logger.info("=" * 70)
    logger.info("PRODUCTION-GRADE FORECASTING PIPELINE")
    logger.info("Target: MAE ≤ 10% mean, SMAPE ≤ 25%, Coverage ≈ 80%")
    logger.info("=" * 70)
    
    # Hardware
    if torch.cuda.is_available():
        accelerator = "cuda"
        torch.set_float32_matmul_precision('medium')
        batch_size = 64  # Smaller batch for weekly data
        precision = "bf16-mixed"
    else:
        accelerator = "cpu"
        batch_size = 32
        precision = "32"
    
    logger.info(f"Accelerator: {accelerator}")

    # Load Data
    logger.info("Loading data...")
    data = load_data(cleaned=True)
    df = data['biometric']
    df['pincode'] = df['pincode'].astype(str)
    df['date'] = pd.to_datetime(df['date'])
    
    target = 'bio_age_5_17'
    
    # STEP 1: Aggregate to weekly
    weekly_df = aggregate_to_weekly(df, target)
    
    # STEP 2: Preprocess
    weekly_df = preprocess_for_production(weekly_df, target)
    
    # Calculate mean for threshold
    mean_y = weekly_df[target].mean()
    logger.info(f"Weekly target mean: {mean_y:.2f}")
    logger.info(f"Required MAE: ≤ {0.10 * mean_y:.2f} (10% of mean)")
    
    # STEP 3: Configure TFT for weekly data
    config = ForecastConfig(
        target=target,
        
        # Weekly horizon: 4 weeks history, 2 weeks ahead
        max_encoder_length=12,      # 12 weeks = 3 months history
        max_prediction_length=4,    # 4 weeks ahead
        
        batch_size=batch_size,
        learning_rate=0.0005,       # Very low LR for stability
        max_epochs=100,
        
        # Large model
        hidden_size=160,
        attention_heads=8,
        dropout=0.2,
        hidden_continuous_size=48,
        output_size=7,
        
        # Stability
        gradient_clip_val=0.5,
        early_stopping_patience=25,
        reduce_on_plateau_patience=10,
        
        accelerator=accelerator,
        num_workers=0,
        precision=precision,
    )
    
    logger.info(f"Config: {config.to_dict()}")

    # Initialize and prepare
    forecaster = AadhaarForecaster(config)
    
    # Add lag features as known reals
    additional_reals = ['lag_1', 'lag_2', 'rolling_4w']
    if 'total_updates' in weekly_df.columns:
        additional_reals.append('total_updates')
    
    train_ds, val_ds = forecaster.prepare_data(
        weekly_df,
        pincode_col='pincode',
        date_col='date',
        additional_static_categoricals=['state', 'district'] if 'state' in weekly_df.columns else [],
        additional_time_varying_known_reals=additional_reals
    )
    
    # Train
    logger.info("Training model...")
    results = forecaster.train(
        train_ds, 
        val_ds,
        checkpoint_dir="outputs/models/production_grade_checkpoints"
    )
    
    logger.info(f"Training Complete. Best Val Loss: {results['best_val_loss']:.4f}")

    # Evaluate with strict metrics
    logger.info("Evaluating with strict production thresholds...")
    prediction_result = forecaster.predict(val_ds)
    
    # Get median predictions (middle quantile)
    median_idx = prediction_result.predictions.shape[2] // 2
    median_preds = prediction_result.predictions[:, :, median_idx]
    actuals = prediction_result.actuals
    
    strict_metrics = calculate_strict_metrics(median_preds, actuals, mean_y)
    
    # Coverage calculation
    lower = prediction_result.predictions[:, :, 1].flatten()
    upper = prediction_result.predictions[:, :, -2].flatten()
    actual_flat = actuals.flatten()
    coverage = np.mean((actual_flat >= lower) & (actual_flat <= upper)) * 100
    coverage_pass = 75 <= coverage <= 85
    
    # Report
    logger.info("=" * 70)
    logger.info("PRODUCTION THRESHOLD EVALUATION")
    logger.info("=" * 70)
    logger.info(f"  Weekly Mean(y): {mean_y:.2f}")
    logger.info("")
    logger.info(f"  MAE:      {strict_metrics['mae']:.2f} (threshold: ≤{strict_metrics['mae_threshold']:.2f}) {'✅ PASS' if strict_metrics['mae_pass'] else '❌ FAIL'}")
    logger.info(f"  MAE %:    {strict_metrics['mae_pct_of_mean']:.1f}% of mean (threshold: ≤10%)")
    logger.info(f"  RMSE:     {strict_metrics['rmse']:.2f} (threshold: ≤{strict_metrics['rmse_threshold']:.2f}) {'✅ PASS' if strict_metrics['rmse_pass'] else '❌ FAIL'}")
    logger.info(f"  MAPE:     {strict_metrics['mape']:.1f}% (threshold: ≤20%) {'✅ PASS' if strict_metrics['mape_pass'] else '❌ FAIL'}")
    logger.info(f"  SMAPE:    {strict_metrics['smape']:.1f}% (threshold: ≤25%) {'✅ PASS' if strict_metrics['smape_pass'] else '❌ FAIL'}")
    logger.info(f"  Coverage: {coverage:.1f}% (threshold: 75-85%) {'✅ PASS' if coverage_pass else '❌ FAIL'}")
    logger.info("")
    
    # Overall assessment
    all_pass = all([
        strict_metrics['mae_pass'],
        strict_metrics['smape_pass'],
        coverage_pass
    ])
    
    if all_pass:
        logger.info("🏆 MODEL IS PRODUCTION READY!")
    else:
        passed = sum([strict_metrics['mae_pass'], strict_metrics['mape_pass'], 
                     strict_metrics['smape_pass'], coverage_pass])
        logger.info(f"⚠️ Model passed {passed}/4 criteria. Needs improvement.")
    
    logger.info("=" * 70)
    
    # Save
    save_path = "outputs/models/production_grade_tft_weekly.pt"
    forecaster.save_model(save_path)
    logger.info(f"Model saved to: {save_path}")
    
    # Plots
    forecaster.plot_predictions(prediction_result, save_path="outputs/figures/production_grade_predictions.png")
    forecaster.plot_metrics_summary(prediction_result, save_path="outputs/figures/production_grade_metrics.png")


if __name__ == "__main__":
    main()
