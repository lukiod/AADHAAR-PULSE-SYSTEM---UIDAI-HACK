#!/usr/bin/env python
"""
Unified Training Script for Aadhaar Pulse Analytics System

This script trains all models in the system:
1. TFT (Temporal Fusion Transformer) - Forecasting
2. NB-CUSUM - Statistical anomaly detection  
3. GAT-AE - Graph-based anomaly detection
4. Migration Detector - Granger Causality analysis

Usage:
    python train_all_models.py                    # Train all models
    python train_all_models.py --model tft        # Train only TFT
    python train_all_models.py --model anomaly    # Train NB-CUSUM + GAT-AE
    python train_all_models.py --model migration  # Train migration detector
"""

import sys
import os
import argparse
import logging
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("TrainAll")


def setup_device():
    """Setup compute device."""
    if torch.cuda.is_available():
        device = "cuda"
        torch.set_float32_matmul_precision('medium')
        logger.info(f"Using CUDA: {torch.cuda.get_device_name()}")
    else:
        device = "cpu"
        logger.info("Using CPU")
    return device


def load_training_data():
    """Load and prepare training data."""
    from src.data.loader import load_data
    
    logger.info("Loading data...")
    data = load_data(cleaned=True)
    
    logger.info(f"  Biometric: {len(data['biometric']):,} rows")
    logger.info(f"  Demographic: {len(data['demographic']):,} rows")
    logger.info(f"  Enrolment: {len(data['enrolment']):,} rows")
    
    return data


# ============================================================================
# TFT FORECASTING MODEL TRAINING
# ============================================================================

def train_tft_model(data: dict, device: str, save_dir: str = "outputs/models"):
    """
    Train TFT (Temporal Fusion Transformer) for forecasting.
    
    This trains on weekly-aggregated biometric update data.
    """
    from src.forecasting.tft_model import AadhaarForecaster, ForecastConfig
    
    logger.info("=" * 70)
    logger.info("TRAINING: TFT Forecasting Model")
    logger.info("=" * 70)
    
    # Prepare data
    df = data['biometric'].copy()
    df['pincode'] = df['pincode'].astype(str)
    df['date'] = pd.to_datetime(df['date'])
    target = 'bio_age_5_17'
    
    # Aggregate to weekly
    logger.info("Aggregating to weekly data...")
    df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.dayofweek, unit='D')
    
    agg_dict = {target: 'sum'}
    for col in ['state', 'district']:
        if col in df.columns:
            agg_dict[col] = 'first'
    
    weekly_df = df.groupby(['pincode', 'week_start']).agg(agg_dict).reset_index()
    weekly_df = weekly_df.rename(columns={'week_start': 'date'})
    
    # ===== PRODUCTION-GRADE PREPROCESSING (from train_production_grade.py) =====
    
    # 1. Outlier capping at 99th percentile
    cap = weekly_df[target].quantile(0.99)
    outliers = (weekly_df[target] > cap).sum()
    weekly_df[target] = weekly_df[target].clip(upper=cap)
    logger.info(f"  Capped {outliers:,} outliers at {cap:.0f}")
    
    # 2. Filter pincodes with sufficient data (at least 20 weeks)
    counts = weekly_df.groupby('pincode').size()
    valid_pincodes = counts[counts >= 20].index
    removed = weekly_df['pincode'].nunique() - len(valid_pincodes)
    weekly_df = weekly_df[weekly_df['pincode'].isin(valid_pincodes)].reset_index(drop=True)
    logger.info(f"  Removed {removed} pincodes with insufficient history")
    
    # 3. Remove sparse pincodes (>30% zeros)
    zero_pct = weekly_df.groupby('pincode')[target].transform(lambda x: (x == 0).mean())
    sparse_pincodes = weekly_df[zero_pct > 0.3]['pincode'].nunique()
    weekly_df = weekly_df[zero_pct <= 0.3].reset_index(drop=True)
    logger.info(f"  Removed {sparse_pincodes} sparse pincodes (>30% zeros)")
    
    logger.info(f"  Weekly rows: {len(weekly_df):,}")
    logger.info(f"  Pincodes: {weekly_df['pincode'].nunique()}")
    
    # 4. Add lag features (matching production config)
    weekly_df = weekly_df.sort_values(['pincode', 'date']).reset_index(drop=True)
    weekly_df['lag_1'] = weekly_df.groupby('pincode')[target].shift(1)
    weekly_df['lag_2'] = weekly_df.groupby('pincode')[target].shift(2)
    weekly_df['rolling_4w'] = weekly_df.groupby('pincode')[target].transform(
        lambda x: x.rolling(4, min_periods=1).mean()
    )
    
    # Fill NaN lags with column mean
    weekly_df['lag_1'] = weekly_df['lag_1'].fillna(weekly_df[target].mean())
    weekly_df['lag_2'] = weekly_df['lag_2'].fillna(weekly_df[target].mean())
    
    # Configure model - PRODUCTION GRADE settings (matches train_production_grade.py)
    batch_size = 64 if device == "cuda" else 32
    precision = "bf16-mixed" if device == "cuda" else "32"
    
    config = ForecastConfig(
        target=target,
        
        # Weekly horizon: 12 weeks history, 4 weeks ahead
        max_encoder_length=12,      # 12 weeks = 3 months history
        max_prediction_length=4,    # 4 weeks ahead
        
        batch_size=batch_size,
        learning_rate=0.0005,       # Very low LR for stability
        max_epochs=100,             # Full training
        
        # Large model for production
        hidden_size=160,
        attention_heads=8,
        dropout=0.2,
        hidden_continuous_size=48,
        output_size=7,
        
        # Stability settings
        gradient_clip_val=0.5,
        early_stopping_patience=25,
        reduce_on_plateau_patience=10,
        
        accelerator=device,
        num_workers=0,
        precision=precision,
    )
    
    # Initialize and train
    forecaster = AadhaarForecaster(config)
    
    static_cats = ['state', 'district'] if 'state' in weekly_df.columns else []
    
    train_ds, val_ds = forecaster.prepare_data(
        weekly_df,
        pincode_col='pincode',
        date_col='date',
        additional_static_categoricals=static_cats,
        additional_time_varying_known_reals=['lag_1', 'lag_2', 'rolling_4w']
    )
    
    logger.info("Training TFT model...")
    checkpoint_dir = f"{save_dir}/tft_checkpoints"
    results = forecaster.train(train_ds, val_ds, checkpoint_dir=checkpoint_dir)
    
    logger.info(f"Best validation loss: {results['best_val_loss']:.4f}")
    
    # Save model
    save_path = f"{save_dir}/tft_forecaster.pt"
    forecaster.save_model(save_path)
    logger.info(f"TFT model saved to: {save_path}")
    
    return forecaster


# ============================================================================
# NB-CUSUM ANOMALY DETECTION TRAINING
# ============================================================================

def train_nb_cusum(data: dict, save_dir: str = "outputs/models"):
    """
    Train NB-CUSUM anomaly detectors for each pincode.
    
    NB-CUSUM is fitted per-pincode to learn normal patterns.
    """
    from src.anomaly.nb_cusum import NegativeBinomialCUSUM, BayesianHierarchicalSmoothing
    import pickle
    
    logger.info("=" * 70)
    logger.info("TRAINING: NB-CUSUM Anomaly Detection")
    logger.info("=" * 70)
    
    df = data['biometric'].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['pincode'] = df['pincode'].astype(str)
    
    target = 'bio_age_5_17'
    
    # First, fit Bayesian Hierarchical model for smoothed rates
    logger.info("Fitting Bayesian Hierarchical model...")
    bhs = BayesianHierarchicalSmoothing(shrinkage_strength=0.5)
    bhs.fit(df, value_col=target, pincode_col='pincode', 
            district_col='district', state_col='state')
    
    smoothed_rates = bhs.get_all_smoothed_rates()
    logger.info(f"  Smoothed {len(smoothed_rates)} pincodes")
    
    # Fit NB-CUSUM per pincode
    logger.info("Fitting NB-CUSUM detectors...")
    
    pincodes = df['pincode'].unique()
    cusum_models = {}
    anomalies_detected = 0
    
    for i, pincode in enumerate(pincodes):
        if (i + 1) % 500 == 0:
            logger.info(f"  Progress: {i+1}/{len(pincodes)} pincodes")
        
        pincode_data = df[df['pincode'] == pincode].sort_values('date')
        
        if len(pincode_data) < 30:
            continue
        
        values = pincode_data[target].values
        
        # Use first 70% for training, rest for detection
        split_idx = int(len(values) * 0.7)
        train_data = values[:split_idx]
        detect_data = values[split_idx:]
        
        # Fit and detect
        detector = NegativeBinomialCUSUM(h=5.0)
        detector.fit(train_data)
        alarms_pos, alarms_neg = detector.detect(detect_data)
        
        cusum_models[pincode] = {
            'mu0': detector.mu0,
            'r': detector.r,
            'h': detector.h,
            'n_anomalies': int(alarms_pos.sum() + alarms_neg.sum())
        }
        anomalies_detected += alarms_pos.sum() + alarms_neg.sum()
    
    logger.info(f"  Fitted {len(cusum_models)} CUSUM models")
    logger.info(f"  Total anomalies detected: {anomalies_detected}")
    
    # Save models
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    with open(f"{save_dir}/nb_cusum_models.pkl", 'wb') as f:
        pickle.dump(cusum_models, f)
    
    with open(f"{save_dir}/bayesian_hierarchical.pkl", 'wb') as f:
        pickle.dump(bhs, f)
    
    logger.info(f"NB-CUSUM models saved to: {save_dir}/nb_cusum_models.pkl")
    
    return cusum_models, bhs


# ============================================================================
# GAT-AE GRAPH ANOMALY DETECTION TRAINING
# ============================================================================

def train_gat_ae(data: dict, device: str, save_dir: str = "outputs/models"):
    """
    Train GAT-AE (Graph Attention Autoencoder) for anomaly detection.
    """
    from src.anomaly.gat_autoencoder import GATAutoencoder, prepare_graph_data
    
    logger.info("=" * 70)
    logger.info("TRAINING: GAT-AE Graph Anomaly Detection")
    logger.info("=" * 70)
    
    df = data['biometric'].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['pincode'] = df['pincode'].astype(str)
    
    # Aggregate to district level for graph structure
    logger.info("Preparing graph structure...")
    district_df = df.groupby(['date', 'district']).agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'state': 'first'
    }).reset_index()
    
    # Create adjacency matrix (districts in same state are connected)
    districts = district_df['district'].unique()
    n_districts = len(districts)
    
    logger.info(f"  Districts: {n_districts}")
    
    # Prepare node features
    logger.info("Preparing node features...")
    
    # Pivot to get time series per district
    pivot_df = district_df.pivot(index='date', columns='district', values='bio_age_5_17')
    pivot_df = pivot_df.fillna(0)
    
    # Features: normalized values + lagged values
    X = pivot_df.values.T  # Shape: (n_districts, n_timesteps)
    X_normalized = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    
    # Simple adjacency: fully connected within state
    state_map = district_df.drop_duplicates('district').set_index('district')['state'].to_dict()
    
    edge_index = []
    for i, d1 in enumerate(districts):
        for j, d2 in enumerate(districts):
            if i != j and state_map.get(d1) == state_map.get(d2):
                edge_index.append([i, j])
    
    if not edge_index:
        # Fallback: fully connected graph
        for i in range(n_districts):
            for j in range(n_districts):
                if i != j:
                    edge_index.append([i, j])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    logger.info(f"  Edges: {edge_index.shape[1]}")
    
    # Initialize and train GAT-AE - PRODUCTION GRADE config
    in_features = min(X_normalized.shape[1], 60)  # Use more features for complexity
    X_input = X_normalized[:, :in_features]
    
    # Larger, more complex model for better results
    model = GATAutoencoder(
        in_features=in_features,
        hidden_dim=128,        # Increased from 32
        latent_dim=64,         # Increased from 16
        heads=8               # Increased from 4
    )
    
    if device == "cuda":
        model = model.cuda()
        X_tensor = torch.tensor(X_input, dtype=torch.float32).cuda()
        edge_index = edge_index.cuda()
    else:
        X_tensor = torch.tensor(X_input, dtype=torch.float32)
    
    # Training loop with better hyperparameters
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
    
    logger.info("Training GAT-AE (production-grade)...")
    n_epochs = 300  # Increased from 100 for better convergence
    
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        
        z, x_recon = model(X_tensor, edge_index)
        loss = torch.nn.functional.mse_loss(x_recon, X_tensor)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()
        scheduler.step()
        
        if (epoch + 1) % 50 == 0:
            logger.info(f"  Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
    
    # Compute anomaly scores
    model.eval()
    with torch.no_grad():
        z, x_recon = model(X_tensor, edge_index)
        recon_error = torch.mean((X_tensor - x_recon) ** 2, dim=1)
        
    threshold = torch.quantile(recon_error, 0.95)
    anomalies = recon_error > threshold
    
    logger.info(f"  Anomalous districts: {anomalies.sum().item()}/{n_districts}")
    
    # Save model
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'districts': list(districts),
        'threshold': threshold.item()
    }, f"{save_dir}/gat_ae_model.pt")
    
    logger.info(f"GAT-AE model saved to: {save_dir}/gat_ae_model.pt")
    
    return model


# ============================================================================
# MIGRATION DETECTOR TRAINING
# ============================================================================

def train_migration_detector(data: dict, save_dir: str = "outputs/models"):
    """
    Train migration detection using Granger causality.
    """
    from src.trends.migration import MigrationDetector, detect_migration_corridors
    import pickle
    
    logger.info("=" * 70)
    logger.info("TRAINING: Migration Detector (Granger Causality)")
    logger.info("=" * 70)
    
    df = data['demographic'].copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Calculate total demographic updates
    df['demographic_updates'] = df['demo_age_5_17'] + df['demo_age_17_']
    
    # Aggregate to district-weekly level
    df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.dayofweek, unit='D')
    
    district_weekly = df.groupby(['district', 'week_start']).agg({
        'demographic_updates': 'sum',
        'state': 'first'
    }).reset_index()
    district_weekly = district_weekly.rename(columns={'week_start': 'date'})
    
    logger.info(f"  Districts: {district_weekly['district'].nunique()}")
    logger.info(f"  Weeks: {district_weekly['date'].nunique()}")
    
    # Detect migration corridors
    logger.info("Running Granger causality analysis...")
    
    corridors = detect_migration_corridors(
        district_weekly,
        value_col='demographic_updates',
        district_col='district',
        date_col='date',
        top_n=20
    )
    
    if len(corridors) > 0:
        logger.info(f"  Significant corridors detected: {len(corridors)}")
        logger.info("  Top 5 corridors:")
        for _, row in corridors.head().iterrows():
            logger.info(f"    {row['source']} → {row['target']} (p={row['p_value']:.4f}, lag={row['lag_weeks']}w)")
    else:
        logger.info("  No significant migration corridors detected")
    
    # Save results
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    corridors.to_csv(f"{save_dir}/migration_corridors.csv", index=False)
    
    logger.info(f"Migration corridors saved to: {save_dir}/migration_corridors.csv")
    
    return corridors


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Aadhaar Pulse Analytics Models")
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'tft', 'anomaly', 'migration'],
                       help='Which model(s) to train')
    parser.add_argument('--save-dir', type=str, default='outputs/models/final',
                       help='Directory to save trained models (default: outputs/models/final)')
    parser.add_argument('--parallel', action='store_true', default=True,
                       help='Train models in parallel (default: True)')
    parser.add_argument('--sequential', action='store_true',
                       help='Train models sequentially (overrides --parallel)')
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("AADHAAR PULSE ANALYTICS - MODEL TRAINING")
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)
    
    # Setup
    device = setup_device()
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data once (shared across all training)
    data = load_training_data()
    
    # Determine if parallel training
    use_parallel = args.parallel and not args.sequential and args.model == 'all'
    
    if use_parallel:
        logger.info("🚀 PARALLEL TRAINING MODE - All models training simultaneously!")
        logger.info("=" * 70)
        
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading
        
        # Define training tasks
        tasks = {}
        
        def train_with_logging(name, func, *func_args):
            """Wrapper to add thread-safe logging."""
            thread_name = threading.current_thread().name
            try:
                logger.info(f"[{thread_name}] Starting {name}...")
                result = func(*func_args)
                logger.info(f"[{thread_name}] ✅ {name} completed successfully!")
                return name, True, result
            except Exception as e:
                logger.error(f"[{thread_name}] ❌ {name} failed: {e}")
                import traceback
                traceback.print_exc()
                return name, False, str(e)
        
        # Submit all tasks to thread pool
        # Using ThreadPoolExecutor because PyTorch releases GIL during GPU operations
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="Train") as executor:
            futures = {}
            
            # GPU-intensive tasks
            futures['TFT'] = executor.submit(
                train_with_logging, 'TFT Forecasting', 
                train_tft_model, data, device, args.save_dir
            )
            futures['GAT-AE'] = executor.submit(
                train_with_logging, 'GAT-AE Anomaly Detection',
                train_gat_ae, data, device, args.save_dir
            )
            
            # CPU-intensive tasks (can run alongside GPU tasks)
            futures['NB-CUSUM'] = executor.submit(
                train_with_logging, 'NB-CUSUM Anomaly Detection',
                train_nb_cusum, data, args.save_dir
            )
            futures['Migration'] = executor.submit(
                train_with_logging, 'Migration Detector',
                train_migration_detector, data, args.save_dir
            )
            
            # Wait for all to complete and collect results
            results = {}
            for future in as_completed(futures.values()):
                name, success, result = future.result()
                results[name] = {'success': success, 'result': result}
        
        # Summary
        logger.info("=" * 70)
        logger.info("PARALLEL TRAINING SUMMARY")
        logger.info("=" * 70)
        for name, info in results.items():
            status = "✅ SUCCESS" if info['success'] else "❌ FAILED"
            logger.info(f"  {name}: {status}")
    
    else:
        # Sequential training (original behavior)
        logger.info("📝 SEQUENTIAL TRAINING MODE")
        logger.info("=" * 70)
        
        if args.model in ['all', 'tft']:
            try:
                train_tft_model(data, device, args.save_dir)
            except Exception as e:
                logger.error(f"TFT training failed: {e}")
                import traceback
                traceback.print_exc()
        
        if args.model in ['all', 'anomaly']:
            try:
                train_nb_cusum(data, args.save_dir)
            except Exception as e:
                logger.error(f"NB-CUSUM training failed: {e}")
                import traceback
                traceback.print_exc()
            
            try:
                train_gat_ae(data, device, args.save_dir)
            except Exception as e:
                logger.error(f"GAT-AE training failed: {e}")
                import traceback
                traceback.print_exc()
        
        if args.model in ['all', 'migration']:
            try:
                train_migration_detector(data, args.save_dir)
            except Exception as e:
                logger.error(f"Migration detector training failed: {e}")
                import traceback
                traceback.print_exc()
    
    logger.info("=" * 70)
    logger.info(f"Training completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Models saved to: {args.save_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
