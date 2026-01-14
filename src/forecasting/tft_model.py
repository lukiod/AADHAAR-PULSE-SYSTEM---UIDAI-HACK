"""
Temporal Fusion Transformer (TFT) for Aadhaar Forecasting.

Implements a high-performance deep learning model for multi-horizon forecasting
of Aadhaar metrics (e.g., bio_age_5_17 updates) at the pincode level.

This is a production-grade implementation with:
- Robust error handling and input validation
- Comprehensive logging
- Model serialization and checkpointing
- Full evaluation metrics suite
- Visualization utilities

References:
    Lim et al. (2021): https://arxiv.org/abs/1912.09363
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, asdict

import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss, MAE, SMAPE, MAPE
from pytorch_forecasting.models.temporal_fusion_transformer.tuning import optimize_hyperparameters
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ForecastConfig:
    """Configuration dataclass for the forecaster."""
    target: str = 'bio_age_5_17'
    max_encoder_length: int = 60
    max_prediction_length: int = 30
    batch_size: int = 64
    learning_rate: float = 0.03
    max_epochs: int = 30
    hidden_size: int = 16
    attention_heads: int = 4
    dropout: float = 0.1
    hidden_continuous_size: int = 8
    output_size: int = 7  # Number of quantiles
    gradient_clip_val: float = 0.1
    early_stopping_patience: int = 10
    reduce_on_plateau_patience: int = 4
    
    # Hardware configuration
    accelerator: str = "auto"  # "auto", "cuda", "cpu", "mps"
    precision: str = "bf16-mixed"  # "32", "16-mixed", "bf16-mixed"
    num_workers: int = 0  # Set to 0 for Windows compatibility
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'ForecastConfig':
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__})


@dataclass
class PredictionResult:
    """Container for prediction outputs."""
    predictions: np.ndarray  # Shape: (batch, horizon, quantiles)
    actuals: np.ndarray  # Shape: (batch, horizon)
    encoder_values: np.ndarray  # Shape: (batch, encoder_len)
    metrics: Dict[str, float]
    
    def get_median_predictions(self) -> np.ndarray:
        """Return median (50th percentile) predictions."""
        median_idx = self.predictions.shape[2] // 2
        return self.predictions[:, :, median_idx]
    
    def get_prediction_intervals(self, lower_quantile_idx: int = 1, 
                                   upper_quantile_idx: int = -2) -> Tuple[np.ndarray, np.ndarray]:
        """Return lower and upper prediction bounds."""
        return self.predictions[:, :, lower_quantile_idx], self.predictions[:, :, upper_quantile_idx]


class AadhaarForecaster:
    """
    Production-grade wrapper for Temporal Fusion Transformer forecasting pipeline.
    
    Features:
    - Automatic device selection (CUDA/CPU/MPS)
    - Comprehensive data validation
    - Model checkpointing and serialization
    - Full evaluation metrics (MAE, RMSE, MAPE, sMAPE)
    - Production-ready visualization
    
    Example:
        >>> config = ForecastConfig(target='bio_age_5_17', max_epochs=10)
        >>> forecaster = AadhaarForecaster(config)
        >>> train_ds, val_ds = forecaster.prepare_data(df)
        >>> forecaster.train(train_ds, val_ds)
        >>> results = forecaster.evaluate(val_ds)
        >>> forecaster.save_model('models/tft_model.pt')
    """
    
    def __init__(self, config: Optional[Union[ForecastConfig, Dict]] = None):
        """
        Initialize forecaster with configuration.
        
        Args:
            config: ForecastConfig instance or dictionary with configuration.
                   If None, uses default configuration.
        """
        if config is None:
            self.config = ForecastConfig()
        elif isinstance(config, dict):
            self.config = ForecastConfig.from_dict(config)
        else:
            self.config = config
            
        self.model: Optional[TemporalFusionTransformer] = None
        self.training_dataset: Optional[TimeSeriesDataSet] = None
        self.trainer: Optional[pl.Trainer] = None
        self._min_date: Optional[pd.Timestamp] = None
        self._best_model_path: Optional[str] = None
        
        logger.info(f"Initialized AadhaarForecaster with config: {self.config.to_dict()}")
        
    def _validate_dataframe(self, df: pd.DataFrame, 
                           pincode_col: str, 
                           date_col: str) -> None:
        """Validate input dataframe structure and content."""
        required_cols = [pincode_col, date_col, self.config.target]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
            
        if df.empty:
            raise ValueError("Input dataframe is empty")
            
        # Check for valid date column
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            try:
                pd.to_datetime(df[date_col])
            except Exception as e:
                raise ValueError(f"Cannot convert '{date_col}' to datetime: {e}")
                
        # Check for negative target values (if using softplus normalization)
        if (df[self.config.target] < 0).any():
            logger.warning(f"Found negative values in target '{self.config.target}'. "
                          f"These will be clipped to 0 for softplus transformation.")
        
    def prepare_data(self, df: pd.DataFrame, 
                     pincode_col: str = 'pincode',
                     date_col: str = 'date',
                     additional_static_categoricals: Optional[List[str]] = None,
                     additional_time_varying_known_reals: Optional[List[str]] = None) -> Tuple[TimeSeriesDataSet, TimeSeriesDataSet]:
        """
        Prepare DataFrame for TFT training.
        
        Performs:
        1. Input validation
        2. Sorting and Time Index creation
        3. Feature Engineering (calendar features)
        4. Creation of TimeSeriesDataSet with proper encoders
        
        Args:
            df: Input dataframe with time series data
            pincode_col: Column name for group identifier (pincode)
            date_col: Column name for datetime
            additional_static_categoricals: Extra static categorical columns
            additional_time_varying_known_reals: Extra time-varying known continuous features
            
        Returns:
            Tuple of (training_dataset, validation_dataset)
            
        Raises:
            ValueError: If data validation fails or insufficient history exists
        """
        logger.info("Starting data preparation...")
        
        # Validate input
        self._validate_dataframe(df, pincode_col, date_col)
        
        df = df.copy()
        
        # Ensure correct types
        df[date_col] = pd.to_datetime(df[date_col])
        df[pincode_col] = df[pincode_col].astype(str)
        
        # Add calendar features
        df['year'] = df[date_col].dt.year.astype(str)
        df['month'] = df[date_col].dt.month.astype(str)
        df['day_of_week'] = df[date_col].dt.dayofweek.astype(str)
        df['day_of_month'] = df[date_col].dt.day.astype(str)
        df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(str)
        
        # Ensure target is float and handle NaNs
        nan_count = df[self.config.target].isna().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaNs in target '{self.config.target}'. Filling with 0.0.")
        df[self.config.target] = df[self.config.target].astype(float).fillna(0.0)
        
        # Clip negative values for softplus transformation
        negative_count = (df[self.config.target] < 0).sum()
        if negative_count > 0:
            logger.warning(f"Clipping {negative_count} negative values to 0.")
            df[self.config.target] = df[self.config.target].clip(lower=0.0)
        
        # Sort data
        df = df.sort_values([pincode_col, date_col]).reset_index(drop=True)
        
        # Create continuous time_idx
        self._min_date = df[date_col].min()
        df['time_idx'] = (df[date_col] - self._min_date).dt.days
        
        # Filter for sufficient history
        min_length = self.config.max_encoder_length + self.config.max_prediction_length
        group_counts = df.groupby(pincode_col).size()
        valid_groups = group_counts[group_counts >= min_length].index
        
        initial_groups = len(group_counts)
        df_filtered = df[df[pincode_col].isin(valid_groups)].reset_index(drop=True)
        
        if len(df_filtered) == 0:
            raise ValueError(
                f"No groups found with sufficient history (min {min_length} points). "
                f"Reduce max_encoder_length or max_prediction_length, or provide more data."
            )
        
        logger.info(f"Data prepared: {len(df_filtered):,} samples, "
                   f"{len(valid_groups):,}/{initial_groups:,} groups retained "
                   f"(filtered {initial_groups - len(valid_groups):,} groups with insufficient history)")
        
        # Build static categoricals list
        static_categoricals = []
        categorical_encoders = {}
        
        if 'state' in df.columns:
            static_categoricals.append('state')
            categorical_encoders['state'] = NaNLabelEncoder(add_nan=True, warn=False)
            
        if 'district' in df.columns:
            static_categoricals.append('district')
            categorical_encoders['district'] = NaNLabelEncoder(add_nan=True, warn=False)
            
        if additional_static_categoricals:
            for col in additional_static_categoricals:
                if col in df.columns and col not in static_categoricals:
                    static_categoricals.append(col)
                    categorical_encoders[col] = NaNLabelEncoder(add_nan=True, warn=False)
        
        # Time-varying categorical encoders
        categorical_encoders['month'] = NaNLabelEncoder(add_nan=True, warn=False)
        categorical_encoders['day_of_week'] = NaNLabelEncoder(add_nan=True, warn=False)
        
        # Time-varying known reals
        time_varying_known_reals = []
        if additional_time_varying_known_reals:
            time_varying_known_reals.extend([
                col for col in additional_time_varying_known_reals 
                if col in df.columns
            ])
        
        # Split cutoff
        max_time_idx = df_filtered['time_idx'].max()
        training_cutoff = max_time_idx - self.config.max_prediction_length
        
        train_df = df_filtered[df_filtered['time_idx'] <= training_cutoff]
        
        logger.info(f"Training data: time_idx 0 to {training_cutoff}")
        logger.info(f"Validation data: time_idx {training_cutoff + 1} to {max_time_idx}")
        
        # Create training dataset
        self.training_dataset = TimeSeriesDataSet(
            train_df,
            time_idx="time_idx",
            target=self.config.target,
            group_ids=[pincode_col],
            min_encoder_length=self.config.max_encoder_length // 2,
            max_encoder_length=self.config.max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=self.config.max_prediction_length,
            static_categoricals=static_categoricals,
            categorical_encoders=categorical_encoders,
            time_varying_known_categoricals=["month", "day_of_week"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=[self.config.target],
            time_varying_known_reals=time_varying_known_reals if time_varying_known_reals else [],
            target_normalizer=GroupNormalizer(
                groups=[pincode_col], 
                transformation="softplus"
            ),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True
        )
        
        # Create validation dataset
        validation_dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset,
            df_filtered,
            predict=True,
            stop_randomization=True
        )
        
        logger.info(f"Created TimeSeriesDataSet with {len(self.training_dataset)} training samples "
                   f"and {len(validation_dataset)} validation samples")
        
        return self.training_dataset, validation_dataset

    def _get_accelerator(self) -> str:
        """Determine the best available accelerator."""
        if self.config.accelerator != "auto":
            return self.config.accelerator
            
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def train(self, train_ds: TimeSeriesDataSet, 
              val_ds: TimeSeriesDataSet,
              checkpoint_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Train the TFT model.
        
        Args:
            train_ds: Training TimeSeriesDataSet
            val_ds: Validation TimeSeriesDataSet
            checkpoint_dir: Directory to save model checkpoints
            
        Returns:
            Dictionary with training results including best model path and metrics
        """
        if checkpoint_dir is None:
            checkpoint_dir = Path("lightning_logs")
        else:
            checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Create dataloaders
        train_dataloader = train_ds.to_dataloader(
            train=True,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            persistent_workers=self.config.num_workers > 0,
            pin_memory=torch.cuda.is_available()
        )
        
        val_dataloader = val_ds.to_dataloader(
            train=False,
            batch_size=self.config.batch_size * 4,  # Larger batch for validation
            num_workers=self.config.num_workers,
            persistent_workers=self.config.num_workers > 0,
            pin_memory=torch.cuda.is_available()
        )
        
        # Determine accelerator
        accelerator = self._get_accelerator()
        
        # Configure precision based on device
        precision = self.config.precision
        if accelerator == "cpu" and precision in ["16-mixed", "bf16-mixed"]:
            precision = "32"
            logger.warning("Mixed precision not supported on CPU, falling back to FP32")
        
        # Setup callbacks
        callbacks = [
            pl.callbacks.EarlyStopping(
                monitor="val_loss",
                min_delta=1e-4,
                patience=self.config.early_stopping_patience,
                verbose=True,
                mode="min"
            ),
            pl.callbacks.LearningRateMonitor(),
            pl.callbacks.ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="tft-{epoch:02d}-{val_loss:.4f}",
                monitor="val_loss",
                mode="min",
                save_top_k=3
            )
        ]
        
        # Setup trainer
        self.trainer = pl.Trainer(
            max_epochs=self.config.max_epochs,
            accelerator=accelerator,
            devices=1,
            precision=precision,
            enable_model_summary=True,
            gradient_clip_val=self.config.gradient_clip_val,
            callbacks=callbacks,
            logger=True,
            enable_progress_bar=True
        )
        
        # Initialize TFT model
        self.model = TemporalFusionTransformer.from_dataset(
            train_ds,
            learning_rate=self.config.learning_rate,
            hidden_size=self.config.hidden_size,
            attention_head_size=self.config.attention_heads,
            dropout=self.config.dropout,
            hidden_continuous_size=self.config.hidden_continuous_size,
            output_size=self.config.output_size,
            loss=QuantileLoss(),
            log_interval=0,  # Disable internal logging plots
            reduce_on_plateau_patience=self.config.reduce_on_plateau_patience,
        )
        
        logger.info(f"Starting training on {accelerator} with precision {precision}...")
        logger.info(f"Model has {sum(p.numel() for p in self.model.parameters()):,} parameters")
        
        # Train
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader
        )
        
        # Load best model
        self._best_model_path = self.trainer.checkpoint_callback.best_model_path
        logger.info(f"Best model saved at: {self._best_model_path}")
        
        if self._best_model_path:
            self.model = TemporalFusionTransformer.load_from_checkpoint(
                self._best_model_path,
                weights_only=False
            )
        
        return {
            "best_model_path": self._best_model_path,
            "best_val_loss": float(self.trainer.checkpoint_callback.best_model_score or 0),
            "epochs_trained": self.trainer.current_epoch,
            "accelerator": accelerator,
            "precision": precision
        }

    def predict(self, dataloader_or_dataset: Union[TimeSeriesDataSet, Any],
                return_index: bool = False) -> PredictionResult:
        """
        Generate predictions and compute metrics.
        
        Args:
            dataloader_or_dataset: TimeSeriesDataSet or DataLoader to predict on
            return_index: Whether to return index information
            
        Returns:
            PredictionResult containing predictions, actuals, and metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Create dataloader if needed
        if isinstance(dataloader_or_dataset, TimeSeriesDataSet):
            dataloader = dataloader_or_dataset.to_dataloader(
                train=False,
                batch_size=self.config.batch_size * 4,
                num_workers=self.config.num_workers
            )
        else:
            dataloader = dataloader_or_dataset
        
        # Get predictions
        prediction_output = self.model.predict(
            dataloader,
            mode="raw",
            return_x=True,
            return_index=return_index
        )
        
        # Extract tensors
        raw_predictions = prediction_output.output
        x = prediction_output.x
        
        predictions = raw_predictions.prediction.cpu().numpy()
        actuals = x["decoder_target"].cpu().numpy()
        encoder_values = x["encoder_target"].cpu().numpy()
        
        # Calculate metrics
        metrics = self._calculate_metrics(predictions, actuals)
        
        return PredictionResult(
            predictions=predictions,
            actuals=actuals,
            encoder_values=encoder_values,
            metrics=metrics
        )
    
    def _calculate_metrics(self, predictions: np.ndarray, 
                          actuals: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive forecast metrics."""
        # Use median prediction (middle quantile)
        median_idx = predictions.shape[2] // 2
        median_preds = predictions[:, :, median_idx]
        
        # Flatten arrays
        pred_flat = median_preds.flatten()
        actual_flat = actuals.flatten()
        
        # Filter out zeros for MAPE calculation
        nonzero_mask = actual_flat != 0
        
        metrics = {
            "mae": float(mean_absolute_error(actual_flat, pred_flat)),
            "rmse": float(np.sqrt(mean_squared_error(actual_flat, pred_flat))),
            "mse": float(mean_squared_error(actual_flat, pred_flat)),
        }
        
        # MAPE (only on non-zero actuals)
        if nonzero_mask.sum() > 0:
            metrics["mape"] = float(
                np.mean(np.abs((actual_flat[nonzero_mask] - pred_flat[nonzero_mask]) / 
                               actual_flat[nonzero_mask])) * 100
            )
        else:
            metrics["mape"] = float('nan')
        
        # Symmetric MAPE
        denominator = np.abs(actual_flat) + np.abs(pred_flat)
        nonzero_denom = denominator != 0
        if nonzero_denom.sum() > 0:
            metrics["smape"] = float(
                np.mean(2 * np.abs(actual_flat[nonzero_denom] - pred_flat[nonzero_denom]) / 
                        denominator[nonzero_denom]) * 100
            )
        else:
            metrics["smape"] = float('nan')
            
        # Coverage of prediction intervals (10th-90th percentile)
        lower = predictions[:, :, 1].flatten()
        upper = predictions[:, :, -2].flatten()
        coverage = np.mean((actual_flat >= lower) & (actual_flat <= upper))
        metrics["coverage_80"] = float(coverage * 100)
        
        return metrics
    
    def evaluate(self, val_dataset: Union[TimeSeriesDataSet, Any]) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            val_dataset: Validation TimeSeriesDataSet or DataLoader
            
        Returns:
            Dictionary with evaluation results and metrics
        """
        result = self.predict(val_dataset)
        
        logger.info("=" * 50)
        logger.info("EVALUATION METRICS")
        logger.info("=" * 50)
        for metric_name, value in result.metrics.items():
            logger.info(f"  {metric_name.upper()}: {value:.4f}")
        logger.info("=" * 50)
        
        return {
            "metrics": result.metrics,
            "n_samples": result.predictions.shape[0],
            "horizon": result.predictions.shape[1],
            "n_quantiles": result.predictions.shape[2]
        }
    
    def plot_predictions(self, 
                        result: PredictionResult,
                        n_samples: int = 6,
                        figsize: Tuple[int, int] = (16, 12),
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        Create publication-quality prediction visualizations.
        
        Args:
            result: PredictionResult from predict()
            n_samples: Number of samples to plot
            figsize: Figure size
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        n_samples = min(n_samples, result.predictions.shape[0])
        n_cols = min(3, n_samples)
        n_rows = (n_samples + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_samples == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        axes_flat = axes.flatten()
        
        median_idx = result.predictions.shape[2] // 2
        
        for idx in range(n_samples):
            ax = axes_flat[idx]
            
            # Historical data
            history = result.encoder_values[idx]
            history_x = np.arange(-len(history), 0)
            
            # Predictions and actuals
            horizon = result.predictions.shape[1]
            pred_x = np.arange(0, horizon)
            median_pred = result.predictions[idx, :, median_idx]
            lower_bound = result.predictions[idx, :, 1]
            upper_bound = result.predictions[idx, :, -2]
            actual = result.actuals[idx]
            
            # Plot
            ax.plot(history_x, history, 'b-', linewidth=1.5, 
                   label='History', alpha=0.7)
            ax.plot(pred_x, actual, 'g-', linewidth=2, 
                   label='Actual', marker='o', markersize=3)
            ax.plot(pred_x, median_pred, 'r--', linewidth=2, 
                   label='Prediction')
            ax.fill_between(pred_x, lower_bound, upper_bound, 
                          color='red', alpha=0.2, label='80% CI')
            
            ax.axvline(x=0, color='black', linestyle=':', alpha=0.5)
            ax.set_xlabel('Time Steps', fontsize=10)
            ax.set_ylabel('Value', fontsize=10)
            ax.set_title(f'Sample {idx + 1}', fontsize=12, fontweight='bold')
            ax.legend(loc='upper left', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_samples, len(axes_flat)):
            axes_flat[idx].set_visible(False)
        
        plt.tight_layout()
        fig.suptitle(
            f"TFT Predictions | MAE: {result.metrics['mae']:.2f} | "
            f"RMSE: {result.metrics['rmse']:.2f} | "
            f"Coverage: {result.metrics['coverage_80']:.1f}%",
            y=1.02, fontsize=14, fontweight='bold'
        )
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_metrics_summary(self, 
                            result: PredictionResult,
                            figsize: Tuple[int, int] = (14, 6),
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a summary visualization of prediction metrics.
        
        Args:
            result: PredictionResult from predict()
            figsize: Figure size
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        median_idx = result.predictions.shape[2] // 2
        median_preds = result.predictions[:, :, median_idx]
        
        # 1. Actual vs Predicted scatter
        ax1 = axes[0]
        ax1.scatter(result.actuals.flatten(), median_preds.flatten(), 
                   alpha=0.5, s=10, c='steelblue')
        max_val = max(result.actuals.max(), median_preds.max())
        ax1.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        ax1.set_xlabel('Actual Values', fontsize=12)
        ax1.set_ylabel('Predicted Values', fontsize=12)
        ax1.set_title('Actual vs Predicted', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Residuals histogram
        ax2 = axes[1]
        residuals = result.actuals.flatten() - median_preds.flatten()
        ax2.hist(residuals, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Residual (Actual - Predicted)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Residual Distribution', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. Error by horizon
        ax3 = axes[2]
        horizon_mae = np.mean(np.abs(result.actuals - median_preds), axis=0)
        ax3.bar(range(1, len(horizon_mae) + 1), horizon_mae, color='steelblue', alpha=0.7)
        ax3.set_xlabel('Forecast Horizon (Steps Ahead)', fontsize=12)
        ax3.set_ylabel('Mean Absolute Error', fontsize=12)
        ax3.set_title('Error by Forecast Horizon', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Figure saved to {save_path}")
        
        return fig
    
    def save_model(self, path: str, include_config: bool = True) -> None:
        """
        Save the trained model and configuration.
        
        Args:
            path: Path to save the model checkpoint
            include_config: Whether to save configuration alongside
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model checkpoint
        self.trainer.save_checkpoint(path)
        logger.info(f"Model saved to {path}")
        
        # Save configuration
        if include_config:
            config_path = path.with_suffix('.json')
            config_dict = self.config.to_dict()
            config_dict['_min_date'] = str(self._min_date) if self._min_date else None
            with open(config_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
            logger.info(f"Configuration saved to {config_path}")
    
    def load_model(self, path: str, load_config: bool = True) -> None:
        """
        Load a trained model from checkpoint.
        
        Args:
            path: Path to the model checkpoint
            load_config: Whether to load configuration from JSON file
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        # Load configuration if available
        if load_config:
            config_path = path.with_suffix('.json')
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config_dict = json.load(f)
                    min_date_str = config_dict.pop('_min_date', None)
                    self.config = ForecastConfig.from_dict(config_dict)
                    if min_date_str:
                        self._min_date = pd.Timestamp(min_date_str)
                logger.info(f"Configuration loaded from {config_path}")
        
        # Load model
        self.model = TemporalFusionTransformer.load_from_checkpoint(
            path,
            weights_only=False
        )
        logger.info(f"Model loaded from {path}")
    
    def tune_hyperparameters(self,
                            train_dataloader,
                            val_dataloader,
                            n_trials: int = 20,
                            max_epochs: int = 10,
                            model_path: str = "optuna_tuning") -> Dict:
        """
        Perform hyperparameter tuning using Optuna.
        
        Args:
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
            n_trials: Number of Optuna trials
            max_epochs: Max epochs per trial
            model_path: Path to save trial models
            
        Returns:
            Dictionary with best hyperparameters
        """
        logger.info(f"Starting hyperparameter tuning with {n_trials} trials...")
        
        study = optimize_hyperparameters(
            train_dataloader,
            val_dataloader,
            model_path=model_path,
            n_trials=n_trials,
            max_epochs=max_epochs,
            gradient_clip_val_range=(0.01, 1.0),
            hidden_size_range=(16, 256),  # Increased max complexity
            hidden_continuous_size_range=(8, 128),
            attention_head_size_range=(1, 8),  # Allow up to 8 heads
            learning_rate_range=(0.001, 0.1),
            dropout_range=(0.1, 0.3),
            trainer_kwargs=dict(
                limit_train_batches=50,
                accelerator=self._get_accelerator()
            ),
            reduce_on_plateau_patience=4,
            use_learning_rate_finder=False,
        )
        
        best_params = study.best_trial.params
        logger.info(f"Best hyperparameters found: {best_params}")
        
        return best_params
