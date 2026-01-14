"""
Negative Binomial CUSUM Implementation for Aadhaar Pulse Analytics

Implements: NB-CUSUM with Bayesian hierarchical smoothing for fraud detection
Reference: Page (1954), Lucas (1985), Gelman et al. (2013)

This module provides statistical process control methods optimized for
over-dispersed count data typical in Aadhaar enrolment patterns.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from typing import Tuple, List, Dict, Optional, Union
import warnings


class NegativeBinomialCUSUM:
    """
    CUSUM (Cumulative Sum) control chart for Negative Binomial distributed data.
    
    The Negative Binomial distribution is appropriate for over-dispersed count data,
    which is common in Aadhaar enrolment patterns where variance > mean due to
    clustering effects and regional variations.
    
    Key Parameters:
        r: Dispersion parameter (NB shape). Lower r = more overdispersion
        h: Decision threshold for declaring an alarm
        k: Allowance parameter (slack for normal variation)
    """
    
    def __init__(self, 
                 r: float = None,  # NB dispersion parameter
                 h: float = 5.0,   # Decision threshold
                 k: float = 0.5,   # Allowance parameter
                 delta: float = 1.5):  # Mean shift to detect (in SD units)
        """
        Initialize NB-CUSUM detector.
        
        Args:
            r: Dispersion parameter (estimated from data if None)
            h: Decision threshold - higher = fewer false alarms
            k: Allowance parameter - accounts for natural variation
            delta: Expected shift size to detect (standardized)
        """
        self.r = r
        self.h = h
        self.k = k
        self.delta = delta
        self.mu0 = None  # In-control mean
        self.fitted = False
        
        # Store CUSUM statistics
        self.cusum_pos = np.array([])
        self.cusum_neg = np.array([])
        
    def fit(self, y: np.ndarray) -> 'NegativeBinomialCUSUM':
        """
        Estimate NB parameters from training (in-control) data.
        
        Uses method of moments estimation:
        - mean = μ
        - variance = μ + μ²/r
        Therefore: r = μ² / (var - μ)
        
        Args:
            y: Training data representing normal/in-control behavior
            
        Returns:
            Self for method chaining
        """
        y = np.asarray(y).flatten()
        y = y[~np.isnan(y)]
        
        if len(y) < 10:
            warnings.warn("Training data too small, using default parameters")
            self.mu0 = 10.0
            self.r = 5.0
            self.fitted = True
            return self
        
        # Estimate mean and variance
        self.mu0 = np.mean(y)
        var = np.var(y, ddof=1)
        
        # NB parameterization: var = mu + mu^2/r
        # Solve for r: r = mu^2 / (var - mu)
        if var > self.mu0 and self.mu0 > 0:
            self.r = self.mu0 ** 2 / (var - self.mu0)
            # Clip r to reasonable range
            self.r = np.clip(self.r, 0.1, 1000)
        else:
            # If variance <= mean, data is underdispersed or Poisson-like
            self.r = 1e6  # Approximate Poisson
            
        self.fitted = True
        return self
    
    def _compute_standardized_residual(self, y_val: float) -> float:
        """Compute standardized residual for a single observation."""
        if self.mu0 is None or self.mu0 <= 0:
            return 0
        std_dev = np.sqrt(self.mu0 + self.mu0**2 / self.r)
        return (y_val - self.mu0) / std_dev
    
    def detect(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run CUSUM detection on new data.
        
        Uses standardized residuals approach:
        z_t = (y_t - μ₀) / σ
        where σ = √(μ + μ²/r) for NB
        
        CUSUM+: S⁺_t = max(0, S⁺_{t-1} + z_t - k)
        CUSUM-: S⁻_t = max(0, S⁻_{t-1} - z_t - k)
        
        Args:
            y: Time series to monitor
            
        Returns:
            Tuple of (positive_alarms, negative_alarms) boolean arrays
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before detection. Call fit() first.")
            
        y = np.asarray(y).flatten()
        n = len(y)
        
        S_pos = np.zeros(n)
        S_neg = np.zeros(n)
        
        for t in range(n):
            # Compute standardized residual
            z_t = self._compute_standardized_residual(y[t])
            
            # Update CUSUM statistics
            if t > 0:
                S_pos[t] = max(0, S_pos[t-1] + z_t - self.k)
                S_neg[t] = max(0, S_neg[t-1] - z_t - self.k)
            else:
                S_pos[t] = max(0, z_t - self.k)
                S_neg[t] = max(0, -z_t - self.k)
        
        self.cusum_pos = S_pos
        self.cusum_neg = S_neg
        
        # Detect alarms
        alarms_pos = S_pos > self.h  # Upward shift (suspicious increase)
        alarms_neg = S_neg > self.h  # Downward shift (suspicious decrease)
        
        return alarms_pos, alarms_neg
    
    def get_changepoint(self, direction: str = 'positive') -> int:
        """
        Return estimated changepoint location.
        
        Args:
            direction: 'positive' for upward shifts, 'negative' for downward
            
        Returns:
            Index of first alarm, or -1 if no alarm detected
        """
        cusum = self.cusum_pos if direction == 'positive' else self.cusum_neg
        
        if len(cusum) == 0:
            return -1
        
        # Find when CUSUM first exceeded threshold
        exceeds = np.where(cusum > self.h)[0]
        if len(exceeds) > 0:
            return int(exceeds[0])
        return -1
    
    def get_anomaly_score(self) -> np.ndarray:
        """
        Get anomaly scores combining both CUSUM directions.
        Higher scores indicate more anomalous behavior.
        """
        if len(self.cusum_pos) == 0:
            return np.array([])
        return np.maximum(self.cusum_pos, self.cusum_neg) / self.h
    
    def plot_control_chart(self, y: np.ndarray = None, 
                           dates: np.ndarray = None,
                           title: str = "NB-CUSUM Control Chart"):
        """
        Create visualization of CUSUM control chart.
        
        Returns matplotlib figure for further customization.
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        
        x = dates if dates is not None else np.arange(len(self.cusum_pos))
        
        # Top: Data with reference line
        if y is not None:
            axes[0].plot(x, y, 'b-', alpha=0.7, label='Observed')
            axes[0].axhline(self.mu0, color='g', linestyle='--', 
                           label=f'In-control mean (μ={self.mu0:.1f})')
            axes[0].fill_between(x, 
                                self.mu0 - 2*np.sqrt(self.mu0 + self.mu0**2/self.r),
                                self.mu0 + 2*np.sqrt(self.mu0 + self.mu0**2/self.r),
                                alpha=0.2, color='green', label='±2σ band')
        axes[0].set_ylabel('Count')
        axes[0].legend(loc='upper left')
        axes[0].set_title(title)
        
        # Bottom: CUSUM statistics
        axes[1].plot(x, self.cusum_pos, 'r-', label='CUSUM+ (upward shifts)')
        axes[1].plot(x, self.cusum_neg, 'b-', label='CUSUM- (downward shifts)')
        axes[1].axhline(self.h, color='k', linestyle='--', 
                       label=f'Threshold (h={self.h})')
        
        # Mark alarms
        alarm_pos = self.cusum_pos > self.h
        alarm_neg = self.cusum_neg > self.h
        if np.any(alarm_pos):
            axes[1].scatter(x[alarm_pos], self.cusum_pos[alarm_pos], 
                           c='red', marker='o', s=50, zorder=5, label='Increase alarm')
        if np.any(alarm_neg):
            axes[1].scatter(x[alarm_neg], self.cusum_neg[alarm_neg], 
                           c='blue', marker='o', s=50, zorder=5, label='Decrease alarm')
        
        axes[1].set_ylabel('CUSUM Statistic')
        axes[1].set_xlabel('Time')
        axes[1].legend(loc='upper left')
        
        plt.tight_layout()
        return fig


class BayesianHierarchicalSmoothing:
    """
    Bayesian hierarchical model for stable rate estimation.
    
    Pincode estimates borrow strength from district/state to handle
    high variance in low-volume pincodes. Uses empirical Bayes approach
    for computational efficiency.
    
    Model:
        θ_state ~ Normal(μ_national, σ_state)
        θ_district | θ_state ~ Normal(θ_state, σ_district)
        θ_pincode | θ_district ~ Normal(θ_district, σ_pincode)
        y_pincode ~ NegBinom(θ_pincode, r)
    """
    
    def __init__(self, shrinkage_strength: float = 0.5):
        """
        Initialize Bayesian smoother.
        
        Args:
            shrinkage_strength: How much to shrink towards group mean (0-1)
                              Higher = more shrinkage towards hierarchy
        """
        self.shrinkage_strength = shrinkage_strength
        self.pincode_rates = {}
        self.district_rates = {}
        self.state_rates = {}
        self.national_rate = None
        self.fitted = False
        
    def fit(self, df: pd.DataFrame, 
            value_col: str,
            pincode_col: str = 'pincode',
            district_col: str = 'district',
            state_col: str = 'state') -> 'BayesianHierarchicalSmoothing':
        """
        Fit hierarchical model using Empirical Bayes.
        
        This provides computationally efficient shrinkage estimation.
        Pincodes with few observations will shrink towards their district mean.
        
        Args:
            df: DataFrame with hierarchical structure
            value_col: Column containing counts/rates to smooth
            pincode_col: Column for pincode identifier
            district_col: Column for district identifier
            state_col: Column for state identifier
            
        Returns:
            Self for method chaining
        """
        # National level
        self.national_rate = df[value_col].mean()
        
        # State level
        state_stats = df.groupby(state_col)[value_col].agg(['mean', 'std', 'count'])
        for state, row in state_stats.iterrows():
            # Shrinkage towards national mean
            n = row['count']
            shrinkage = self.shrinkage_strength / (1 + n/100)
            smoothed = (1 - shrinkage) * row['mean'] + shrinkage * self.national_rate
            self.state_rates[state] = {
                'raw_mean': row['mean'],
                'smoothed_mean': smoothed,
                'std': row['std'] if not np.isnan(row['std']) else 0,
                'count': n
            }
        
        # District level
        district_stats = df.groupby([state_col, district_col])[value_col].agg(['mean', 'std', 'count'])
        for (state, district), row in district_stats.iterrows():
            n = row['count']
            parent_rate = self.state_rates.get(state, {}).get('smoothed_mean', self.national_rate)
            shrinkage = self.shrinkage_strength / (1 + n/50)
            smoothed = (1 - shrinkage) * row['mean'] + shrinkage * parent_rate
            self.district_rates[(state, district)] = {
                'raw_mean': row['mean'],
                'smoothed_mean': smoothed,
                'std': row['std'] if not np.isnan(row['std']) else 0,
                'count': n
            }
        
        # Pincode level - This is where smoothing matters most
        pincode_stats = df.groupby([state_col, district_col, pincode_col])[value_col].agg(['mean', 'std', 'count'])
        for (state, district, pincode), row in pincode_stats.iterrows():
            n = row['count']
            parent_rate = self.district_rates.get((state, district), {}).get('smoothed_mean', 
                          self.state_rates.get(state, {}).get('smoothed_mean', self.national_rate))
            # More shrinkage for low-volume pincodes
            shrinkage = self.shrinkage_strength / (1 + n/10)
            smoothed = (1 - shrinkage) * row['mean'] + shrinkage * parent_rate
            self.pincode_rates[pincode] = {
                'raw_mean': row['mean'],
                'smoothed_mean': smoothed,
                'std': row['std'] if not np.isnan(row['std']) else 0,
                'count': n,
                'district': district,
                'state': state
            }
        
        self.fitted = True
        return self
    
    def get_smoothed_rate(self, pincode: int) -> float:
        """Get smoothed rate for a pincode."""
        if pincode in self.pincode_rates:
            return self.pincode_rates[pincode]['smoothed_mean']
        return self.national_rate
    
    def get_all_smoothed_rates(self) -> pd.DataFrame:
        """Return all pincode smoothed rates as DataFrame."""
        records = []
        for pincode, info in self.pincode_rates.items():
            records.append({
                'pincode': pincode,
                'raw_mean': info['raw_mean'],
                'smoothed_mean': info['smoothed_mean'],
                'shrinkage_applied': info['raw_mean'] - info['smoothed_mean'],
                'count': info['count'],
                'district': info['district'],
                'state': info['state']
            })
        return pd.DataFrame(records)
    
    def detect_anomalous_pincodes(self, threshold_zscore: float = 3.0) -> pd.DataFrame:
        """
        Identify pincodes with anomalously high/low rates compared to hierarchy.
        
        Uses smoothed estimates to identify outliers that deviate significantly
        from their expected values based on hierarchy.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
            
        anomalies = []
        for pincode, info in self.pincode_rates.items():
            parent_rate = self.district_rates.get(
                (info['state'], info['district']), {}
            ).get('smoothed_mean', self.national_rate)
            
            if info['std'] > 0:
                zscore = (info['raw_mean'] - parent_rate) / info['std']
            else:
                zscore = 0
                
            if abs(zscore) > threshold_zscore:
                anomalies.append({
                    'pincode': pincode,
                    'raw_mean': info['raw_mean'],
                    'expected_mean': parent_rate,
                    'zscore': zscore,
                    'direction': 'high' if zscore > 0 else 'low',
                    'confidence': min(0.99, 1 - 2*(1 - stats.norm.cdf(abs(zscore)))),
                    'district': info['district'],
                    'state': info['state']
                })
        
        return pd.DataFrame(anomalies).sort_values('zscore', ascending=False, key=abs)


def analyze_pincode_anomalies(df: pd.DataFrame,
                               value_col: str,
                               pincode_col: str = 'pincode',
                               date_col: str = 'date',
                               training_ratio: float = 0.7,
                               cusum_threshold: float = 5.0) -> Dict:
    """
    Complete anomaly analysis pipeline for pincode-level data.
    
    This function:
    1. Aggregates data by pincode and date
    2. Fits NB-CUSUM on training period
    3. Detects anomalies in test period
    4. Returns comprehensive results
    
    Args:
        df: DataFrame with pincode-level data
        value_col: Column containing counts to analyze
        pincode_col: Pincode identifier column
        date_col: Date column
        training_ratio: Fraction of data for training
        cusum_threshold: CUSUM detection threshold
        
    Returns:
        Dictionary with analysis results
    """
    results = {
        'summary': {},
        'anomalies_by_pincode': {},
        'overall_stats': {}
    }
    
    # Get unique pincodes
    pincodes = df[pincode_col].unique()
    
    all_anomalies = []
    
    for pincode in pincodes:
        pincode_data = df[df[pincode_col] == pincode].sort_values(date_col)
        
        if len(pincode_data) < 20:  # Skip pincodes with insufficient data
            continue
            
        values = pincode_data[value_col].values
        dates = pincode_data[date_col].values
        
        # Split into training and detection periods
        split_idx = int(len(values) * training_ratio)
        train_data = values[:split_idx]
        detect_data = values[split_idx:]
        detect_dates = dates[split_idx:]
        
        # Fit and detect
        detector = NegativeBinomialCUSUM(h=cusum_threshold)
        detector.fit(train_data)
        alarms_pos, alarms_neg = detector.detect(detect_data)
        
        # Record anomalies
        if np.any(alarms_pos) or np.any(alarms_neg):
            anomaly_indices = np.where(alarms_pos | alarms_neg)[0]
            for idx in anomaly_indices:
                all_anomalies.append({
                    'pincode': pincode,
                    'date': detect_dates[idx],
                    'value': detect_data[idx],
                    'expected': detector.mu0,
                    'cusum_pos': detector.cusum_pos[idx],
                    'cusum_neg': detector.cusum_neg[idx],
                    'direction': 'increase' if alarms_pos[idx] else 'decrease',
                    'severity': max(detector.cusum_pos[idx], detector.cusum_neg[idx]) / cusum_threshold
                })
            
            results['anomalies_by_pincode'][pincode] = {
                'n_anomalies': len(anomaly_indices),
                'first_alarm': detect_dates[anomaly_indices[0]] if len(anomaly_indices) > 0 else None,
                'detector': detector
            }
    
    results['summary']['total_pincodes_analyzed'] = len(pincodes)
    results['summary']['pincodes_with_anomalies'] = len(results['anomalies_by_pincode'])
    results['summary']['total_anomaly_points'] = len(all_anomalies)
    
    if all_anomalies:
        results['anomalies_df'] = pd.DataFrame(all_anomalies)
    else:
        results['anomalies_df'] = pd.DataFrame()
    
    return results


class IsolationForestAnomalyDetector:
    """
    Isolation Forest for multivariate anomaly detection.
    
    Useful as a complementary method to CUSUM for detecting
    complex patterns across multiple features simultaneously.
    """
    
    def __init__(self, contamination: float = 0.05, n_estimators: int = 100):
        """
        Initialize Isolation Forest detector.
        
        Args:
            contamination: Expected proportion of anomalies (0-0.5)
            n_estimators: Number of isolation trees
        """
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1
        )
        self.fitted = False
        
    def fit(self, X: np.ndarray) -> 'IsolationForestAnomalyDetector':
        """Fit the isolation forest."""
        self.model.fit(X)
        self.fitted = True
        return self
        
    def detect(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies.
        
        Returns:
            Tuple of (is_anomaly boolean array, anomaly_scores)
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
            
        predictions = self.model.predict(X)
        scores = -self.model.score_samples(X)  # Higher = more anomalous
        
        is_anomaly = predictions == -1
        return is_anomaly, scores
