"""
Migration Detection Module for Aadhaar Pulse Analytics.

Implements: VAR + Granger Causality for migration inference
Reference: Granger (1969), Zipf (1946) for Gravity Model

This module detects internal migration patterns by analyzing:
1. Temporal correlations between district-level demographic updates
2. Granger causality to infer source vs destination
3. Gravity model residuals to identify unexpected migration flows
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings

# Statistical imports
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from scipy import stats
from scipy.optimize import minimize
import itertools


@dataclass
class GrangerResult:
    """Container for Granger causality test results."""
    source: str
    target: str
    optimal_lag: int
    p_value: float
    f_statistic: float
    is_significant: bool
    direction: str  # 'source_to_target', 'target_to_source', 'bidirectional', 'none'


@dataclass
class MigrationCorridor:
    """Detected migration corridor between districts."""
    source_district: str
    target_district: str
    granger_p_value: float
    lag_weeks: int
    flow_intensity: float  # Estimated relative flow
    gravity_residual: float  # Deviation from expected
    confidence: str  # 'high', 'medium', 'low'


class GrangerCausalityAnalyzer:
    """
    Granger Causality analysis for detecting migration patterns.
    
    Tests if lagged values of one time series help predict another,
    which in the context of demographic updates suggests migration flows.
    """
    
    def __init__(self, max_lag: int = 8, significance_level: float = 0.05):
        """
        Initialize Granger Causality Analyzer.
        
        Args:
            max_lag: Maximum lag (in time periods) to test
            significance_level: p-value threshold for significance
        """
        self.max_lag = max_lag
        self.significance_level = significance_level
        self.results: List[GrangerResult] = []
        
    def _check_stationarity(self, series: pd.Series, name: str = "series") -> Tuple[bool, float]:
        """
        Check if series is stationary using Augmented Dickey-Fuller test.
        
        Returns:
            Tuple of (is_stationary, p_value)
        """
        try:
            # Remove NaN values
            clean_series = series.dropna()
            if len(clean_series) < 20:
                return False, 1.0
                
            result = adfuller(clean_series, autolag='AIC')
            p_value = result[1]
            is_stationary = p_value < self.significance_level
            return is_stationary, p_value
        except Exception as e:
            warnings.warn(f"Stationarity test failed for {name}: {e}")
            return False, 1.0
    
    def _make_stationary(self, series: pd.Series) -> pd.Series:
        """Apply first differencing to make series stationary."""
        return series.diff().dropna()
    
    def run_pairwise_test(self, 
                          series_a: pd.Series, 
                          series_b: pd.Series,
                          name_a: str = "A",
                          name_b: str = "B") -> GrangerResult:
        """
        Test if series A Granger-causes series B.
        
        Args:
            series_a: Potential causing series (source)
            series_b: Potential caused series (target)
            name_a: Name of series A
            name_b: Name of series B
            
        Returns:
            GrangerResult with test outcomes
        """
        # Align series and remove NaN
        combined = pd.DataFrame({'a': series_a, 'b': series_b}).dropna()
        
        if len(combined) < self.max_lag + 10:
            return GrangerResult(
                source=name_a, target=name_b,
                optimal_lag=0, p_value=1.0, f_statistic=0.0,
                is_significant=False, direction='insufficient_data'
            )
        
        # Check stationarity
        stat_a, _ = self._check_stationarity(combined['a'], name_a)
        stat_b, _ = self._check_stationarity(combined['b'], name_b)
        
        # Difference if needed
        if not stat_a:
            combined['a'] = self._make_stationary(combined['a'])
        if not stat_b:
            combined['b'] = self._make_stationary(combined['b'])
        
        combined = combined.dropna()
        
        if len(combined) < self.max_lag + 5:
            return GrangerResult(
                source=name_a, target=name_b,
                optimal_lag=0, p_value=1.0, f_statistic=0.0,
                is_significant=False, direction='insufficient_data'
            )
        
        try:
            # Test A -> B (does A Granger-cause B?)
            # Format: [target, source] - we test if source helps predict target
            data_ab = combined[['b', 'a']].values
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results_ab = grangercausalitytests(data_ab, maxlag=self.max_lag, verbose=False)
            
            # Find optimal lag with minimum p-value
            best_lag = 1
            best_p = 1.0
            best_f = 0.0
            
            for lag in range(1, self.max_lag + 1):
                if lag in results_ab:
                    # Use F-test p-value
                    p_val = results_ab[lag][0]['ssr_ftest'][1]
                    f_val = results_ab[lag][0]['ssr_ftest'][0]
                    if p_val < best_p:
                        best_p = p_val
                        best_f = f_val
                        best_lag = lag
            
            is_significant = best_p < self.significance_level
            
            return GrangerResult(
                source=name_a,
                target=name_b,
                optimal_lag=best_lag,
                p_value=best_p,
                f_statistic=best_f,
                is_significant=is_significant,
                direction='source_to_target' if is_significant else 'none'
            )
            
        except Exception as e:
            warnings.warn(f"Granger test failed for {name_a} -> {name_b}: {e}")
            return GrangerResult(
                source=name_a, target=name_b,
                optimal_lag=0, p_value=1.0, f_statistic=0.0,
                is_significant=False, direction='error'
            )
    
    def analyze_district_pairs(self, 
                               district_series: Dict[str, pd.Series],
                               top_n: int = 20) -> pd.DataFrame:
        """
        Run pairwise Granger causality tests for all district pairs.
        
        Args:
            district_series: Dictionary mapping district names to time series
            top_n: Return top N significant corridors
            
        Returns:
            DataFrame with Granger test results
        """
        districts = list(district_series.keys())
        results = []
        
        # Test all pairs
        for source, target in itertools.permutations(districts, 2):
            result = self.run_pairwise_test(
                district_series[source],
                district_series[target],
                source, target
            )
            self.results.append(result)
            results.append({
                'source': result.source,
                'target': result.target,
                'lag': result.optimal_lag,
                'p_value': result.p_value,
                'f_statistic': result.f_statistic,
                'is_significant': result.is_significant,
                'direction': result.direction
            })
        
        df = pd.DataFrame(results)
        
        # Sort by significance and return top N
        df = df.sort_values('p_value')
        significant = df[df['is_significant']]
        
        return significant.head(top_n) if len(significant) > 0 else df.head(top_n)


class GravityModel:
    """
    Gravity Model for migration flow estimation.
    
    Based on Zipf (1946): Flow(i,j) ∝ (Pop_i * Pop_j) / Distance(i,j)^β
    
    Used to compute expected vs actual flows, where residuals
    indicate socio-economic factors beyond population and distance.
    """
    
    def __init__(self):
        self.alpha = 1.0  # Population exponent
        self.beta = 2.0   # Distance decay exponent
        self.fitted = False
        
    def fit(self, 
            observed_flows: pd.DataFrame,
            populations: Dict[str, float],
            distances: pd.DataFrame) -> 'GravityModel':
        """
        Fit gravity model parameters from observed flows.
        
        Args:
            observed_flows: DataFrame with columns [origin, destination, flow]
            populations: Dictionary mapping location to population
            distances: Distance matrix as DataFrame (origin x destination)
            
        Returns:
            self
        """
        def objective(params):
            alpha, beta = params
            total_error = 0
            
            for _, row in observed_flows.iterrows():
                orig = row['origin']
                dest = row['destination']
                actual = row['flow']
                
                if orig in populations and dest in populations:
                    pop_i = populations[orig]
                    pop_j = populations[dest]
                    dist = distances.loc[orig, dest] if orig in distances.index else 100
                    
                    # Avoid division by zero
                    dist = max(dist, 1)
                    
                    expected = (pop_i ** alpha * pop_j ** alpha) / (dist ** beta)
                    total_error += (np.log(actual + 1) - np.log(expected + 1)) ** 2
                    
            return total_error
        
        # Optimize parameters
        try:
            result = minimize(objective, [1.0, 2.0], method='Nelder-Mead',
                            options={'maxiter': 1000})
            self.alpha, self.beta = result.x
        except Exception:
            # Use defaults
            pass
            
        self.fitted = True
        return self
    
    def predict(self, 
                origin: str, 
                destination: str,
                populations: Dict[str, float],
                distance: float) -> float:
        """
        Predict expected flow between origin and destination.
        
        Returns:
            Expected flow value
        """
        pop_i = populations.get(origin, 100000)
        pop_j = populations.get(destination, 100000)
        distance = max(distance, 1)
        
        expected = (pop_i ** self.alpha * pop_j ** self.alpha) / (distance ** self.beta)
        return expected
    
    def compute_residuals(self,
                          observed_flows: pd.DataFrame,
                          populations: Dict[str, float],
                          distances: pd.DataFrame) -> pd.DataFrame:
        """
        Compute residuals (actual - expected) for all flows.
        
        Positive residuals indicate higher-than-expected migration,
        suggesting socio-economic attractors.
        
        Returns:
            DataFrame with residual analysis
        """
        results = []
        
        for _, row in observed_flows.iterrows():
            orig = row['origin']
            dest = row['destination']
            actual = row['flow']
            
            dist = 100  # Default
            if orig in distances.index and dest in distances.columns:
                dist = distances.loc[orig, dest]
            
            expected = self.predict(orig, dest, populations, dist)
            residual = actual - expected
            relative_residual = residual / (expected + 1)  # Normalized
            
            results.append({
                'origin': orig,
                'destination': dest,
                'actual_flow': actual,
                'expected_flow': expected,
                'residual': residual,
                'relative_residual': relative_residual,
                'is_anomalous': abs(relative_residual) > 0.5
            })
        
        return pd.DataFrame(results)


class MigrationDetector:
    """
    Combined migration detection using VAR, Granger, and Gravity models.
    
    Integrates statistical causality with spatial economic models
    to identify migration corridors.
    """
    
    def __init__(self, 
                 max_lag: int = 8,
                 significance_level: float = 0.05):
        """
        Initialize Migration Detector.
        
        Args:
            max_lag: Maximum lag for VAR/Granger tests (in weeks)
            significance_level: p-value threshold
        """
        self.granger = GrangerCausalityAnalyzer(max_lag, significance_level)
        self.gravity = GravityModel()
        self.var_model = None
        self.corridors: List[MigrationCorridor] = []
        
    def fit_var(self, 
                district_series: Dict[str, pd.Series],
                max_districts: int = 10) -> Optional[VAR]:
        """
        Fit Vector Autoregression model on district time series.
        
        Args:
            district_series: Dictionary of district -> time series
            max_districts: Maximum districts to include (for computational feasibility)
            
        Returns:
            Fitted VAR model or None
        """
        # Select top districts by activity volume
        volumes = {d: s.sum() for d, s in district_series.items()}
        top_districts = sorted(volumes, key=volumes.get, reverse=True)[:max_districts]
        
        # Create aligned DataFrame
        df = pd.DataFrame({d: district_series[d] for d in top_districts})
        df = df.dropna()
        
        if len(df) < 30:
            warnings.warn("Insufficient data for VAR model")
            return None
        
        try:
            # Fit VAR
            model = VAR(df)
            self.var_model = model.fit(maxlags=self.granger.max_lag, ic='aic')
            return self.var_model
        except Exception as e:
            warnings.warn(f"VAR fitting failed: {e}")
            return None
    
    def detect_corridors(self,
                         district_series: Dict[str, pd.Series],
                         populations: Optional[Dict[str, float]] = None,
                         distances: Optional[pd.DataFrame] = None,
                         top_n: int = 10) -> List[MigrationCorridor]:
        """
        Detect migration corridors using combined analysis.
        
        Args:
            district_series: Dictionary of district -> demographic update time series
            populations: Optional population data
            distances: Optional distance matrix
            top_n: Number of top corridors to return
            
        Returns:
            List of detected migration corridors
        """
        # Step 1: Granger causality analysis
        granger_results = self.granger.analyze_district_pairs(district_series, top_n * 2)
        
        # Step 2: Fit VAR for impulse response analysis
        self.fit_var(district_series)
        
        corridors = []
        
        for _, row in granger_results.iterrows():
            if not row['is_significant']:
                continue
            
            source = row['source']
            target = row['target']
            
            # Estimate flow intensity from time series correlation
            if source in district_series and target in district_series:
                corr = district_series[source].corr(district_series[target])
                flow_intensity = abs(corr) if not np.isnan(corr) else 0
            else:
                flow_intensity = 0
            
            # Gravity residual if data available
            gravity_residual = 0.0
            if populations and distances is not None:
                expected = self.gravity.predict(
                    source, target, populations,
                    distances.loc[source, target] if source in distances.index else 100
                )
                # Use correlation as proxy for actual flow since we have demographic data
                actual_proxy = flow_intensity * 1000
                gravity_residual = (actual_proxy - expected) / (expected + 1)
            
            # Confidence based on p-value
            p = row['p_value']
            if p < 0.01:
                confidence = 'high'
            elif p < 0.05:
                confidence = 'medium'
            else:
                confidence = 'low'
            
            corridor = MigrationCorridor(
                source_district=source,
                target_district=target,
                granger_p_value=row['p_value'],
                lag_weeks=row['lag'],
                flow_intensity=flow_intensity,
                gravity_residual=gravity_residual,
                confidence=confidence
            )
            corridors.append(corridor)
        
        self.corridors = sorted(corridors, key=lambda x: x.granger_p_value)[:top_n]
        return self.corridors
    
    def get_impulse_response(self, 
                             shock_district: str,
                             periods: int = 12) -> Optional[pd.DataFrame]:
        """
        Get impulse response function showing how a shock in one district
        propagates to others over time.
        
        Args:
            shock_district: District experiencing the shock
            periods: Number of periods to forecast
            
        Returns:
            DataFrame with impulse responses or None
        """
        if self.var_model is None:
            return None
        
        try:
            irf = self.var_model.irf(periods)
            # Extract response to shock in specified district
            if shock_district in self.var_model.names:
                idx = self.var_model.names.index(shock_district)
                responses = pd.DataFrame(
                    irf.irfs[:, :, idx],
                    columns=self.var_model.names,
                    index=range(periods + 1)
                )
                return responses
        except Exception as e:
            warnings.warn(f"IRF computation failed: {e}")
        
        return None
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert detected corridors to DataFrame."""
        return pd.DataFrame([
            {
                'source': c.source_district,
                'target': c.target_district,
                'p_value': c.granger_p_value,
                'lag_weeks': c.lag_weeks,
                'flow_intensity': c.flow_intensity,
                'gravity_residual': c.gravity_residual,
                'confidence': c.confidence
            }
            for c in self.corridors
        ])


# Convenience functions for direct use

def run_granger_analysis(district_a_series: pd.Series,
                         district_b_series: pd.Series,
                         max_lag: int = 8,
                         significance_level: float = 0.05) -> Dict:
    """
    Test if District A Granger-causes District B.
    
    This is a convenience function for quick analysis.
    
    Args:
        district_a_series: Time series of demographic updates for District A
        district_b_series: Time series for District B
        max_lag: Maximum lag to test
        significance_level: p-value threshold
        
    Returns:
        Dictionary with test results
    """
    analyzer = GrangerCausalityAnalyzer(max_lag, significance_level)
    result = analyzer.run_pairwise_test(
        district_a_series, district_b_series,
        "District_A", "District_B"
    )
    
    return {
        'source': result.source,
        'target': result.target,
        'optimal_lag': result.optimal_lag,
        'p_value': result.p_value,
        'f_statistic': result.f_statistic,
        'is_significant': result.is_significant,
        'interpretation': (
            f"District A {'does' if result.is_significant else 'does NOT'} "
            f"Granger-cause District B at {significance_level} significance level"
        )
    }


def compute_gravity_residuals(observed_flows: pd.DataFrame,
                               populations: Dict[str, float],
                               distances: pd.DataFrame) -> pd.DataFrame:
    """
    Compute gravity model residuals for observed migration flows.
    
    Positive residuals indicate unexpected high migration (socio-economic attractors).
    Negative residuals indicate lower-than-expected migration.
    
    Args:
        observed_flows: DataFrame with [origin, destination, flow]
        populations: District/city populations
        distances: Distance matrix
        
    Returns:
        DataFrame with residual analysis
    """
    model = GravityModel()
    model.fit(observed_flows, populations, distances)
    return model.compute_residuals(observed_flows, populations, distances)


def detect_migration_corridors(df: pd.DataFrame,
                                value_col: str = 'demographic_updates',
                                district_col: str = 'district',
                                date_col: str = 'date',
                                top_n: int = 10) -> pd.DataFrame:
    """
    Detect migration corridors from demographic update data.
    
    This is the main entry point for migration analysis.
    
    Args:
        df: DataFrame with demographic update data
        value_col: Column containing update counts
        district_col: Column with district names
        date_col: Column with dates
        top_n: Number of top corridors to return
        
    Returns:
        DataFrame with detected migration corridors
    """
    # Aggregate to district-level time series
    district_series = {}
    
    for district in df[district_col].unique():
        mask = df[district_col] == district
        series = df[mask].set_index(date_col)[value_col].sort_index()
        
        # Resample to weekly to reduce noise
        if len(series) > 7:
            series = series.resample('W').sum()
        
        if len(series) >= 20:  # Minimum length requirement
            district_series[district] = series
    
    if len(district_series) < 2:
        return pd.DataFrame(columns=['source', 'target', 'p_value', 'lag_weeks', 
                                     'flow_intensity', 'gravity_residual', 'confidence'])
    
    # Run detection
    detector = MigrationDetector()
    detector.detect_corridors(district_series, top_n=top_n)
    
    return detector.to_dataframe()
