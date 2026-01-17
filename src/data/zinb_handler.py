"""
Zero-Inflated Negative Binomial (ZINB) Module for Missing Data Handling.

Implements contextual classification of zeros and hierarchical imputation.

Reference: Lambert (1992), Zeileis et al. (2008)

Zeros in Aadhaar data have two distinct sources:
1. Structural zeros: Center was closed (Sunday, holiday, disaster)
2. Sampling zeros: Center was open but had no customers

Standard imputation treats all zeros equally, corrupting data.
This module correctly identifies and handles each type.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum
from scipy import stats
from scipy.optimize import minimize
import warnings


class ZeroType(Enum):
    """Classification of zero values."""
    STRUCTURAL_ZERO = "structural"  # Center closed
    WEEKLY_CLOSURE = "weekly_closure"  # Recurring closure (e.g., Sunday)
    SYSTEM_FAILURE = "system_failure"  # Extended gap, needs imputation
    SAMPLING_ZERO = "sampling"  # True zero, keep as-is
    HOLIDAY = "holiday"  # National/regional holiday
    UNKNOWN = "unknown"


@dataclass
class ZeroClassification:
    """Result of zero classification."""
    pincode: str
    date: pd.Timestamp
    zero_type: ZeroType
    confidence: float
    should_impute: bool
    imputed_value: Optional[float] = None


class ZINBModel:
    """
    Zero-Inflated Negative Binomial Model.
    
    Models the probability of structural zeros separately from
    sampling zeros using a mixture model.
    
    P(Y = 0) = π + (1-π) * NB(0; μ, r)    [structural + sampling zeros]
    P(Y = k) = (1-π) * NB(k; μ, r)         [positive counts]
    
    Where:
    - π = probability of structural zero
    - μ = mean of NB component
    - r = dispersion parameter of NB
    """
    
    def __init__(self):
        self.pi = 0.0  # Structural zero probability
        self.mu = 1.0  # NB mean
        self.r = 1.0   # NB dispersion
        self.fitted = False
        
    def _nb_pmf(self, k: np.ndarray, mu: float, r: float) -> np.ndarray:
        """
        Negative Binomial probability mass function.
        
        Uses scipy's nbinom with our parameterization.
        """
        # Convert to scipy's parameterization
        # scipy uses (n, p) where n = r, p = r/(r+mu)
        if r <= 0 or mu <= 0:
            return np.zeros_like(k, dtype=float)
        
        p = r / (r + mu)
        return stats.nbinom.pmf(k, r, p)
    
    def _zinb_pmf(self, k: np.ndarray, pi: float, mu: float, r: float) -> np.ndarray:
        """ZINB probability mass function."""
        k = np.asarray(k)
        nb_prob = self._nb_pmf(k, mu, r)
        
        # P(Y=0) = π + (1-π)*NB(0)
        # P(Y=k) = (1-π)*NB(k) for k > 0
        result = np.where(
            k == 0,
            pi + (1 - pi) * nb_prob,
            (1 - pi) * nb_prob
        )
        return result
    
    def _neg_log_likelihood(self, params: np.ndarray, data: np.ndarray) -> float:
        """Negative log-likelihood for optimization."""
        pi, mu, r = params
        
        # Bounds checking
        if pi < 0 or pi > 1 or mu <= 0 or r <= 0:
            return 1e10
        
        probs = self._zinb_pmf(data, pi, mu, r)
        probs = np.maximum(probs, 1e-10)  # Avoid log(0)
        
        return -np.sum(np.log(probs))
    
    def fit(self, data: np.ndarray) -> 'ZINBModel':
        """
        Fit ZINB model to count data.
        
        Args:
            data: Array of count data
            
        Returns:
            self
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]
        data = data.astype(int)
        
        if len(data) < 10:
            warnings.warn("Insufficient data for ZINB fitting")
            return self
        
        # Initial estimates
        zero_prop = np.mean(data == 0)
        nonzero_mean = np.mean(data[data > 0]) if np.any(data > 0) else 1
        
        # Method of moments for NB
        var = np.var(data)
        mean = np.mean(data)
        if var > mean and mean > 0:
            r_init = mean ** 2 / (var - mean)
        else:
            r_init = 10.0
        
        # Initial parameters
        pi_init = min(max(zero_prop - 0.1, 0.01), 0.9)
        mu_init = max(nonzero_mean, 0.1)
        r_init = max(r_init, 0.1)
        
        try:
            result = minimize(
                self._neg_log_likelihood,
                x0=[pi_init, mu_init, r_init],
                args=(data,),
                method='L-BFGS-B',
                bounds=[(0.001, 0.999), (0.01, 1000), (0.01, 1000)]
            )
            
            if result.success:
                self.pi, self.mu, self.r = result.x
        except Exception as e:
            warnings.warn(f"ZINB fitting failed: {e}, using MoM estimates")
            self.pi = pi_init
            self.mu = mu_init
            self.r = r_init
        
        self.fitted = True
        return self
    
    def probability_structural_zero(self, observed_zero: bool = True) -> float:
        """
        Given an observed zero, what's the probability it's structural?
        
        Uses Bayes' theorem:
        P(structural | Y=0) = P(Y=0 | structural) * P(structural) / P(Y=0)
        """
        if not observed_zero:
            return 0.0
        
        # P(Y=0 | structural) = 1
        # P(structural) = π
        # P(Y=0) = π + (1-π)*NB(0)
        
        nb_zero = self._nb_pmf(np.array([0]), self.mu, self.r)[0]
        p_zero = self.pi + (1 - self.pi) * nb_zero
        
        if p_zero == 0:
            return 0.0
        
        return self.pi / p_zero


class ZeroClassifier:
    """
    Contextual classifier for zero values.
    
    Uses temporal, spatial, and calendar features to classify
    the type of zero observed.
    """
    
    def __init__(self, 
                 holidays: Optional[List[pd.Timestamp]] = None,
                 weekly_closure_days: Optional[List[int]] = None):
        """
        Initialize classifier.
        
        Args:
            holidays: List of holiday dates
            weekly_closure_days: Days of week that are typically closed (0=Monday, 6=Sunday)
        """
        self.holidays = holidays or []
        self.weekly_closure_days = weekly_closure_days or [6]  # Sunday default
        self.zinb_models: Dict[str, ZINBModel] = {}
        
    def _check_neighbors_zero(self, 
                               df: pd.DataFrame,
                               pincode: str,
                               date: pd.Timestamp,
                               district_col: str = 'district',
                               pincode_col: str = 'pincode',
                               value_col: str = 'value') -> bool:
        """Check if all neighboring pincodes (same district) have zero on this date."""
        # Get district for this pincode
        pincode_data = df[df[pincode_col] == pincode]
        if len(pincode_data) == 0:
            return False
        
        district = pincode_data[district_col].iloc[0]
        
        # Get all pincodes in same district on same date
        same_district = df[(df[district_col] == district) & (df['date'] == date)]
        
        if len(same_district) <= 1:
            return False
        
        # Check if all are zero
        return (same_district[value_col] == 0).all()
    
    def _check_day_of_week_pattern(self,
                                    df: pd.DataFrame,
                                    pincode: str,
                                    date: pd.Timestamp,
                                    pincode_col: str = 'pincode',
                                    value_col: str = 'value',
                                    min_occurrences: int = 3) -> bool:
        """Check if this day of week is consistently zero for this pincode."""
        day_of_week = date.dayofweek
        
        pincode_data = df[df[pincode_col] == pincode].copy()
        if len(pincode_data) < min_occurrences * 7:
            return False
        
        pincode_data['dow'] = pd.to_datetime(pincode_data['date']).dt.dayofweek
        same_dow = pincode_data[pincode_data['dow'] == day_of_week]
        
        if len(same_dow) < min_occurrences:
            return False
        
        zero_rate = (same_dow[value_col] == 0).mean()
        return zero_rate > 0.8  # 80% zeros on this day
    
    def _check_extended_gap(self,
                            df: pd.DataFrame,
                            pincode: str,
                            date: pd.Timestamp,
                            pincode_col: str = 'pincode',
                            value_col: str = 'value',
                            gap_threshold: int = 14) -> bool:
        """Check if this is part of an extended zero sequence."""
        pincode_data = df[df[pincode_col] == pincode].sort_values('date')
        
        if len(pincode_data) < gap_threshold:
            return False
        
        # Find position of this date
        dates = pd.to_datetime(pincode_data['date'])
        values = pincode_data[value_col].values
        
        try:
            idx = dates.tolist().index(date)
        except ValueError:
            return False
        
        # Count consecutive zeros around this date
        consecutive = 1
        
        # Look backward
        for i in range(idx - 1, -1, -1):
            if values[i] == 0:
                consecutive += 1
            else:
                break
        
        # Look forward
        for i in range(idx + 1, len(values)):
            if values[i] == 0:
                consecutive += 1
            else:
                break
        
        return consecutive >= gap_threshold
    
    def classify_zero(self,
                      df: pd.DataFrame,
                      pincode: str,
                      date: pd.Timestamp,
                      pincode_col: str = 'pincode',
                      district_col: str = 'district',
                      value_col: str = 'value') -> ZeroClassification:
        """
        Classify a zero value into its type.
        
        Priority order:
        1. Holiday (known dates)
        2. Weekly closure (recurring pattern)
        3. Structural zero (all neighbors zero)
        4. System failure (extended gap)
        5. Sampling zero (true zero)
        
        Args:
            df: Full DataFrame for context
            pincode: Pincode with zero
            date: Date of zero
            
        Returns:
            ZeroClassification result
        """
        # Check holiday
        if date in self.holidays:
            return ZeroClassification(
                pincode=pincode, date=date,
                zero_type=ZeroType.HOLIDAY,
                confidence=0.95,
                should_impute=False
            )
        
        # Check weekly closure day
        if date.dayofweek in self.weekly_closure_days:
            if self._check_day_of_week_pattern(df, pincode, date, pincode_col, value_col):
                return ZeroClassification(
                    pincode=pincode, date=date,
                    zero_type=ZeroType.WEEKLY_CLOSURE,
                    confidence=0.9,
                    should_impute=False
                )
        
        # Check if all neighbors are zero (regional event)
        if self._check_neighbors_zero(df, pincode, date, district_col, pincode_col, value_col):
            return ZeroClassification(
                pincode=pincode, date=date,
                zero_type=ZeroType.STRUCTURAL_ZERO,
                confidence=0.85,
                should_impute=False
            )
        
        # Check for extended gap (system failure)
        if self._check_extended_gap(df, pincode, date, pincode_col, value_col):
            return ZeroClassification(
                pincode=pincode, date=date,
                zero_type=ZeroType.SYSTEM_FAILURE,
                confidence=0.8,
                should_impute=True
            )
        
        # Default: true sampling zero
        return ZeroClassification(
            pincode=pincode, date=date,
            zero_type=ZeroType.SAMPLING_ZERO,
            confidence=0.7,
            should_impute=False
        )
    
    def classify_all_zeros(self,
                           df: pd.DataFrame,
                           pincode_col: str = 'pincode',
                           district_col: str = 'district',
                           date_col: str = 'date',
                           value_col: str = 'value') -> pd.DataFrame:
        """
        Classify all zeros in the DataFrame.
        
        Returns:
            DataFrame with zero classifications
        """
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        zeros = df[df[value_col] == 0]
        
        classifications = []
        for _, row in zeros.iterrows():
            result = self.classify_zero(
                df, row[pincode_col], row[date_col],
                pincode_col, district_col, value_col
            )
            classifications.append({
                'pincode': result.pincode,
                'date': result.date,
                'zero_type': result.zero_type.value,
                'confidence': result.confidence,
                'should_impute': result.should_impute
            })
        
        return pd.DataFrame(classifications)


class HierarchicalImputer:
    """
    Hierarchical imputation for zeros classified as needing imputation.
    
    Priority order:
    1. Same day-of-week median from same pincode
    2. Same day-of-week median from same district
    3. Overall district median
    4. State median (last resort)
    """
    
    def __init__(self):
        self.medians_cache: Dict = {}
        
    def _get_dow_median(self,
                        df: pd.DataFrame,
                        pincode: str,
                        day_of_week: int,
                        pincode_col: str,
                        value_col: str) -> Optional[float]:
        """Get median for same day of week in same pincode."""
        cache_key = f"dow_{pincode}_{day_of_week}"
        if cache_key in self.medians_cache:
            return self.medians_cache[cache_key]
        
        pincode_data = df[df[pincode_col] == pincode].copy()
        pincode_data['dow'] = pd.to_datetime(pincode_data['date']).dt.dayofweek
        same_dow = pincode_data[(pincode_data['dow'] == day_of_week) & (pincode_data[value_col] > 0)]
        
        if len(same_dow) >= 3:
            median = same_dow[value_col].median()
            self.medians_cache[cache_key] = median
            return median
        
        return None
    
    def _get_district_dow_median(self,
                                  df: pd.DataFrame,
                                  district: str,
                                  day_of_week: int,
                                  district_col: str,
                                  value_col: str) -> Optional[float]:
        """Get median for same day of week in same district."""
        cache_key = f"dist_dow_{district}_{day_of_week}"
        if cache_key in self.medians_cache:
            return self.medians_cache[cache_key]
        
        district_data = df[df[district_col] == district].copy()
        district_data['dow'] = pd.to_datetime(district_data['date']).dt.dayofweek
        same_dow = district_data[(district_data['dow'] == day_of_week) & (district_data[value_col] > 0)]
        
        if len(same_dow) >= 5:
            median = same_dow[value_col].median()
            self.medians_cache[cache_key] = median
            return median
        
        return None
    
    def _get_district_median(self,
                              df: pd.DataFrame,
                              district: str,
                              district_col: str,
                              value_col: str) -> float:
        """Get overall district median."""
        cache_key = f"dist_{district}"
        if cache_key in self.medians_cache:
            return self.medians_cache[cache_key]
        
        district_data = df[(df[district_col] == district) & (df[value_col] > 0)]
        median = district_data[value_col].median() if len(district_data) > 0 else 0
        self.medians_cache[cache_key] = median
        return median
    
    def _get_state_median(self,
                           df: pd.DataFrame,
                           state: str,
                           state_col: str,
                           value_col: str) -> float:
        """Get state median (last resort)."""
        cache_key = f"state_{state}"
        if cache_key in self.medians_cache:
            return self.medians_cache[cache_key]
        
        state_data = df[(df[state_col] == state) & (df[value_col] > 0)]
        median = state_data[value_col].median() if len(state_data) > 0 else 0
        self.medians_cache[cache_key] = median
        return median
    
    def impute(self,
               df: pd.DataFrame,
               classifications: pd.DataFrame,
               pincode_col: str = 'pincode',
               district_col: str = 'district',
               state_col: str = 'state',
               date_col: str = 'date',
               value_col: str = 'value') -> pd.DataFrame:
        """
        Impute zeros that need imputation based on classifications.
        
        Args:
            df: Original DataFrame
            classifications: Output from ZeroClassifier.classify_all_zeros()
            
        Returns:
            DataFrame with imputed values
        """
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Clear cache
        self.medians_cache = {}
        
        # Get zeros that need imputation
        to_impute = classifications[classifications['should_impute']]
        
        imputed_count = 0
        
        for _, row in to_impute.iterrows():
            pincode = row['pincode']
            date = pd.to_datetime(row['date'])
            day_of_week = date.dayofweek
            
            # Find the row in df
            mask = (df[pincode_col] == pincode) & (df[date_col] == date)
            
            if not mask.any():
                continue
            
            # Get district and state
            idx = df[mask].index[0]
            district = df.loc[idx, district_col]
            state = df.loc[idx, state_col] if state_col in df.columns else None
            
            # Try hierarchical imputation
            imputed_value = None
            
            # Priority 1: Same DOW median from same pincode
            imputed_value = self._get_dow_median(df, pincode, day_of_week, pincode_col, value_col)
            
            # Priority 2: Same DOW median from district
            if imputed_value is None:
                imputed_value = self._get_district_dow_median(df, district, day_of_week, district_col, value_col)
            
            # Priority 3: District median
            if imputed_value is None:
                imputed_value = self._get_district_median(df, district, district_col, value_col)
            
            # Priority 4: State median
            if imputed_value is None and state:
                imputed_value = self._get_state_median(df, state, state_col, value_col)
            
            # Apply imputation
            if imputed_value is not None and imputed_value > 0:
                df.loc[idx, value_col] = imputed_value
                imputed_count += 1
        
        print(f"Imputed {imputed_count} values using hierarchical strategy")
        return df


# Main entry point function

def handle_missing_data(df: pd.DataFrame,
                        value_col: str = 'value',
                        pincode_col: str = 'pincode',
                        district_col: str = 'district',
                        state_col: str = 'state',
                        date_col: str = 'date',
                        holidays: Optional[List[pd.Timestamp]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete missing data handling pipeline using ZINB and contextual classification.
    
    This is the main entry point for missing data handling.
    
    Args:
        df: Input DataFrame
        value_col: Column with count values
        pincode_col, district_col, state_col, date_col: Column names
        holidays: Optional list of holiday dates
        
    Returns:
        Tuple of (processed_df, classification_report)
    """
    # Step 1: Classify zeros
    classifier = ZeroClassifier(holidays=holidays)
    classifications = classifier.classify_all_zeros(
        df, pincode_col, district_col, date_col, value_col
    )
    
    # Step 2: Impute where needed
    imputer = HierarchicalImputer()
    processed_df = imputer.impute(
        df, classifications,
        pincode_col, district_col, state_col, date_col, value_col
    )
    
    # Generate summary
    if len(classifications) > 0:
        summary = classifications.groupby('zero_type').agg({
            'pincode': 'count',
            'should_impute': 'sum'
        }).rename(columns={'pincode': 'count', 'should_impute': 'imputed_count'})
        print("\nZero Classification Summary:")
        print(summary)
    
    return processed_df, classifications
