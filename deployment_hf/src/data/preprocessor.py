"""
Preprocessing Pipeline for Aadhaar Pulse Analytics

Task: Clean data, handle missing values, apply normalization, and robustly handle irregularities.
Implements: 3-stage normalization (per-capita -> category -> z-score)
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict

class AadhaarPreprocessor:
    def __init__(self, population_data: Optional[pd.DataFrame] = None):
        """
        Initialize preprocessor.
        
        Args:
            population_data: Optional DataFrame mapping pincodes to population.
                             If None, per-capita normalization will be skipped or approximated.
        """
        self.population_data = population_data
        self.category_stats = {}
        
        # Mapping for normalizing state names (reused from our analysis)
        self.state_mapping = {
            'west bengal': 'West Bengal', 'westbengal': 'West Bengal', 'west  bengal': 'West Bengal',
            'odisha': 'Odisha', 'orissa': 'Odisha',
            'tamil nadu': 'Tamil Nadu', 'tamilnadu': 'Tamil Nadu',
            'chhattisgarh': 'Chhattisgarh', 'chhatisgarh': 'Chhattisgarh',
            'uttarakhand': 'Uttarakhand', 'uttaranchal': 'Uttarakhand',
            'jammu and kashmir': 'Jammu And Kashmir', 'jammu & kashmir': 'Jammu And Kashmir',
            'andaman and nicobar islands': 'Andaman And Nicobar Islands',
            'andaman & nicobar islands': 'Andaman And Nicobar Islands',
            'the dadra and nagar haveli and daman and diu': 'Dadra And Nagar Haveli And Daman And Diu',
            'dadra and nagar haveli': 'Dadra And Nagar Haveli And Daman And Diu',
            'daman and diu': 'Dadra And Nagar Haveli And Daman And Diu',
        }

    def _normalize_state_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Internal method to normalize state names and fix irregularities."""
        if 'state' not in df.columns:
            return df
            
        def clean_state(s):
            if pd.isna(s): return s
            s_lower = str(s).lower().strip()
            if s_lower in self.state_mapping:
                return self.state_mapping[s_lower]
            return str(s).strip().title()
            
        df['state'] = df['state'].apply(clean_state)
        return df

    def _handle_irregular_values(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """
        Handle irregular data types and negative values.
        Ensures count columns are numeric and non-negative.
        """
        for col in columns:
            if col in df.columns:
                # Force numeric, coerce errors to NaN then fill with 0
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                # Clip negative values to 0
                df[col] = df[col].clip(lower=0)
        return df

    def classify_urban_rural(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify pincodes into URBAN/SEMI_URBAN/RURAL.
        
        Strategy:
        1. If population data exists, use density.
        2. Else, use total activity volume as a proxy.
        """
        if 'pincode' not in df.columns:
            return df
            
        # Placeholder logic: High activity volume -> Urban
        # In a real scenario with separate pop data, we'd use that.
        # Here we calculate average daily activity per pincode as a proxy.
        
        activity_cols = [c for c in df.columns if 'age' in c and 'outlier' not in c]
        if not activity_cols:
            df['category'] = 'UNKNOWN'
            return df
            
        # Calculate total historical volume per pincode
        pincode_volume = df.groupby('pincode')[activity_cols].sum().sum(axis=1)
        
        # Quantile-based classification
        low_thresh = pincode_volume.quantile(0.33)
        high_thresh = pincode_volume.quantile(0.66)
        
        def get_category(vol):
            if vol < low_thresh: return 'RURAL'
            if vol < high_thresh: return 'SEMI_URBAN'
            return 'URBAN'
            
        pincode_cats = pincode_volume.apply(get_category).to_dict()
        df['category'] = df['pincode'].map(pincode_cats)
        
        return df
    
    def compute_per_capita_rate(self, df: pd.DataFrame, 
                                 count_col: str) -> pd.DataFrame:
        """
        Stage 1: Convert to per-capita rate.
        Formula: (Count / Population) * 1000
        If population missing, returns raw count.
        """
        if self.population_data is None or 'population' not in self.population_data.columns:
            return df
        
        # Merge population
        if 'population' not in df.columns:
             # Assuming population_data has 'pincode' as index or column
             df = df.merge(self.population_data[['pincode', 'population']], on='pincode', how='left')
        
        rate_col = f"{count_col}_rate"
        # Avoid division by zero
        df[rate_col] = np.where(df['population'] > 0, 
                               (df[count_col] / df['population']) * 1000, 
                               0)
        return df
    
    def compute_category_zscore(self, df: pd.DataFrame,
                                 rate_col: str) -> pd.DataFrame:
        """
        Stage 3: Z-score within urban/rural category.
        Calculates standardization relative to the peer group (Urban/Rural).
        """
        if 'category' not in df.columns:
            df = self.classify_urban_rural(df)
            
        # Compute mean and std per category
        stats = df.groupby('category')[rate_col].agg(['mean', 'std']).to_dict('index')
        self.category_stats[rate_col] = stats
        
        def get_zscore(row):
            cat = row['category']
            val = row[rate_col]
            if cat in stats and stats[cat]['std'] > 0:
                mean = stats[cat]['mean']
                std = stats[cat]['std']
                return (val - mean) / std
            return 0
            
        z_col = f"{rate_col}_zscore"
        df[z_col] = df.apply(get_zscore, axis=1)
        return df
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline.
        
        Steps:
        1. Clean state names
        2. Handle irregular numeric types
        3. Add derived date features
        4. Classify Urban/Rural
        """
        # 1. Normalize Names
        df = self._normalize_state_names(df)
        
        # 2. Fix irregularities in count columns
        count_cols = [c for c in df.columns if 'age' in c and 'outlier' not in c and 'demo' in c or 'bio' in c or 'age_' in c]
        df = self._handle_irregular_values(df, count_cols)
        
        # 3. Date features
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df['day_of_week'] = df['date'].dt.day_name()
            df['month'] = df['date'].dt.month
            df['is_weekend'] = df['date'].dt.dayofweek.isin([5, 6]).astype(int)
            
        # 4. Classification
        df = self.classify_urban_rural(df)
        
        return df.fillna(0)  # Final safeguard fill
