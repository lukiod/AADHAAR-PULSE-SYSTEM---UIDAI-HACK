
"""
Hierarchical Forecast Reconciliation.

Implements methods to ensure forecasts are consistent across different levels of the
geographic hierarchy (Pincode -> District -> State -> National).

Reference:
    Wickramasuriya et al. (2019): Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series
    https://robjhyndman.com/publications/mint/
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import scipy.linalg

class HierarchicalReconciliation:
    """
    Reconciles base forecasts to ensure coherency across the hierarchy.
    Implements Bottom-Up, Top-Down, and OLS/MinT methods.
    """
    
    def __init__(self):
        self.S_matrix = None
        self.tags = None
        self.bottom_series_names = None
        self.all_series_names = None
        
    def fit(self, df: pd.DataFrame, 
            pincode_col: str = 'pincode',
            district_col: str = 'district',
            state_col: str = 'state'):
        """
        Learn the hierarchy structure from the data.
        constructs the Summing Matrix (S).
        
        Args:
            df: DataFrame containing the hierarchy mapping (unique pincode-district-state)
        """
        # distinct hierarchy mapping
        hierarchy = df[[pincode_col, district_col, state_col]].drop_duplicates()
        
        self.bottom_series_names = hierarchy[pincode_col].sort_values().unique().tolist()
        
        # Identify all unique series at each level
        pincodes = self.bottom_series_names
        districts = hierarchy[district_col].unique().tolist()
        states = hierarchy[state_col].unique().tolist()
        national = ['Total']
        
        self.all_series_names = national + states + districts + pincodes
        
        n_bottom = len(pincodes)
        n_total = len(self.all_series_names)
        
        # Build S matrix
        # S has shape (n_total, n_bottom)
        # Rows are ordered: National, States, Districts, Pincodes
        # Cols are ordered: Pincodes
        
        S = np.zeros((n_total, n_bottom))
        
        # Map indices
        series_to_idx = {name: i for i, name in enumerate(self.all_series_names)}
        pincode_to_col_idx = {name: i for i, name in enumerate(pincodes)}
        
        # Fill S matrix
        for _, row in hierarchy.iterrows():
            p = row[pincode_col]
            d = row[district_col]
            s = row[state_col]
            
            col_idx = pincode_to_col_idx[p]
            
            # Pincode row (identity)
            S[series_to_idx[p], col_idx] = 1
            
            # District row
            S[series_to_idx[d], col_idx] = 1
            
            # State row
            S[series_to_idx[s], col_idx] = 1
            
            # National row
            S[series_to_idx['Total'], col_idx] = 1
            
        self.S_matrix = S
        print(f"Hierarchy fitted: {n_total} total series, {n_bottom} bottom series.")
        
    def reconcile(self, base_forecasts: pd.DataFrame, 
                  method: str = 'ols') -> pd.DataFrame:
        """
        Reconcile forecasts.
        
        Args:
            base_forecasts: DataFrame with columns [date, series_id, value]
                            Must contain forecasts for ALL levels if using MinT/OLS,
                            or at least Bottom level for Bottom-Up.
            method: 'bottom_up', 'ols', 'wls' (weighted least squares)
            
        Returns:
            DataFrame with reconciled forecasts
        """
        if self.S_matrix is None:
            raise ValueError("Hierarchy not fitted. Call fit() first.")
            
        # Pivot forecasts to shape (n_timestamps, n_series)
        Y_hat_df = base_forecasts.pivot(index='date', columns='series_id', values='value')
        
        # Ensure columns align with our S matrix rows
        # We need the vector y_hat of all base forecasts
        
        dates = Y_hat_df.index
        reconciled_results = []
        
        # Check if we have all series
        missing_series = [s for s in self.all_series_names if s not in Y_hat_df.columns]
        if missing_series and method != 'bottom_up':
            raise ValueError(f"Missing base forecasts for method {method}: {len(missing_series)} series missing.")
            
        S = self.S_matrix
        
        for date in dates:
            if method == 'bottom_up':
                # Extract bottom level forecasts
                # y_tilde = S * y_hat_bottom
                bottom_forecasts = Y_hat_df.loc[date, self.bottom_series_names].values
                y_tilde = S @ bottom_forecasts
                
            elif method in ['ols', 'mint']:
                # MinT approach (Optimal combination)
                # y_tilde = S(S'W^-1S)^-1 S'W^-1 y_hat
                # For OLS, W = I (Identity)
                # Then y_tilde = S(S'S)^-1 S' y_hat
                
                y_hat = Y_hat_df.loc[date, self.all_series_names].values
                
                if method == 'ols':
                    # OLS: P = (S'S)^-1 S'
                    # We can precompute this outside the loop for speed, but doing here for clarity
                    STS = S.T @ S
                    STS_inv = np.linalg.pinv(STS)
                    P = STS_inv @ S.T
                    
                    # Coherent bottom forecasts
                    b_tilde = P @ y_hat
                    
                    # All coherent forecasts
                    y_tilde = S @ b_tilde
                    
            # Store results
            for i, val in enumerate(y_tilde):
                reconciled_results.append({
                    'date': date,
                    'series_id': self.all_series_names[i],
                    'reconciled_value': val
                })
                
        return pd.DataFrame(reconciled_results)
    
    def check_coherency(self, df: pd.DataFrame, 
                        value_col: str = 'value',
                        tol: float = 1e-6) -> Dict:
        """
        Check if the forecasts are coherent with the hierarchy S matrix.
        
        Args:
            df: DataFrame containing forecasts for a specific timestamp
            value_col: Column name of values
            tol: Tolerance for floating point comparison
            
        Returns:
            Dictionary with status and max error
        """
        if self.S_matrix is None:
            raise ValueError("Hierarchy not fitted")
            
        # Extract values in correct order
        # Pivot to ensure alignment
        pivoted = df.pivot(index='date', columns='series_id', values=value_col)
        
        # We need to verify y_total = S * y_bottom
        # But our df might have all levels. 
        # So we extract bottom, compute expected aggregate, and compare.
        
        S = self.S_matrix
        results = {}
        
        for date, row in pivoted.iterrows():
            y_all = row[self.all_series_names].values # Vector of all levels
            
            # y_bottom corresponds to last n_bottom rows/cols based on my implementation
            # Row order: National, States, Districts, Pincodes
            # Col order: Pincodes
            
            # S maps Pincodes -> All Levels
            # So y_all_expected = S * y_pincodes
            
            # Identify pincode indices in all_series_names
            # My current implementation assumes S rows map to all_series_names in order
            
            # Extract bottom values
            bottom_vals = row[self.bottom_series_names].values
            
            expected_y = S @ bottom_vals
            
            diff = np.abs(y_all - expected_y)
            max_diff = np.max(diff)
            
            results[date] = {
                'coherent': max_diff < tol,
                'max_error': max_diff
            }
            
        return results

def aggregate_bottom_up(df: pd.DataFrame, 
                        value_col: str, 
                        pincode_col: str = 'pincode',
                        district_col: str = 'district',
                        state_col: str = 'state',
                        date_col: str = 'date') -> pd.DataFrame:
    """
    Simple helper to aggregate bottom-level data to all levels.
    """
    # Clone
    df = df.copy()
    
    # Bottom level
    bottom = df[[date_col, pincode_col, value_col]].rename(columns={pincode_col: 'series_id'})
    bottom['level'] = 'pincode'
    
    # District level
    dist = df.groupby([date_col, district_col])[value_col].sum().reset_index()
    dist = dist.rename(columns={district_col: 'series_id'})
    dist['level'] = 'district'
    
    # State level
    state = df.groupby([date_col, state_col])[value_col].sum().reset_index()
    state = state.rename(columns={state_col: 'series_id'})
    state['level'] = 'state'
    
    # National level
    nat = df.groupby([date_col])[value_col].sum().reset_index()
    nat['series_id'] = 'Total'
    nat['level'] = 'national'
    
    return pd.concat([bottom, dist, state, nat], ignore_index=True)

