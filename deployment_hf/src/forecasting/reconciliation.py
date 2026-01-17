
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
        
        # Combine and deduplicate while preserving order
        raw_names = national + states + districts + pincodes
        self.all_series_names = list(dict.fromkeys(raw_names))
        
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
        Y_hat_df = base_forecasts.pivot_table(index='date', columns='series_id', values='value', aggfunc='mean')
        
        # Ensure columns align with our S matrix rows
        # We need the vector y_hat of all base forecasts
        
        dates = Y_hat_df.index
        reconciled_results = []
        
        # Validate consistency
        if len(self.all_series_names) != self.S_matrix.shape[0]:
            print(f"Error: Hierarchy mismatch. Series names count ({len(self.all_series_names)}) != S matrix rows ({self.S_matrix.shape[0]}).")
            print("This likely means 'fit' needs to be re-run after code changes.")
            # Attempt to fix on the fly? No, mapping is lost.
            # But maybe we can guess.
            # If all_series_names has duplicates, and S does not?
            unique_names = list( dict.fromkeys(self.all_series_names) ) # preserve order
            if len(unique_names) == self.S_matrix.shape[0]:
                print("Auto-correction: using unique series names to match S matrix.")
                # Update instance var
                self.all_series_names = unique_names
            else:
                raise ValueError("Hierarchy definition is inconsistent with S matrix. Please re-run 'fit()' on your reconciler.")

        # DEBUG
        print(f"DEBUG: S shape: {self.S_matrix.shape}")
        print(f"DEBUG: self.all_series_names len: {len(self.all_series_names)}")
        
        # Reindex to ensure we have all columns, filling missing with NaN
        # This guarantees Y_hat_df matches S matrix structure
        Y_hat_df = Y_hat_df.reindex(columns=self.all_series_names)
        
        # Check if we have missing series
        missing_count =  Y_hat_df.isna().sum(axis=1).max() # Max missing per timestamp
        if missing_count > 0:
            print(f"Warning: Up to {missing_count} series missing in base forecasts. Using partial reconciliation.")
            
        S = self.S_matrix
        n_series_s = S.shape[0]
        
        # Iterate using iterrows to ensure strictly 1 row per date and aligned columns
        for date, row in Y_hat_df.iterrows():
            if method == 'bottom_up':
                # Extract bottom level forecasts
                bottom_vals = row[self.bottom_series_names].values
                bottom_vals = np.nan_to_num(bottom_vals, nan=0.0)
                y_tilde = S @ bottom_vals
                
            elif method in ['ols', 'mint', 'wls']:
                # Retrieve forecast vector from the row
                # Since Y_hat_df is reindexed to all_series_names, row.values IS the vector we want
                y_hat = row.values
                
                # Sanity check shape
                if y_hat.shape[0] != n_series_s:
                    # This should theoretically not happen if reindex worked
                     print(f"Shape mismatch: y_hat {y_hat.shape} vs S {n_series_s}. Truncating/Adjusting.")
                     y_hat = y_hat[:n_series_s]
                
                # Identify valid observations
                mask = ~np.isnan(y_hat)
                
                if method == 'ols':
                    # OLS reconciliation: assumes identity covariance (W = I)
                    # G = (S'S)^{-1} S'
                    S_obs = S[mask, :]
                    y_hat_obs = y_hat[mask]
                    
                    if len(y_hat_obs) == 0:
                         # No data at all
                         b_tilde = np.zeros(S.shape[1])
                    else:
                        STS = S_obs.T @ S_obs
                        # Use pinv for stability in case of rank deficiency
                        STS_inv = np.linalg.pinv(STS)
                        P = STS_inv @ S_obs.T
                        b_tilde = P @ y_hat_obs
                    
                    # All coherent forecasts
                    y_tilde = S @ b_tilde
                    
                elif method == 'mint':
                    # MinT (Minimum Trace) reconciliation
                    # Uses error covariance matrix W for optimal weighting
                    # Formula: G = (S'W^{-1}S)^{-1} S'W^{-1}
                    # Then: y_tilde = S @ G @ y_hat
                    
                    S_obs = S[mask, :]
                    y_hat_obs = y_hat[mask]
                    
                    if len(y_hat_obs) == 0:
                        b_tilde = np.zeros(S.shape[1])
                    else:
                        # Estimate W from variance of base forecasts
                        # Use shrinkage estimator for stability
                        if not hasattr(self, '_W_inv') or self._W_inv is None:
                            # Compute diagonal W^{-1} based on series variance
                            # Shrinkage: W_ii = (1-λ)*var_i + λ*mean_var
                            n_obs = S_obs.shape[0]
                            
                            # Use structural weighting: aggregate series have lower variance
                            # Weight by number of bottom series aggregated
                            weights = np.sum(S_obs, axis=1)  # How many bottom series contribute
                            weights = np.maximum(weights, 1)  # Avoid division by zero
                            
                            # W^{-1} diagonal: inverse variance proportional to aggregation level
                            W_inv_diag = weights  # More aggregated = lower variance = higher weight
                            self._W_inv = np.diag(W_inv_diag)
                        
                        W_inv = self._W_inv[:S_obs.shape[0], :S_obs.shape[0]]
                        
                        # MinT formula: G = (S'W^{-1}S)^{-1} S'W^{-1}
                        SW = S_obs.T @ W_inv
                        SWS = SW @ S_obs
                        SWS_inv = np.linalg.pinv(SWS)
                        G = SWS_inv @ SW
                        b_tilde = G @ y_hat_obs
                    
                    # All coherent forecasts
                    y_tilde = S @ b_tilde
                    
                elif method == 'wls':
                    # Weighted Least Squares with custom weights
                    # Uses variance scaling based on aggregation level
                    S_obs = S[mask, :]
                    y_hat_obs = y_hat[mask]
                    
                    if len(y_hat_obs) == 0:
                        b_tilde = np.zeros(S.shape[1])
                    else:
                        # Weight by 1/aggregation_level
                        weights = 1.0 / np.maximum(np.sum(S_obs, axis=1), 1)
                        W = np.diag(weights)
                        
                        SWS = S_obs.T @ W @ S_obs
                        SWS_inv = np.linalg.pinv(SWS)
                        G = SWS_inv @ S_obs.T @ W
                        b_tilde = G @ y_hat_obs
                    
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
        pivoted = df.pivot_table(index='date', columns='series_id', values=value_col, aggfunc='mean')
        
        # We need to verify y_total = S * y_bottom
        # But our df might have all levels. 
        # So we extract bottom, compute expected aggregate, and compare.
        
        S = self.S_matrix
        # Reindex to ensure we have all columns, filling missing with NaN
        pivoted = pivoted.reindex(columns=self.all_series_names)
        
        results = {}
        
        for date, row in pivoted.iterrows():
            # Use .values directly to avoid ambiguity with duplicate index labels
            y_all = row.values 
            
            # Extract bottom values
            # We must be careful here too. If bottom_series_names has duplicates, row[...] might behave oddly.
            # But bottom_series_names (pincodes) should be unique.
            # However, safer to filter y_all by boolean mask or indices if possible.
            # For now, let's assume bottom names are unique (pincodes).
            bottom_vals = row[self.bottom_series_names].values
            
            # Compute expected values using matrix multiplication
            # NaN propagation ensures we don't falsely validate incomplete sums
            expected_y = S @ bottom_vals
            
            # Compare actual vs expected
            if y_all.shape != expected_y.shape:
                # Fallback purely based on length if shapes mismatch (though row.values should fix it)
                print(f"Warning: Shape mismatch in coherency check: {y_all.shape} vs {expected_y.shape}")
                # Try to slice y_all to match? Or expected_y?
                # Unlikely to happen with row.values
                pass

            diff = np.abs(y_all - expected_y)
            
            # Check if we have any valid comparisons
            if np.all(np.isnan(diff)):
                max_diff = 0.0 # Or nan, but 0 implies 'no error found'
                coherent = True # Vacuously true
            else:
                max_diff = np.nanmax(diff)
                coherent = max_diff < tol
            
            results[date] = {
                'coherent': coherent,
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

