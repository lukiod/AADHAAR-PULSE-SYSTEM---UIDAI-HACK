
import sys
import pandas as pd
import warnings
warnings.filterwarnings('ignore') # Suppress warnings for cleaner output

# Add current directory to path so we can import src
sys.path.append('.')

from src.data.loader import load_data
from src.anomaly import SpatioTemporalAnomalyDetector, GAT_AVAILABLE

def run_gat():
    print("Checking GAT availability...")
    if not GAT_AVAILABLE:
        print("ERROR: GAT is not available. Please install torch, torch_geometric, and sklearn.")
        return

    print("Loading data...")
    try:
        data = load_data(cleaned=True)
        enrolment_df = data['enrolment']
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print("Data loaded.")
    print(f"Columns: {enrolment_df.columns.tolist()}")

    # Filter for a subset to make it faster and testable
    target_states = ['Andhra Pradesh', 'Tamil Nadu', 'West Bengal']
    print(f"Filtering for states: {target_states}")
    sample_df = enrolment_df[enrolment_df['state'].isin(target_states)].copy()
    
    if sample_df.empty:
        print("Warning: Sample DataFrame is empty. Checking states in data.")
        print(f"Available states: {enrolment_df['state'].unique()[:10]}")
        return

    # Ensure date is datetime
    sample_df['date'] = pd.to_datetime(sample_df['date'])
    
    # Sort by date
    sample_df = sample_df.sort_values('date')

    print(f"Sample size: {len(sample_df)} rows")
    
    # Feature columns - checking what's available
    # Assuming 'total_enrolments' is the main one.
    feature_cols = ['total_enrolments']
    
    # Check if other potential features exist (e.g. valid_enrolments, rejected_enrolments)
    for col in ['valid_enrolments', 'rejected_enrolments', 'udpate_requests']:
        if col in sample_df.columns:
            feature_cols.append(col)
            
    print(f"Using features: {feature_cols}")

    detector = SpatioTemporalAnomalyDetector(
        feature_cols=feature_cols,
        latent_dim=16,
        hidden_dim=32,
        epochs=5, # Short run for verification
        seq_length=5
    )
    
    print("\nFitting GAT model...")
    try:
        detector.fit(
            sample_df,
            pincode_col='pincode',
            district_col='district',
            date_col='date'
        )
    except Exception as e:
        print(f"Error during fitting: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("Detecting anomalies...")
    try:
        results = detector.detect(sample_df)
    except Exception as e:
        print(f"Error during detection: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nTop 10 Anomalous Pincodes:")
    print(results.head(10))
    
    # Save results
    results.to_csv('gat_analysis_results.csv', index=False)
    print("\nResults saved to gat_analysis_results.csv")

if __name__ == "__main__":
    run_gat()
