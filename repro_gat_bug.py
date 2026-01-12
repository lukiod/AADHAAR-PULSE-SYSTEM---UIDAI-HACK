
import pandas as pd
import torch
import sys
import os

# Add src to path
sys.path.append(os.getcwd())

try:
    from src.anomaly import SpatioTemporalAnomalyDetector, GAT_AVAILABLE
except ImportError:
    print("Could not import GAT module. Make sure requirements are installed.")
    sys.exit(1)

if not GAT_AVAILABLE:
    print("GAT not available (missing torch/torch_geometric?)")
    sys.exit(1)

def test_gat_output_columns():
    # create dummy data
    dates = pd.date_range(start='2024-01-01', periods=10)
    pincodes = ['110001', '110002', '110003']
    data = []
    for pin in pincodes:
        for d in dates:
            data.append({
                'date': d,
                'pincode': pin,
                'district': 'New Delhi',
                'state': 'Delhi',
                'total_enrolments': 100 + int(pin[-1])*10,
                'valid_enrolments': 90
            })
    
    df = pd.DataFrame(data)
    feature_cols = ['total_enrolments', 'valid_enrolments']
    
    detector = SpatioTemporalAnomalyDetector(
        feature_cols=feature_cols,
        epochs=1,
        seq_length=3
    )
    
    detector.fit(df, pincode_col='pincode', district_col='district', date_col='date')
    results = detector.detect(df, pincode_col='pincode', district_col='district', date_col='date')
    
    print("Result Columns:", results.columns.tolist())
    
    required = ['pincode', 'date', 'district', 'state', 'anomaly_score'] + feature_cols
    missing = [c for c in required if c not in results.columns]
    
    if missing:
        print(f"FAILED: Missing columns: {missing}")
        sys.exit(1)
    else:
        print("SUCCESS: All required columns present.")

if __name__ == "__main__":
    test_gat_output_columns()
