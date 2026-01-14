"""
Data Loading Utilities for Aadhaar Pulse Analytics

This module handles loading of both raw and cleaned data using configuration from config.yaml.
"""

import pandas as pd
import yaml
import os
from pathlib import Path
from typing import Dict, Union

def get_project_root() -> Path:
    """Returns the project root directory."""
    # src/data/loader.py -> src/data -> src -> hack (root)
    return Path(__file__).parent.parent.parent

def load_config() -> dict:
    """Load configuration from config.yaml in project root."""
    root = get_project_root()
    config_path = root / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
        
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_data(cleaned: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load data based on configuration.
    
    Args:
        cleaned: If True, load cleaned datasets defined in config.
                 If False, load raw data by scanning directories (legacy behavior).
    
    Returns:
        Dictionary containing 'enrolment', 'demographic', 'biometric' DataFrames
    """
    config = load_config()
    root = get_project_root()
    data_config = config['data']
    
    datasets = {}
    
    if cleaned:
        print(f"📂 Loading CLEANED data from {data_config['cleaned_path']}...")
        clean_path = root / data_config['cleaned_path']
        
        for key, filename in data_config['files'].items():
            # Try as a specific single file first
            file_path = clean_path / filename
            loaded_dfs = []
            
            if file_path.exists() and file_path.is_file():
                print(f"   Loading {filename}...")
                loaded_dfs.append(pd.read_csv(file_path))
            else:
                # Fallback: Treat 'filename' as a pattern or prefix search for all matching csvs
                pattern = f"*{key}*.csv"
                print(f"   ℹ️ Single file {filename} not found, scanning for pattern '{pattern}'...")
                found_files = list(clean_path.glob(pattern))
                
                for f in found_files:
                     print(f"   Loading chunk {f.name}...")
                     loaded_dfs.append(pd.read_csv(f))
            
            if loaded_dfs:
                full_df = pd.concat(loaded_dfs, ignore_index=True)
                
                # Ensure date parsing
                if 'date' in full_df.columns:
                    full_df['date'] = pd.to_datetime(full_df['date'], errors='coerce')
                    full_df = full_df.sort_values('date').reset_index(drop=True)

                datasets[key] = full_df
                print(f"   ✅ {key.capitalize()}: {len(full_df):,} rows loaded")
            else:
                print(f"   ❌ No files found for {key}")
                datasets[key] = pd.DataFrame()
                
    else:
        # Legacy/Raw loading logic
        raw_path = root / data_config['raw_path']
        print(f"🔍 Scanning {raw_path} for RAW data files...")
        
        raw_datasets = {
            'enrolment': [],
            'demographic': [],
            'biometric': []
        }
        
        for category in raw_datasets.keys():
            pattern = f"*{category}*"
            for folder in raw_path.glob(pattern):
                csv_files = list(folder.rglob("*.csv"))
                for csv_file in csv_files:
                    try:
                        print(f"   Loading {csv_file.name}...")
                        df = pd.read_csv(csv_file)
                        raw_datasets[category].append(df)
                    except Exception as e:
                        print(f"   ❌ Error loading {csv_file.name}: {e}")
        
        # Concatenate
        for key, chunks in raw_datasets.items():
            if chunks:
                print(f"📦 Merging {len(chunks)} chunks for {key}...")
                full_df = pd.concat(chunks, ignore_index=True)
                
                if 'date' in full_df.columns:
                    full_df['date'] = pd.to_datetime(full_df['date'], format='%d-%m-%Y', errors='coerce')
                    full_df = full_df.sort_values('date').reset_index(drop=True)
                    
                datasets[key] = full_df
                print(f"   ✅ {key.capitalize()}: {len(full_df):,} rows loaded")
            else:
                datasets[key] = pd.DataFrame()

    return datasets

# Alias for backward compatibility (defaults to raw if no args provided, but recommended to switch)
def load_all_data(data_dir: str = None) -> Dict[str, pd.DataFrame]:
    """Deprecated: Use load_data(cleaned=True/False) instead."""
    # If data_dir is provided, it might represent a custom raw path, 
    # but here we'll map it to loading raw data to maintain behavior.
    return load_data(cleaned=False)

def get_data_summary(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Generate summary of datasets."""
    summary = []
    for name, df in data.items():
        if df.empty:
            continue
        info = {
            'dataset': name,
            'rows': len(df),
            'columns': len(df.columns),
            'date_min': df['date'].min() if 'date' in df.columns else None,
            'date_max': df['date'].max() if 'date' in df.columns else None,
            'unique_states': df['state'].nunique() if 'state' in df.columns else None,
            'unique_pincodes': df['pincode'].nunique() if 'pincode' in df.columns else None,
        }
        summary.append(info)
    return pd.DataFrame(summary)
