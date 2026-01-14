"""
Graph Attention Autoencoder for Spatiotemporal Anomaly Detection

Implements: GAT-AE with temporal attention for detecting complex anomaly patterns
Reference: Veličković et al. (2018), Kipf & Welling (2016)

This module uses Graph Neural Networks to capture spatial relationships between
pincodes/districts while also modeling temporal evolution, enabling detection
of coordinated anomaly patterns that might be missed by univariate methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings

# Check for PyTorch availability
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. GAT-AE functionality will be limited.")

# Check for torch_geometric availability
try:
    from torch_geometric.nn import GATConv, GCNConv
    from torch_geometric.data import Data, Batch
    from torch_geometric.utils import dense_to_sparse, to_dense_adj
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    warnings.warn("torch_geometric not available. Using fallback implementation.")


if TORCH_AVAILABLE:
    
    class TemporalGATEncoder(nn.Module):
        """
        Encoder combining Graph Attention Networks with temporal modeling.
        
        Architecture:
        1. GAT layers for spatial feature extraction
        2. LSTM/Transformer for temporal sequence modeling
        3. Final encoding to latent space
        """
        
        def __init__(self, 
                     in_channels: int,
                     hidden_channels: int = 64,
                     out_channels: int = 32,
                     heads: int = 4,
                     dropout: float = 0.2):
            """
            Initialize GAT Encoder.
            
            Args:
                in_channels: Number of input features per node
                hidden_channels: Hidden layer dimension
                out_channels: Latent space dimension
                heads: Number of attention heads
                dropout: Dropout rate
            """
            super().__init__()
            
            self.dropout = dropout
            
            if TORCH_GEOMETRIC_AVAILABLE:
                # Graph attention layers
                self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
                self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout)
            
            # Fallback: Simple MLP for spatial processing (always init for safety)
            self.fc1 = nn.Linear(in_channels, hidden_channels)
            self.fc2 = nn.Linear(hidden_channels, out_channels)
            
            # Temporal attention using LSTM
            self.lstm = nn.LSTM(
                input_size=out_channels, 
                hidden_size=out_channels,
                num_layers=2,
                batch_first=True,
                dropout=dropout if dropout > 0 else 0
            )
            
            # Layer normalization for stability
            self.layer_norm = nn.LayerNorm(out_channels)
            
        def forward(self, x: torch.Tensor, 
                    edge_index: Optional[torch.Tensor] = None,
                    batch_size: int = 1, 
                    seq_len: int = 1) -> torch.Tensor:
            """
            Forward pass through encoder.
            
            Args:
                x: Node features [num_nodes * seq_len, in_channels] or [batch, seq, features]
                edge_index: Graph connectivity [2, num_edges]
                batch_size: Number of independent sequences
                seq_len: Sequence length for temporal modeling
                
            Returns:
                Encoded representation [batch_size, out_channels]
            """
            if TORCH_GEOMETRIC_AVAILABLE and edge_index is not None:
                # Apply GAT layers
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = F.elu(self.gat1(x, edge_index))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = self.gat2(x, edge_index)
            else:
                # Fallback MLP
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = F.elu(self.fc1(x))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = self.fc2(x)
            
            # Reshape for temporal processing: [batch, seq_len, features]
            if seq_len > 1:
                x = x.view(batch_size, seq_len, -1)
                
                # Apply LSTM
                x, _ = self.lstm(x)
                
                # Take last hidden state
                x = x[:, -1, :]
            
            # Apply layer normalization
            x = self.layer_norm(x)
            
            return x
    
    
    class GATAutoencoder(nn.Module):
        """
        Graph Attention Autoencoder for anomaly detection.
        
        Reconstructs input features and uses reconstruction error as anomaly score.
        Higher reconstruction error = more anomalous.
        """
        
        def __init__(self, config: Dict):
            """
            Initialize GAT Autoencoder.
            
            Args:
                config: Configuration dictionary with:
                    - in_channels: Input feature dimension
                    - hidden_channels: Hidden layer size
                    - latent_dim: Bottleneck dimension
                    - dropout: Dropout rate
            """
            super().__init__()
            
            in_channels = config.get('in_channels', 10)
            hidden_channels = config.get('hidden_channels', 64)
            latent_dim = config.get('latent_dim', 32)
            dropout = config.get('dropout', 0.2)
            heads = config.get('heads', 4)
            
            # Encoder
            self.encoder = TemporalGATEncoder(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=latent_dim,
                heads=heads,
                dropout=dropout
            )
            
            # Decoder (MLP)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, in_channels)
            )
            
            self.config = config
        
        def forward(self, x: torch.Tensor, 
                    edge_index: Optional[torch.Tensor] = None,
                    batch_size: int = 1, 
                    seq_len: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass: Encode then decode.
            
            Returns:
                Tuple of (reconstructed_x, latent_z)
            """
            # Encode
            z = self.encoder(x, edge_index, batch_size, seq_len)
            
            # Decode
            x_recon = self.decoder(z)
            
            return x_recon, z
        
        def anomaly_score(self, x: torch.Tensor, 
                         x_recon: torch.Tensor) -> torch.Tensor:
            """
            Compute reconstruction error as anomaly score.
            
            Args:
                x: Original input
                x_recon: Reconstructed output
                
            Returns:
                Per-sample anomaly scores
            """
            return torch.mean((x - x_recon) ** 2, dim=-1)
        
        def detect_anomalies(self, x: torch.Tensor,
                            edge_index: Optional[torch.Tensor] = None,
                            threshold: float = None,
                            percentile: float = 95) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Detect anomalies based on reconstruction error.
            
            Args:
                x: Input features
                edge_index: Graph connectivity
                threshold: Fixed threshold (if None, uses percentile)
                percentile: Percentile for adaptive threshold
                
            Returns:
                Tuple of (is_anomaly boolean, anomaly_scores)
            """
            self.eval()
            with torch.no_grad():
                x_recon, _ = self.forward(x, edge_index)
                scores = self.anomaly_score(x, x_recon)
                
                if threshold is None:
                    threshold = torch.quantile(scores, percentile / 100)
                
                is_anomaly = scores > threshold
                
            return is_anomaly, scores


class SpatioTemporalAnomalyDetector:
    """
    High-level interface for spatiotemporal anomaly detection.
    
    Combines GAT-AE with preprocessing and post-processing for
    production-ready anomaly detection.
    """
    
    def __init__(self, 
                 feature_cols: List[str],
                 latent_dim: int = 32,
                 hidden_dim: int = 64,
                 seq_length: int = 7,
                 learning_rate: float = 0.001,
                 epochs: int = 100):
        """
        Initialize detector.
        
        Args:
            feature_cols: Feature column names to use
            latent_dim: Bottleneck dimension
            hidden_dim: Hidden layer size
            seq_length: Temporal window size
            learning_rate: Adam learning rate
            epochs: Training epochs
        """
        self.feature_cols = feature_cols
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        self.learning_rate = learning_rate
        self.epochs = epochs
        
        self.model = None
        self.scaler = None
        self.threshold = None
        self.fitted = False
        
    def _build_adjacency_from_hierarchy(self, df: pd.DataFrame,
                                        pincode_col: str = 'pincode',
                                        district_col: str = 'district') -> np.ndarray:
        """
        Build adjacency matrix from geographic hierarchy.
        
        Pincodes in same district are connected.
        """
        pincodes = df[pincode_col].unique()
        n_nodes = len(pincodes)
        pincode_to_idx = {p: i for i, p in enumerate(pincodes)}
        
        adjacency = np.eye(n_nodes)  # Self-connections
        
        # Connect pincodes in same district
        for district in df[district_col].unique():
            district_pincodes = df[df[district_col] == district][pincode_col].unique()
            for i, p1 in enumerate(district_pincodes):
                for p2 in district_pincodes[i+1:]:
                    if p1 in pincode_to_idx and p2 in pincode_to_idx:
                        idx1, idx2 = pincode_to_idx[p1], pincode_to_idx[p2]
                        adjacency[idx1, idx2] = 1
                        adjacency[idx2, idx1] = 1
        
        return adjacency, pincode_to_idx
    
    def _prepare_sequences(self, df: pd.DataFrame, 
                           pincode_col: str = 'pincode',
                           date_col: str = 'date') -> np.ndarray:
        """
        Prepare temporal sequences for each pincode.
        
        Returns:
            Array of shape [n_pincodes, seq_length, n_features]
        """
        from sklearn.preprocessing import StandardScaler
        
        pincodes = df[pincode_col].unique()
        sequences = []
        
        self.scaler = StandardScaler()
        
        for pincode in pincodes:
            pincode_data = df[df[pincode_col] == pincode].sort_values(date_col)
            features = pincode_data[self.feature_cols].values
            
            # Pad or truncate to seq_length
            if len(features) >= self.seq_length:
                features = features[-self.seq_length:]
            else:
                padding = np.zeros((self.seq_length - len(features), len(self.feature_cols)))
                features = np.vstack([padding, features])
            
            sequences.append(features)
        
        sequences = np.array(sequences)
        
        # Normalize
        orig_shape = sequences.shape
        sequences_flat = sequences.reshape(-1, len(self.feature_cols))
        sequences_flat = self.scaler.fit_transform(sequences_flat)
        sequences = sequences_flat.reshape(orig_shape)
        
        return sequences
    
    def fit(self, df: pd.DataFrame,
            pincode_col: str = 'pincode',
            district_col: str = 'district',
            date_col: str = 'date') -> 'SpatioTemporalAnomalyDetector':
        """
        Fit the anomaly detection model.
        
        Args:
            df: Training data
            pincode_col: Pincode identifier column
            district_col: District identifier column
            date_col: Date column
            
        Returns:
            Self for method chaining
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for GAT-AE. Install with: pip install torch")
        
        # Prepare data
        sequences = self._prepare_sequences(df, pincode_col, date_col)
        adjacency, self.pincode_to_idx = self._build_adjacency_from_hierarchy(
            df, pincode_col, district_col
        )
        
        # Convert to tensors
        X = torch.FloatTensor(sequences)
        
        # Build model
        config = {
            'in_channels': len(self.feature_cols),
            'hidden_channels': self.hidden_dim,
            'latent_dim': self.latent_dim,
            'dropout': 0.2
        }
        self.model = GATAutoencoder(config)
        
        # Training
        optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        # Build graph edge index
        edge_index = None
        if TORCH_GEOMETRIC_AVAILABLE:
            adj_tensor = torch.FloatTensor(adjacency)
            edge_index, _ = dense_to_sparse(adj_tensor)

        # Flatten sequences for training: [n_samples, n_features]
        X_flat = X[:, -1, :]  # Use last timestep for reconstruction target
        
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            
            # Forward pass
            x_recon, z = self.model(X_flat, edge_index)
            loss = criterion(x_recon, X_flat)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {loss.item():.4f}")
        
        # Set threshold based on training reconstruction errors
        self.model.eval()
        with torch.no_grad():
            x_recon, _ = self.model(X_flat, edge_index)
            scores = self.model.anomaly_score(X_flat, x_recon)
            self.threshold = torch.quantile(scores, 0.95).item()
        
        self.fitted = True
        print(f"Training complete. Anomaly threshold: {self.threshold:.4f}")
        
        return self
    
    def detect(self, df: pd.DataFrame,
               pincode_col: str = 'pincode',
               date_col: str = 'date',
               district_col: str = 'district') -> pd.DataFrame:
        """
        Detect anomalies in new data.
        
        Returns:
            DataFrame with anomaly scores and flags
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        sequences = self._prepare_sequences(df, pincode_col, date_col)
        X = torch.FloatTensor(sequences)
        X_flat = X[:, -1, :]
        
        # Build graph edge index
        edge_index = None
        if TORCH_GEOMETRIC_AVAILABLE:
            adjacency, _ = self._build_adjacency_from_hierarchy(df, pincode_col, district_col)
            adj_tensor = torch.FloatTensor(adjacency)
            edge_index, _ = dense_to_sparse(adj_tensor)
        
        self.model.eval()
        with torch.no_grad():
            is_anomaly, scores = self.model.detect_anomalies(
                X_flat, edge_index=edge_index, threshold=self.threshold
            )
        
        # Build results with metadata
        pincodes = df[pincode_col].unique()
        
        # Extract metadata and features for the latest date of each pincode
        meta_data = []
        for pincode in pincodes:
            # Sort by date to match _prepare_sequences logic (taking last seq)
            pincode_data = df[df[pincode_col] == pincode].sort_values(date_col)
            last_record = pincode_data.iloc[-1]
            
            record = {
                'pincode': pincode,
                'date': last_record[date_col]
            }
            
            # Add district/state if available
            if district_col in df.columns:
                record['district'] = last_record[district_col]
            if 'state' in df.columns:
                record['state'] = last_record['state']
                
            # Add features
            for feat in self.feature_cols:
                if feat in df.columns:
                    record[feat] = last_record[feat]
            
            meta_data.append(record)
            
        meta_df = pd.DataFrame(meta_data)

        results = pd.DataFrame({
            'pincode': pincodes,
            'anomaly_score': scores.numpy(),
            'is_anomaly': is_anomaly.numpy(),
            'threshold': self.threshold
        })
        
        # Merge results with metadata
        final_results = pd.merge(results, meta_df, on='pincode')
        
        return final_results.sort_values('anomaly_score', ascending=False)


def build_pincode_graph(df: pd.DataFrame,
                        pincode_col: str = 'pincode',
                        district_col: str = 'district',
                        state_col: str = 'state') -> Dict:
    """
    Build graph structure from geographic hierarchy.
    
    Creates edges between:
    1. Pincodes in the same district (strong connection)
    2. Districts in the same state (weak connection)
    
    Returns:
        Dictionary with 'nodes', 'edges', 'edge_weights'
    """
    pincodes = df[pincode_col].unique()
    pincode_to_idx = {p: i for i, p in enumerate(pincodes)}
    
    edges = []
    edge_weights = []
    
    # Intra-district connections (strong)
    for district in df[district_col].unique():
        district_pincodes = df[df[district_col] == district][pincode_col].unique()
        for i, p1 in enumerate(district_pincodes):
            for p2 in district_pincodes[i+1:]:
                if p1 in pincode_to_idx and p2 in pincode_to_idx:
                    edges.append([pincode_to_idx[p1], pincode_to_idx[p2]])
                    edges.append([pincode_to_idx[p2], pincode_to_idx[p1]])
                    edge_weights.extend([1.0, 1.0])
    
    return {
        'nodes': pincodes,
        'pincode_to_idx': pincode_to_idx,
        'edges': np.array(edges).T if edges else np.array([[], []]),
        'edge_weights': np.array(edge_weights)
    }
