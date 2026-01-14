"""
Anomaly Detection Module for Aadhaar Pulse Analytics

This module provides multiple anomaly detection techniques:

1. NB-CUSUM (Negative Binomial CUSUM)
   - Statistical process control for over-dispersed count data
   - Detects sudden shifts in enrolment patterns
   - Includes Bayesian hierarchical smoothing for stable estimates

2. GAT-AE (Graph Attention Autoencoder)
   - Deep learning approach for spatiotemporal anomalies
   - Captures complex patterns across geographic hierarchies
   - Uses reconstruction error as anomaly score

3. Benford's Law Analysis
   - Detects potential data manipulation
   - Uses Rodriguez generalization for bounded count data
   - Groups-level analysis for identifying suspicious regions
"""

# NB-CUSUM exports
from .nb_cusum import (
    NegativeBinomialCUSUM,
    BayesianHierarchicalSmoothing,
    analyze_pincode_anomalies,
    IsolationForestAnomalyDetector
)

# Benford's Law exports
from .benford import (
    rodriguez_benford,
    benford_by_group,
    plot_benford_analysis,
    detect_digit_anomalies,
    BenfordAnalyzer
)

# GAT-AE exports (with graceful fallback)
try:
    from .gat_autoencoder import (
        SpatioTemporalAnomalyDetector,
        build_pincode_graph
    )
    GAT_AVAILABLE = True
except ImportError:
    GAT_AVAILABLE = False
    SpatioTemporalAnomalyDetector = None
    build_pincode_graph = None

__all__ = [
    # NB-CUSUM
    'NegativeBinomialCUSUM',
    'BayesianHierarchicalSmoothing', 
    'analyze_pincode_anomalies',
    'IsolationForestAnomalyDetector',
    
    # Benford
    'rodriguez_benford',
    'benford_by_group',
    'plot_benford_analysis',
    'detect_digit_anomalies',
    'BenfordAnalyzer',
    
    # GAT-AE
    'SpatioTemporalAnomalyDetector',
    'build_pincode_graph',
    'GAT_AVAILABLE'
]
