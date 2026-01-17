"""
Trends Module for Aadhaar Pulse Analytics.

Implements migration detection and trend analysis using:
1. VAR (Vector Autoregression) for multivariate time-series modeling
2. Granger Causality for directional inference
3. Gravity Model for expected vs actual migration flows
"""

from .migration import (
    GrangerCausalityAnalyzer,
    GravityModel,
    MigrationDetector,
    run_granger_analysis,
    compute_gravity_residuals,
    detect_migration_corridors
)

__all__ = [
    'GrangerCausalityAnalyzer',
    'GravityModel', 
    'MigrationDetector',
    'run_granger_analysis',
    'compute_gravity_residuals',
    'detect_migration_corridors'
]
