# Aadhaar Pulse Analytics System
"""
Complete analytics system for Aadhaar enrolment and update data.

Modules:
- anomaly: NB-CUSUM, GAT-AE, Benford's Law for anomaly detection
- forecasting: TFT model and MinT hierarchical reconciliation
- data: Data loading, preprocessing, and ZINB missing data handling
- trends: VAR, Granger Causality, Gravity Model for migration detection
- visualization: Dashboard and chart generation
"""

from . import anomaly
from . import forecasting
from . import data
from . import trends
from . import visualization

__all__ = ['anomaly', 'forecasting', 'data', 'trends', 'visualization']
