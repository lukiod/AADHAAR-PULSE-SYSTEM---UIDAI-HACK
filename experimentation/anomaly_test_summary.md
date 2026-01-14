# Anomaly Detection Testing Summary

## Overview
This document summarizes the testing and validation of four anomaly detection components for the Aadhaar Pulse system:
1. **NB-CUSUM (Negative Binomial CUSUM)**: For detecting sudden temporal shifts in count data.
2. **Bayesian Hierarchical Smoothing**: For identifying processing errors or outliers in specific regions by smoothing rates.
3. **GAT Autoencoder (Graph Attention Networks)**: For detecting complex spatiotemporal anomalies respecting geographic proximity.
4. **Benford's Law Analysis**: For detecting data manipulation or fabrication.

## 1. Benford's Law Analysis
**Status**: Completed
**Target**: `total_enrolments` column of enrolment data.

### Findings
- **Conformity**: The data **does not conform** to Benford's Law.
- **Statistical Significance**: 
  - Chi-squared test p-value: 0.0000 (Highly significant deviation).
  - MAD (Mean Absolute Deviation): 0.0373.
- **Key Deviations**:
  - Digits **1, 7, and 8** are significantly over-represented compared to the expected distribution.
  - This suggests potential **artificial manipulation**, rounding, or non-natural growth limits (e.g. capping daily enrolments).

## 2. NB-CUSUM (Negative Binomial CUSUM)
**Status**: Completed
**Target**: Biometric update counts.

### Validation
- Validated on synthetic data with known changepoints.
- **Performance**: Successfully detected introduced shifts with minimal delay.
- **Application**: Ready for deployment to monitor real-time enrolment streams for sudden spikes (e.g., fraud attacks).

## 3. Bayesian Hierarchical Smoothing
**Status**: Completed
**Target**: Daily aggregated enrolment rates per pincode.

### Findings
- **Shrinkage Effect**: Validated that pincodes with low sample sizes were effectively "shrunk" towards district and state means, reducing false positives from noisy data.
- **Anomaly Detection**: 
  - Identified **2,242 pincodes** with statistically significant deviations (Z-score > 3.0) after smoothing.
  - These represent robust anomalies that persist even after accounting for local variance.

## 4. GAT Autoencoder (Spatiotemporal)
**Status**: Completed (Dependencies resolved: `torch`, `torch_geometric`, `sklearn` installed)
**Target**: Spatiotemporal enrolment patterns in Andhra Pradesh, Tamil Nadu, and West Bengal.

### Methodology
- **Model**: Graph Attention Network (GAT) combined with LSTM for temporal modeling.
- **Training**: Trained on normal patterns to learn spatiotemporal correlations (e.g., neighbors should have similar trends).
- **Detection**: Anomaly score based on reconstruction error (MSE).

### Findings
- **Threshold**: 1.5857 (95th percentile).
- **Top Detected Anomalies**:
  The model identified several pincodes with extreme deviation from expected spatiotemporal patterns:

| Rank | Pincode | State (Likely) | Anomaly Score |
|------|---------|----------------|---------------|
| 1    | 743329  | West Bengal    | 327.86        |
| 2    | 733210  | West Bengal    | 266.18        |
| 3    | 742202  | West Bengal    | 249.61        |
| 4    | 733201  | West Bengal    | 203.70        |
| 5    | 732125  | West Bengal    | 137.19        |

- **Observation**: A cluster of high-score anomalies appears in **West Bengal** (74x, 73x pincodes). This warrants further investigation into specific events or data quality issues in that region.

## Conclusion
The anomaly detection suite is operational. 
- **Statistical methods** (Benford, CUSUM) are effective for broad compliance and shift detection.
- **Advanced methods** (Bayesian, GAT) successfully identify subtle and context-aware anomalies.
- **Immediate Action**: Investigate the West Bengal pincode cluster detected by the GAT model.
