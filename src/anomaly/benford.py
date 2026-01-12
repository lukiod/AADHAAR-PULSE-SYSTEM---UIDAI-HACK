"""
Benford's Law Analysis for Fraud Detection

Implements: Rodriguez distribution generalization for bounded count data
Reference: Rodriguez (2004), Nigrini (2012)

Benford's Law describes the expected frequency distribution of first digits
in naturally occurring datasets. Deviations can indicate data manipulation.
However, for bounded count data typical in Aadhaar enrolments, we use
the Rodriguez generalization.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings


def get_first_digit(value: float) -> int:
    """Extract the first significant digit from a number."""
    if value <= 0 or np.isnan(value):
        return 0
    # Convert to string and find first non-zero digit
    str_val = str(abs(value))
    for char in str_val:
        if char.isdigit() and char != '0':
            return int(char)
    return 0


def get_first_two_digits(value: float) -> int:
    """Extract the first two significant digits from a number."""
    if value <= 0 or np.isnan(value):
        return 0
    str_val = str(int(abs(value)))
    if len(str_val) >= 2:
        return int(str_val[:2])
    elif len(str_val) == 1:
        return int(str_val[0])
    return 0


def benford_expected(digit_position: int = 1) -> np.ndarray:
    """
    Get expected frequencies according to Benford's Law.
    
    Args:
        digit_position: 1 for first digit, 2 for second digit
        
    Returns:
        Array of expected frequencies for digits 1-9 (first) or 0-9 (second)
    """
    if digit_position == 1:
        # P(d) = log10(1 + 1/d) for d = 1, 2, ..., 9
        digits = np.arange(1, 10)
        return np.log10(1 + 1/digits)
    elif digit_position == 2:
        # Second digit distribution (more uniform)
        probs = []
        for d in range(10):
            prob = sum(np.log10(1 + 1/(10*k + d)) for k in range(1, 10))
            probs.append(prob)
        return np.array(probs)
    else:
        raise ValueError("Only digit positions 1 and 2 are supported")


def rodriguez_benford(data: np.ndarray, 
                      upper_bound: float = None) -> Dict:
    """
    Apply Rodriguez generalization of Benford's Law for bounded data.
    
    The Rodriguez distribution adjusts for the fact that count data
    in real applications often has upper bounds, which distorts
    the pure Benford distribution.
    
    Formula: P(d) ∝ log(1 + 1/(d + η))
    where η is estimated from the upper bound.
    
    Args:
        data: Array of count values
        upper_bound: Maximum expected value (estimated from data if None)
        
    Returns:
        Dictionary with observed, expected, test statistics and p-values
    """
    data = np.asarray(data).flatten()
    data = data[~np.isnan(data)]
    data = data[data > 0]  # Remove zeros
    
    if len(data) < 30:
        warnings.warn("Sample size too small for reliable Benford analysis")
    
    # Estimate upper bound if not provided
    if upper_bound is None:
        upper_bound = np.percentile(data, 99)
    
    # Extract first digits
    first_digits = np.array([get_first_digit(val) for val in data])
    first_digits = first_digits[first_digits > 0]  # Remove failed extractions
    
    if len(first_digits) == 0:
        return {
            'error': 'No valid first digits extracted',
            'n_samples': 0
        }
    
    # Standard Benford expected frequencies
    benford_probs = benford_expected(digit_position=1)
    
    # Rodriguez adjustment factor
    # η depends on the ratio of data range to typical values
    eta = 0.1 * np.log10(upper_bound) if upper_bound > 10 else 0
    rodriguez_probs = np.log10(1 + 1/(np.arange(1, 10) + eta))
    rodriguez_probs = rodriguez_probs / rodriguez_probs.sum()  # Normalize
    
    # Observed distribution
    observed_counts = np.array([np.sum(first_digits == d) for d in range(1, 10)])
    n_total = np.sum(observed_counts)
    observed_freq = observed_counts / n_total
    
    # Expected counts
    benford_expected_counts = benford_probs * n_total
    rodriguez_expected_counts = rodriguez_probs * n_total
    
    # Chi-square test against Benford
    chi2_benford, p_benford = stats.chisquare(
        observed_counts, 
        f_exp=benford_expected_counts
    )
    
    # Chi-square test against Rodriguez
    chi2_rodriguez, p_rodriguez = stats.chisquare(
        observed_counts,
        f_exp=rodriguez_expected_counts
    )
    
    # Mean Absolute Deviation (MAD) - Nigrini's preferred measure
    mad_benford = np.mean(np.abs(observed_freq - benford_probs))
    mad_rodriguez = np.mean(np.abs(observed_freq - rodriguez_probs))
    
    # Nigrini's MAD thresholds for first digit:
    # Close conformity: MAD < 0.006
    # Acceptable conformity: 0.006 ≤ MAD < 0.012
    # Marginally acceptable: 0.012 ≤ MAD < 0.015
    # Nonconformity: MAD ≥ 0.015
    
    def classify_conformity(mad):
        if mad < 0.006:
            return "Close conformity"
        elif mad < 0.012:
            return "Acceptable conformity"
        elif mad < 0.015:
            return "Marginally acceptable"
        else:
            return "Nonconformity (potential manipulation)"
    
    # Second-order test (for more detailed analysis)
    first_two = np.array([get_first_two_digits(val) for val in data])
    first_two = first_two[(first_two >= 10) & (first_two <= 99)]
    
    return {
        'n_samples': n_total,
        'observed_freq': observed_freq,
        'benford_expected': benford_probs,
        'rodriguez_expected': rodriguez_probs,
        'observed_counts': observed_counts,
        
        # Benford comparison
        'chi2_benford': chi2_benford,
        'p_value_benford': p_benford,
        'mad_benford': mad_benford,
        'conformity_benford': classify_conformity(mad_benford),
        
        # Rodriguez comparison (more appropriate for bounded data)
        'chi2_rodriguez': chi2_rodriguez,
        'p_value_rodriguez': p_rodriguez,
        'mad_rodriguez': mad_rodriguez,
        'conformity_rodriguez': classify_conformity(mad_rodriguez),
        
        # Summary
        'primary_deviation_digits': np.argsort(np.abs(observed_freq - benford_probs))[::-1][:3] + 1,
        'upper_bound_used': upper_bound
    }


def benford_by_group(df: pd.DataFrame,
                     value_col: str,
                     group_col: str,
                     min_samples: int = 50) -> pd.DataFrame:
    """
    Apply Benford analysis to each group separately.
    
    Useful for comparing conformity across states, districts, etc.
    Groups that deviate significantly might warrant investigation.
    
    Args:
        df: DataFrame with data
        value_col: Column containing counts
        group_col: Column to group by
        min_samples: Minimum samples for analysis
        
    Returns:
        DataFrame with conformity results per group
    """
    results = []
    
    for group_name, group_data in df.groupby(group_col):
        values = group_data[value_col].values
        values = values[values > 0]  # Remove zeros
        
        if len(values) < min_samples:
            continue
        
        analysis = rodriguez_benford(values)
        
        if 'error' in analysis:
            continue
            
        results.append({
            group_col: group_name,
            'n_samples': analysis['n_samples'],
            'mad_benford': analysis['mad_benford'],
            'mad_rodriguez': analysis['mad_rodriguez'],
            'chi2_benford': analysis['chi2_benford'],
            'p_value_benford': analysis['p_value_benford'],
            'conformity': analysis['conformity_benford'],
            'most_deviant_digit': analysis['primary_deviation_digits'][0]
        })
    
    results_df = pd.DataFrame(results)
    
    # Sort by deviation (worst conformity first)
    if not results_df.empty:
        results_df = results_df.sort_values('mad_benford', ascending=False)
    
    return results_df


def plot_benford_analysis(result: Dict, title: str = "Benford's Law Analysis"):
    """
    Create visualization of Benford analysis results.
    
    Args:
        result: Output from rodriguez_benford()
        title: Plot title
        
    Returns:
        matplotlib figure
    """
    import matplotlib.pyplot as plt
    
    if 'error' in result:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.text(0.5, 0.5, f"Error: {result['error']}", 
                ha='center', va='center', fontsize=12)
        ax.axis('off')
        return fig
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    digits = np.arange(1, 10)
    x = np.arange(len(digits))
    width = 0.25
    
    # Left plot: Frequency comparison
    ax1 = axes[0]
    bars1 = ax1.bar(x - width, result['observed_freq'], width, 
                    label='Observed', color='steelblue', alpha=0.8)
    bars2 = ax1.bar(x, result['benford_expected'], width, 
                    label='Benford Expected', color='forestgreen', alpha=0.8)
    bars3 = ax1.bar(x + width, result['rodriguez_expected'], width, 
                    label='Rodriguez Adjusted', color='coral', alpha=0.8)
    
    ax1.set_xlabel('First Digit')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'{title}\nn = {result["n_samples"]:,}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(digits)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Right plot: Deviation analysis
    ax2 = axes[1]
    deviations = result['observed_freq'] - result['benford_expected']
    colors = ['red' if d > 0 else 'blue' for d in deviations]
    ax2.bar(digits, deviations, color=colors, alpha=0.7)
    ax2.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax2.axhline(0.015, color='red', linestyle='--', alpha=0.5, 
                label='Nonconformity threshold')
    ax2.axhline(-0.015, color='red', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('First Digit')
    ax2.set_ylabel('Deviation from Benford')
    ax2.set_title(f'Deviation Analysis\nMAD: {result["mad_benford"]:.4f} ({result["conformity_benford"]})')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Add summary text
    summary_text = f"""
    Chi² (Benford): {result['chi2_benford']:.2f} (p={result['p_value_benford']:.4f})
    Chi² (Rodriguez): {result['chi2_rodriguez']:.2f} (p={result['p_value_rodriguez']:.4f})
    Most deviant digits: {result['primary_deviation_digits'][:3]}
    """
    fig.text(0.5, -0.02, summary_text, ha='center', fontsize=9, 
             style='italic', color='gray')
    
    return fig


def detect_digit_anomalies(df: pd.DataFrame,
                           value_cols: List[str],
                           group_cols: List[str] = None,
                           mad_threshold: float = 0.015) -> pd.DataFrame:
    """
    Detect groups with significant Benford's Law deviations.
    
    This is a high-level function for identifying potential data manipulation
    at various aggregation levels.
    
    Args:
        df: Input DataFrame
        value_cols: List of count columns to analyze
        group_cols: Columns to group by (state, district, etc.)
        mad_threshold: MAD threshold for flagging nonconformity
        
    Returns:
        DataFrame of flagged anomalies
    """
    anomalies = []
    
    for value_col in value_cols:
        if group_cols:
            for group_col in group_cols:
                results = benford_by_group(df, value_col, group_col)
                
                # Flag groups exceeding threshold
                for _, row in results[results['mad_benford'] >= mad_threshold].iterrows():
                    anomalies.append({
                        'value_column': value_col,
                        'group_column': group_col,
                        'group_value': row[group_col],
                        'mad': row['mad_benford'],
                        'chi2': row['chi2_benford'],
                        'p_value': row['p_value_benford'],
                        'n_samples': row['n_samples'],
                        'most_deviant_digit': row['most_deviant_digit'],
                        'severity': 'HIGH' if row['mad_benford'] >= 0.02 else 'MEDIUM'
                    })
        else:
            # Analyze overall
            values = df[value_col].values
            result = rodriguez_benford(values)
            
            if 'error' not in result and result['mad_benford'] >= mad_threshold:
                anomalies.append({
                    'value_column': value_col,
                    'group_column': 'overall',
                    'group_value': 'all',
                    'mad': result['mad_benford'],
                    'chi2': result['chi2_benford'],
                    'p_value': result['p_value_benford'],
                    'n_samples': result['n_samples'],
                    'most_deviant_digit': result['primary_deviation_digits'][0],
                    'severity': 'HIGH' if result['mad_benford'] >= 0.02 else 'MEDIUM'
                })
    
    return pd.DataFrame(anomalies).sort_values('mad', ascending=False)


class BenfordAnalyzer:
    """
    Comprehensive Benford's Law analyzer for Aadhaar data.
    
    Provides methods for analyzing conformity at multiple levels
    and tracking changes over time.
    """
    
    def __init__(self, mad_threshold: float = 0.015):
        """
        Initialize analyzer.
        
        Args:
            mad_threshold: MAD threshold for flagging nonconformity
        """
        self.mad_threshold = mad_threshold
        self.results_history = []
        
    def analyze(self, df: pd.DataFrame,
                value_col: str,
                group_col: str = None,
                date_col: str = None) -> Dict:
        """
        Perform comprehensive Benford analysis.
        
        Args:
            df: Input data
            value_col: Column with counts
            group_col: Optional grouping column
            date_col: Optional date column for temporal analysis
            
        Returns:
            Analysis results dictionary
        """
        results = {
            'overall': None,
            'by_group': None,
            'by_time': None,
            'anomalies': []
        }
        
        # Overall analysis
        values = df[value_col].values
        results['overall'] = rodriguez_benford(values)
        
        # By group
        if group_col and group_col in df.columns:
            results['by_group'] = benford_by_group(df, value_col, group_col)
        
        # By time period
        if date_col and date_col in df.columns:
            df['_month'] = pd.to_datetime(df[date_col]).dt.to_period('M')
            results['by_time'] = benford_by_group(df, value_col, '_month')
            df.drop('_month', axis=1, inplace=True)
        
        # Identify anomalies
        if results['by_group'] is not None and not results['by_group'].empty:
            flagged = results['by_group'][
                results['by_group']['mad_benford'] >= self.mad_threshold
            ]
            results['anomalies'] = flagged.to_dict('records')
        
        self.results_history.append({
            'timestamp': pd.Timestamp.now(),
            'value_col': value_col,
            'results': results
        })
        
        return results
    
    def generate_report(self, results: Dict) -> str:
        """Generate human-readable report from analysis results."""
        report = []
        report.append("=" * 60)
        report.append("BENFORD'S LAW ANALYSIS REPORT")
        report.append("=" * 60)
        
        if results['overall'] and 'error' not in results['overall']:
            overall = results['overall']
            report.append(f"\n📊 OVERALL ANALYSIS (n = {overall['n_samples']:,})")
            report.append(f"   MAD (Benford): {overall['mad_benford']:.4f}")
            report.append(f"   Conformity: {overall['conformity_benford']}")
            report.append(f"   Chi² statistic: {overall['chi2_benford']:.2f}")
            report.append(f"   P-value: {overall['p_value_benford']:.4f}")
            
        if results['anomalies']:
            report.append(f"\n⚠️ FLAGGED ANOMALIES ({len(results['anomalies'])} groups)")
            for anom in results['anomalies'][:10]:  # Top 10
                report.append(f"   - {anom.get('state', anom.get('district', 'Unknown'))}: "
                             f"MAD = {anom['mad_benford']:.4f}")
        
        return "\n".join(report)
