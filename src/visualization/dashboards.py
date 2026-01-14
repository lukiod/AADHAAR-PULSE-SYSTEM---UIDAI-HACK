"""
Build interactive Plotly dashboards for all modules.
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

def create_anomaly_dashboard(cusum_results: pd.DataFrame, gat_results: pd.DataFrame) -> go.Figure:
    """
    Create anomaly detection dashboard combining NB-CUSUM and GAT-AE results.
    
    Args:
        cusum_results: DataFrame with columns ['date', 'value', 'cusum_pos', 'cusum_neg', 'anomaly_detected']
        gat_results: DataFrame with columns ['date', 'reconstruction_error', 'threshold', 'anomaly_detected']
        
    Returns:
        Plotly Figure object
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=("NB-CUSUM Control Chart", "GAT-AE Reconstruction Error")
    )

    # --- Panel 1: NB-CUSUM ---
    # Plot Original Metric
    fig.add_trace(
        go.Scatter(x=cusum_results['date'], y=cusum_results['value'],
                   mode='lines', name='Observed Value',
                   line=dict(color='blue', width=1)),
        row=1, col=1
    )
    
    # Plot CUSUM Statistics
    fig.add_trace(
        go.Scatter(x=cusum_results['date'], y=cusum_results['cusum_pos'],
                   mode='lines', name='CUSUM (+)',
                   line=dict(color='orange', width=1, dash='dash')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=cusum_results['date'], y=cusum_results['cusum_neg'],
                   mode='lines', name='CUSUM (-)',
                   line=dict(color='green', width=1, dash='dash')),
        row=1, col=1
    )
    
    # Highlight Anomalies
    anomalies = cusum_results[cusum_results['anomaly_detected']]
    fig.add_trace(
        go.Scatter(x=anomalies['date'], y=anomalies['value'],
                   mode='markers', name='CUSUM Anomaly',
                   marker=dict(color='red', size=8, symbol='x')),
        row=1, col=1
    )

    # --- Panel 2: GAT-AE ---
    # Plot Reconstruction Error
    fig.add_trace(
        go.Scatter(x=gat_results['date'], y=gat_results['reconstruction_error'],
                   mode='lines', name='Reconstruction Error',
                   line=dict(color='purple', width=1)),
        row=2, col=1
    )
    
    # Plot Threshold
    if 'threshold' in gat_results.columns:
        fig.add_trace(
            go.Scatter(x=gat_results['date'], y=gat_results['threshold'],
                       mode='lines', name='Threshold',
                       line=dict(color='red', width=1, dash='dot')),
            row=2, col=1
        )
        
    # Highlight GAT Anomalies
    gat_anomalies = gat_results[gat_results['anomaly_detected']]
    fig.add_trace(
        go.Scatter(x=gat_anomalies['date'], y=gat_anomalies['reconstruction_error'],
                   mode='markers', name='GAT Anomaly',
                   marker=dict(color='red', size=8, symbol='circle-open')),
        row=2, col=1
    )

    fig.update_layout(height=800, title_text="Anomaly Detection Dashboard")
    return fig


def create_forecast_dashboard(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> go.Figure:
    """
    Create forecasting dashboard with uncertainty bands.
    
    Args:
        forecasts: DataFrame with ['date', 'prediction', 'q10', 'q90']
        actuals: DataFrame with ['date', 'value']
        
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    # Plot Actuals
    fig.add_trace(
        go.Scatter(x=actuals['date'], y=actuals['value'],
                   mode='lines', name='Actual History',
                   line=dict(color='black', width=2))
    )

    # Plot Prediction
    fig.add_trace(
        go.Scatter(x=forecasts['date'], y=forecasts['prediction'],
                   mode='lines', name='Forecast',
                   line=dict(color='blue', width=2))
    )

    # Plot Uncertainty Bands (90%)
    # Upper Bound
    fig.add_trace(
        go.Scatter(
            x=forecasts['date'], y=forecasts['q90'],
            mode='lines',
            marker=dict(color="#444"),
            line=dict(width=0),
            showlegend=False
        )
    )
    # Lower Bound (Fill to previous trace)
    fig.add_trace(
        go.Scatter(
            x=forecasts['date'], y=forecasts['q10'],
            mode='lines',
            marker=dict(color="#444"),
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(68, 68, 68, 0.3)',
            name='80% Confidence Interval'
        )
    )

    fig.update_layout(
        title="Forecast vs Actuals with Uncertainty",
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode="x unified"
    )

    return fig


def create_migration_dashboard(granger_results: pd.DataFrame, flow_map_fig=None) -> go.Figure:
    """
    Create migration flow visualization.
    
    Args:
        granger_results: DataFrame with ['source', 'target', 'p_value', 'lag']
        flow_map_fig: Optional pre-generated map figure (Plotly object)
        
    Returns:
        Plotly Figure object (if flow_map_fig is None, creates a heatmap or network graph)
    """
    if flow_map_fig:
        return flow_map_fig
    
    # Fallback: Heatmap of Significance (P-values)
    # Pivot to get Source x Target matrix
    if granger_results.empty:
        return go.Figure().update_layout(title="No Granger Results Available")

    pivot_df = granger_results.pivot(index='source', columns='target', values='p_value')
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot_df.values,
        x=pivot_df.columns,
        y=pivot_df.index,
        colorscale='Viridis_r',  # Inverted so low p-values are bright/distinct
        text=np.around(pivot_df.values, 3),
        texttemplate="%{text}",
        colorbar=dict(title="P-Value")
    ))

    fig.update_layout(
        title="Granger Causality Significance Matrix",
        xaxis_title="Target District",
        yaxis_title="Source District"
    )
    
    return fig
