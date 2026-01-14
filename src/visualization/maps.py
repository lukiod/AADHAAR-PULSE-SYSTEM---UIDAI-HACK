"""
Geospatial visualizations using Folium and Geopandas.
"""

import folium
import geopandas as gpd
import pandas as pd
from typing import List, Tuple

def create_base_map(center: List[float] = [20.5937, 78.9629], zoom: int = 5) -> folium.Map:
    """Initialize a base map centered on India."""
    return folium.Map(location=center, zoom_start=zoom, tiles='cartodbpositron')

def plot_choropleth(geo_df: gpd.GeoDataFrame, 
                    value_col: str, 
                    id_col: str,
                    legend_name: str = "Metric") -> folium.Map:
    """
    Create a choropleth map.
    
    Args:
        geo_df: GeoDataFrame with geometry and value column.
        value_col: Column name to visualize.
        id_col: Column matching GeoJSON feature id.
    """
    m = create_base_map()
    
    folium.Choropleth(
        geo_data=geo_df,
        data=geo_df,
        columns=[id_col, value_col],
        key_on=f'feature.properties.{id_col}',
        fill_color='YlOrRd',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name=legend_name
    ).add_to(m)
    
    return m

def plot_migration_flows(flows: pd.DataFrame, 
                         locations: pd.DataFrame,
                         m: folium.Map = None) -> folium.Map:
    """
    Plot migration flows as lines between locations.
    
    Args:
        flows: DataFrame with ['source', 'target', 'weight']
        locations: DataFrame with ['id', 'lat', 'lon']
        m: Existing map object (optional)
    """
    if m is None:
        m = create_base_map()
        
    # Create lookup for coordinates
    loc_map = locations.set_index('id')[['lat', 'lon']].to_dict('index')
    
    for _, row in flows.iterrows():
        src_id = row['source']
        tgt_id = row['target']
        weight = row.get('weight', 1)
        
        if src_id in loc_map and tgt_id in loc_map:
            src_coords = [loc_map[src_id]['lat'], loc_map[src_id]['lon']]
            tgt_coords = [loc_map[tgt_id]['lat'], loc_map[tgt_id]['lon']]
            
            folium.PolyLine(
                locations=[src_coords, tgt_coords],
                weight=min(weight / 10, 5),  # Scale weight
                color='blue',
                opacity=0.6
            ).add_to(m)
            
    return m
