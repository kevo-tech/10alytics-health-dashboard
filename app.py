import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from pathlib import Path

# Configure wide mode layout
st.set_page_config(
    page_title="Clinical Performance & Recovery Monitor", 
    page_icon="🏥", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Use a white canvas throughout the dashboard.
st.markdown("""
<style>
    :root {
        color-scheme: light;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDataFrame"],
    [data-testid="stAlert"] {
        background-color: #FFFFFF !important;
        color: #111111 !important;
    }

    div:has(> [role="listbox"]) {
        background-color: #000000 !important;
    }

    [role="listbox"],
    [role="listbox"] [role="option"],
    [role="listbox"] [role="option"] * {
        background-color: #000000 !important;
        color: #FFFFFF !important;
    }

    [role="listbox"] [role="option"]:hover,
    [role="listbox"] [role="option"][aria-selected="true"],
    [role="listbox"] [role="option"][data-focused] {
        background-color: #333333 !important;
        color: #FFFFFF !important;
    }

    [data-testid="stMultiSelectTagsContainer"] [data-tag] {
        background-color: #F2F2F2 !important;
        border: 1px solid #D0D0D0 !important;
        color: #111111 !important;
    }

    [data-testid="stMultiSelectTagsContainer"] [data-tag] span,
    [data-testid="stMultiSelectTagsContainer"] [data-tag] button {
        color: #111111 !important;
    }

    h1, h2, h3 {
        color: #111111 !important;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        font-weight: 700;
    }

    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E5E5;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / 'merged_master_health_performance.csv')
    return df

try:
    df = load_data()
    
    st.title("🏥 Healthcare Systems Pandemic Performance & Recovery Monitor (2018-2024)")
    st.markdown("""
    <div style='background-color: #FFFFFF; color: #111111; padding: 15px; border-radius: 5px; border: 1px solid #FFFFFF; margin-bottom: 25px;'>
        <strong>Clinical Analytics Portal:</strong> Evaluating capacity absorption, efficiency trajectories, and excess mortality drivers 
        across 32 health systems utilizing peer-benchmarked quarterly Data Envelopment Analysis (DEA).
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Filters
    st.sidebar.header("🏥 Filter Clinical Cohort")
    selected_systems = st.sidebar.multiselect(
        "Select Health Systems", 
        options=sorted(df['system_name'].unique()), 
        default=sorted(df['system_name'].unique())[:3]
    )
    
    if not selected_systems:
        st.warning("Please select at least one health system to display metrics and visualizations.")
    else:
        filtered_df = df[df['system_name'].isin(selected_systems)].sort_values('year_quarter')
        
        # Row 1: KPI Metrics
        st.subheader("🩺 Cohort Key Performance Metrics (Latest Available Quarter)")
        latest_q = filtered_df['year_quarter'].max()
        latest_df = filtered_df[filtered_df['year_quarter'] == latest_q]
        
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f"""<div class='metric-card'>
                <span style='color: #666; font-size: 0.9em; font-weight: bold;'>Avg Capacity Strain (CSI)</span><br>
                <span style='font-size: 1.8em; color: #111111; font-weight: bold;'>{latest_df['CSI'].mean():.2f}</span>
            </div>""", unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""<div class='metric-card'>
                <span style='color: #666; font-size: 0.9em; font-weight: bold;'>Avg DEA Efficiency</span><br>
                <span style='font-size: 1.8em; color: #111111; font-weight: bold;'>{latest_df['dea_efficiency'].mean()*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"""<div class='metric-card'>
                <span style='color: #666; font-size: 0.9em; font-weight: bold;'>Avg Excess Mortality (per 100k)</span><br>
                <span style='font-size: 1.8em; color: #111111; font-weight: bold;'>{latest_df['excess_mortality_per_100k'].mean():.2f}</span>
            </div>""", unsafe_allow_html=True)
        with kpi4:
            st.markdown(f"""<div class='metric-card'>
                <span style='color: #666; font-size: 0.9em; font-weight: bold;'>Avg Nursing Vacancy Rate</span><br>
                <span style='font-size: 1.8em; color: #111111; font-weight: bold;'>{latest_df['vacancy_rate_pct'].mean():.1f}%</span>
            </div>""", unsafe_allow_html=True)
        
        st.write("")
        
        # Publication-ready, high-resolution download configuration for Plotly
        high_res_config = {
            'toImageButtonOptions': {
                'format': 'png',
                'filename': 'health_system_performance_export',
                'height': 1080,
                'width': 1920,
                'scale': 3 # 3x scale renders sharp 300 DPI high-res plots
            }
        }
        
        # Row 2: Larger Charts
        st.subheader("📈 Structural and Operational Trends Over Time")
        col1, col2 = st.columns(2)
        color_palette = px.colors.qualitative.Prism

        with col1:
            fig_csi = px.line(
                filtered_df, x='year_quarter', y='CSI', color='system_name',
                title="Capacity Strain Index (CSI) Evolution", 
                labels={'year_quarter': 'Quarter', 'CSI': 'Capacity Strain Score'},
                color_discrete_sequence=color_palette
            )
            fig_csi.update_layout(
                height=550,
                margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", y=-0.15),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#111111"
            )
            st.plotly_chart(fig_csi, use_container_width=True, config=high_res_config)
            
        with col2:
            fig_dea = px.line(
                filtered_df, x='year_quarter', y='dea_efficiency', color='system_name',
                title="DEA Efficiency Frontier Trajectory (Peer-Benchmarked)", 
                labels={'year_quarter': 'Quarter', 'dea_efficiency': 'Technical Efficiency Score'},
                color_discrete_sequence=color_palette
            )
            fig_dea.update_layout(
                height=550,
                margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", y=-0.15),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#111111"
            )
            st.plotly_chart(fig_dea, use_container_width=True, config=high_res_config)

        st.write("")

        # Row 3: High Impact Big Bubble Chart
        st.subheader("🔍 Stress Correlation Analysis")
        fig_scatter = px.scatter(
            filtered_df, x='CSI', y='excess_mortality_per_100k', color='system_name', 
            size='health_spend_per_capita_usd', hover_data=['year_quarter'],
            title="Operational Strain vs Excess Mortality (Size proportional to Health Spend per Capita)",
            labels={'CSI': 'Capacity Strain Index', 'excess_mortality_per_100k': 'Excess Mortality per 100k'},
            color_discrete_sequence=color_palette
        )
        fig_scatter.update_layout(
            height=650,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#111111"
        )
        st.plotly_chart(fig_scatter, use_container_width=True, config=high_res_config)
        
        # Row 4: Raw Data Inspector
        st.subheader("📋 Master Clinical Dataset Explorer")
        st.dataframe(filtered_df[['system_name', 'year_quarter', 'CSI', 'dea_efficiency', 'excess_mortality_per_100k', 'health_spend_per_capita_usd', 'vacancy_rate_pct']], use_container_width=True)
        
except Exception as e:
    st.error(f"Error loading dashboard data: {e}")
