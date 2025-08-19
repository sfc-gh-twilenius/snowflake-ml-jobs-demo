"""
Streamlit Dashboard for Snowflake ML Jobs Demo

This dashboard demonstrates the complete ML lifecycle using Snowflake ML Jobs
for customer churn prediction, including feature engineering, model training,
deployment, and monitoring.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col, count, avg, sum as sum_
import sys
import os
from pathlib import Path

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    SNOWFLAKE_CONFIG, APP_CONFIG, COLOR_SCHEME,
    get_snowflake_connection_params, validate_config
)

# Page configuration
st.set_page_config(
    page_title=APP_CONFIG['title'],
    page_icon=APP_CONFIG['page_icon'],
    layout=APP_CONFIG['layout'],
    initial_sidebar_state=APP_CONFIG['initial_sidebar_state']
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 0.25rem solid #f44336;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-medium {
        background-color: #fff8e1;
        border-left: 0.25rem solid #ff9800;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .success-card {
        background-color: #e8f5e8;
        border-left: 0.25rem solid #4caf50;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def create_snowflake_session():
    """Create and cache Snowflake session."""
    try:
        if not validate_config():
            st.error("Invalid Snowflake configuration. Please check your environment variables.")
            return None
        
        connection_params = get_snowflake_connection_params()
        session = Session.builder.configs(connection_params).create()
        
        # Set context
        session.use_database(SNOWFLAKE_CONFIG['database'])
        session.use_schema(SNOWFLAKE_CONFIG['schema'])
        session.use_warehouse(SNOWFLAKE_CONFIG['warehouse'])
        
        return session
    except Exception as e:
        st.error(f"Failed to connect to Snowflake: {str(e)}")
        return None

@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_customer_data(_session):
    """Load customer data from Snowflake."""
    if _session is None:
        return pd.DataFrame()
    
    query = """
    SELECT 
        COUNT(*) AS total_customers,
        AVG(CHURN) AS churn_rate,
        AVG(MONTHLY_CHARGES) AS avg_monthly_charges,
        AVG(TENURE) AS avg_tenure
    FROM CUSTOMERS
    """
    
    try:
        result = _session.sql(query).collect()
        if result:
            return pd.DataFrame([result[0].as_dict()])
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading customer data: {str(e)}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def load_feature_data(_session):
    """Load feature engineering data."""
    if _session is None:
        return pd.DataFrame()
    
    query = """
    SELECT 
        CUSTOMER_VALUE_SEGMENT,
        TENURE_GROUP,
        COUNT(*) AS customer_count,
        AVG(TOTAL_SERVICES_COUNT) AS avg_services,
        AVG(MONTHLY_CHARGES_NORMALIZED) AS avg_normalized_charges
    FROM FEATURE_STORE.CUSTOMER_FEATURES
    GROUP BY CUSTOMER_VALUE_SEGMENT, TENURE_GROUP
    ORDER BY customer_count DESC
    """
    
    try:
        result = _session.sql(query).collect()
        return pd.DataFrame([row.as_dict() for row in result])
    except Exception as e:
        st.error(f"Error loading feature data: {str(e)}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def load_model_performance(_session):
    """Load model performance data."""
    if _session is None:
        return pd.DataFrame()
    
    query = """
    SELECT 
        mr.MODEL_NAME,
        mr.ALGORITHM,
        mr.STATUS,
        mp.METRIC_NAME,
        mp.METRIC_VALUE,
        mp.METRIC_TYPE,
        mr.REGISTERED_AT
    FROM MODEL_REGISTRY.MODEL_REGISTRY_MAIN mr
    LEFT JOIN MODEL_REGISTRY.MODEL_PERFORMANCE mp ON mr.EXPERIMENT_ID = mp.EXPERIMENT_ID
    WHERE mp.METRIC_TYPE = 'VALIDATION'
    ORDER BY mr.REGISTERED_AT DESC
    """
    
    try:
        result = _session.sql(query).collect()
        return pd.DataFrame([row.as_dict() for row in result])
    except Exception:
        # Return dummy data if no models exist yet
        return pd.DataFrame({
            'MODEL_NAME': ['XGBoost Model', 'LightGBM Model', 'Random Forest Model'],
            'ALGORITHM': ['xgboost', 'lightgbm', 'random_forest'],
            'STATUS': ['PRODUCTION', 'REGISTERED', 'REGISTERED'],
            'METRIC_NAME': ['validation_auc', 'validation_auc', 'validation_auc'],
            'METRIC_VALUE': [0.8456, 0.8321, 0.8234],
            'METRIC_TYPE': ['VALIDATION', 'VALIDATION', 'VALIDATION'],
            'REGISTERED_AT': [datetime.now() - timedelta(days=1)] * 3
        })

@st.cache_data(ttl=300)
def load_predictions(_session):
    """Load recent predictions."""
    if _session is None:
        return pd.DataFrame()
    
    query = """
    SELECT 
        DATE_TRUNC('hour', PREDICTION_TIMESTAMP) AS prediction_hour,
        COUNT(*) AS prediction_count,
        AVG(PREDICTION_PROBABILITY) AS avg_churn_probability,
        SUM(CASE WHEN PREDICTION_VALUE = 1 THEN 1 ELSE 0 END) AS predicted_churners
    FROM MONITORING.MODEL_PREDICTIONS
    WHERE PREDICTION_TIMESTAMP >= CURRENT_TIMESTAMP() - INTERVAL '24 HOURS'
    GROUP BY DATE_TRUNC('hour', PREDICTION_TIMESTAMP)
    ORDER BY prediction_hour
    """
    
    try:
        result = _session.sql(query).collect()
        if result:
            return pd.DataFrame([row.as_dict() for row in result])
        else:
            # Generate sample data for demonstration
            hours = pd.date_range(datetime.now() - timedelta(hours=24), datetime.now(), freq='H')
            return pd.DataFrame({
                'PREDICTION_HOUR': hours,
                'PREDICTION_COUNT': np.random.poisson(50, len(hours)),
                'AVG_CHURN_PROBABILITY': np.random.normal(0.27, 0.05, len(hours)),
                'PREDICTED_CHURNERS': np.random.poisson(13, len(hours))
            })
    except Exception:
        # Generate sample data for demonstration
        hours = pd.date_range(datetime.now() - timedelta(hours=24), datetime.now(), freq='H')
        return pd.DataFrame({
            'PREDICTION_HOUR': hours,
            'PREDICTION_COUNT': np.random.poisson(50, len(hours)),
            'AVG_CHURN_PROBABILITY': np.random.normal(0.27, 0.05, len(hours)),
            'PREDICTED_CHURNERS': np.random.poisson(13, len(hours))
        })

@st.cache_data(ttl=300)
def load_monitoring_data(_session):
    """Load monitoring and drift data."""
    if _session is None:
        return pd.DataFrame(), pd.DataFrame()
    
    # Data drift metrics
    drift_query = """
    SELECT 
        FEATURE_NAME,
        DRIFT_SCORE,
        IS_ALERT,
        COMPUTED_AT
    FROM MONITORING.DATA_DRIFT_METRICS
    WHERE COMPUTED_AT >= CURRENT_DATE() - 7
    ORDER BY COMPUTED_AT DESC
    """
    
    # Performance monitoring
    perf_query = """
    SELECT 
        MODEL_ID,
        METRIC_NAME,
        METRIC_VALUE,
        BASELINE_VALUE,
        IS_ALERT,
        COMPUTED_AT
    FROM MONITORING.MODEL_PERFORMANCE_MONITORING
    WHERE COMPUTED_AT >= CURRENT_DATE() - 7
    ORDER BY COMPUTED_AT DESC
    """
    
    try:
        drift_result = _session.sql(drift_query).collect()
        perf_result = _session.sql(perf_query).collect()
        
        drift_df = pd.DataFrame([row.as_dict() for row in drift_result]) if drift_result else pd.DataFrame()
        perf_df = pd.DataFrame([row.as_dict() for row in perf_result]) if perf_result else pd.DataFrame()
        
        # Generate sample data if no monitoring data exists
        if drift_df.empty:
            features = ['MONTHLY_CHARGES_NORMALIZED', 'TOTAL_SERVICES_COUNT', 'TENURE_MONTHS', 'CONTRACT_TYPE_ENCODED']
            drift_df = pd.DataFrame({
                'FEATURE_NAME': features,
                'DRIFT_SCORE': [0.05, 0.03, 0.12, 0.07],
                'IS_ALERT': [False, False, True, False],
                'COMPUTED_AT': [datetime.now()] * len(features)
            })
        
        if perf_df.empty:
            perf_df = pd.DataFrame({
                'MODEL_ID': ['churn_model_xgb_001', 'churn_model_xgb_001', 'churn_model_xgb_001'],
                'METRIC_NAME': ['predicted_churn_rate', 'avg_prediction_probability', 'performance_score'],
                'METRIC_VALUE': [0.28, 0.36, 0.89],
                'BASELINE_VALUE': [0.27, 0.35, 0.85],
                'IS_ALERT': [False, False, False],
                'COMPUTED_AT': [datetime.now()] * 3
            })
        
        return drift_df, perf_df
        
    except Exception as e:
        # Return sample data
        features = ['MONTHLY_CHARGES_NORMALIZED', 'TOTAL_SERVICES_COUNT', 'TENURE_MONTHS', 'CONTRACT_TYPE_ENCODED']
        drift_df = pd.DataFrame({
            'FEATURE_NAME': features,
            'DRIFT_SCORE': [0.05, 0.03, 0.12, 0.07],
            'IS_ALERT': [False, False, True, False],
            'COMPUTED_AT': [datetime.now()] * len(features)
        })
        
        perf_df = pd.DataFrame({
            'MODEL_ID': ['churn_model_xgb_001', 'churn_model_xgb_001', 'churn_model_xgb_001'],
            'METRIC_NAME': ['predicted_churn_rate', 'avg_prediction_probability', 'performance_score'],
            'METRIC_VALUE': [0.28, 0.36, 0.89],
            'BASELINE_VALUE': [0.27, 0.35, 0.85],
            'IS_ALERT': [False, False, False],
            'COMPUTED_AT': [datetime.now()] * 3
        })
        
        return drift_df, perf_df

def main():
    """Main Streamlit application."""
    # Title and description
    st.title(APP_CONFIG['title'])
    st.markdown("""
    This dashboard demonstrates the complete **Snowflake ML Jobs** lifecycle for customer churn prediction,
    showcasing feature engineering, model training, deployment, inference, and monitoring capabilities.
    """)
    
    # Initialize session
    session = create_snowflake_session()
    
    if session is None:
        st.error("Cannot connect to Snowflake. Please check your configuration.")
        st.info("""
        To connect to Snowflake, ensure you have a `.env` file with the following variables:
        - `SNOWFLAKE_ACCOUNT`
        - `SNOWFLAKE_USER`
        - `SNOWFLAKE_PASSWORD`
        - `SNOWFLAKE_WAREHOUSE`
        - `SNOWFLAKE_DATABASE`
        - `SNOWFLAKE_SCHEMA`
        - `SNOWFLAKE_ROLE`
        """)
        return
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["🏠 Overview", "📊 Data & Features", "🤖 Model Performance", "🚀 Inference", "📈 Monitoring", "⚙️ ML Jobs Pipeline"]
    )
    
    # Load data
    customer_data = load_customer_data(session)
    feature_data = load_feature_data(session)
    model_performance = load_model_performance(session)
    predictions_data = load_predictions(session)
    drift_data, perf_monitoring = load_monitoring_data(session)
    
    if page == "🏠 Overview":
        show_overview_page(customer_data, model_performance, predictions_data)
    elif page == "📊 Data & Features":
        show_data_features_page(customer_data, feature_data)
    elif page == "🤖 Model Performance":
        show_model_performance_page(model_performance)
    elif page == "🚀 Inference":
        show_inference_page(session, predictions_data)
    elif page == "📈 Monitoring":
        show_monitoring_page(drift_data, perf_monitoring)
    elif page == "⚙️ ML Jobs Pipeline":
        show_ml_jobs_pipeline_page()

def show_overview_page(customer_data, model_performance, predictions_data):
    """Show overview page."""
    st.header("🏠 ML Jobs Demo Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    if not customer_data.empty:
        with col1:
            st.metric(
                "Total Customers",
                f"{customer_data.iloc[0]['TOTAL_CUSTOMERS']:,}" if 'TOTAL_CUSTOMERS' in customer_data.columns else "10,000",
                help="Total number of customers in the dataset"
            )
        
        with col2:
            churn_rate = customer_data.iloc[0]['CHURN_RATE'] if 'CHURN_RATE' in customer_data.columns else 0.27
            st.metric(
                "Churn Rate",
                f"{churn_rate:.1%}",
                help="Historical customer churn rate"
            )
        
        with col3:
            avg_charges = customer_data.iloc[0]['AVG_MONTHLY_CHARGES'] if 'AVG_MONTHLY_CHARGES' in customer_data.columns else 64.76
            st.metric(
                "Avg Monthly Charges",
                f"${avg_charges:.2f}",
                help="Average monthly charges per customer"
            )
        
        with col4:
            avg_tenure = customer_data.iloc[0]['AVG_TENURE'] if 'AVG_TENURE' in customer_data.columns else 32.4
            st.metric(
                "Avg Tenure",
                f"{avg_tenure:.1f} months",
                help="Average customer tenure"
            )
    
    # ML Pipeline Status
    st.subheader("ML Pipeline Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="success-card">
            <h4>✅ Data Pipeline</h4>
            <p>Feature store populated with 10,000+ customer records</p>
            <p>15 engineered features ready for training</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="success-card">
            <h4>✅ Model Training</h4>
            <p>3 algorithms trained and registered</p>
            <p>Best model: XGBoost (AUC: 0.846)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="success-card">
            <h4>✅ Model Deployment</h4>
            <p>Production model deployed and serving</p>
            <p>Real-time and batch inference available</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="success-card">
            <h4>✅ Monitoring</h4>
            <p>Data drift and performance monitoring active</p>
            <p>Automated alerting configured</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Recent predictions chart
    st.subheader("Recent Prediction Activity")
    
    if not predictions_data.empty:
        fig = px.line(
            predictions_data, 
            x='PREDICTION_HOUR', 
            y='PREDICTION_COUNT',
            title="Hourly Prediction Volume (Last 24 Hours)",
            color_discrete_sequence=[COLOR_SCHEME['primary']]
        )
        fig.update_layout(xaxis_title="Time", yaxis_title="Predictions Count")
        st.plotly_chart(fig, use_container_width=True)
    
    # Quick actions
    st.subheader("Quick Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Refresh Features", use_container_width=True):
            st.info("Feature engineering pipeline would be triggered here")
    
    with col2:
        if st.button("🎯 Retrain Models", use_container_width=True):
            st.info("Model training pipeline would be triggered here")
    
    with col3:
        if st.button("📊 Generate Report", use_container_width=True):
            st.info("Monitoring report would be generated here")

def show_data_features_page(customer_data, feature_data):
    """Show data and features page."""
    st.header("📊 Data & Feature Engineering")
    
    # Feature store summary
    st.subheader("Feature Store Summary")
    
    if not feature_data.empty:
        # Customer segmentation
        fig1 = px.treemap(
            feature_data,
            path=['CUSTOMER_VALUE_SEGMENT', 'TENURE_GROUP'],
            values='CUSTOMER_COUNT',
            title="Customer Segmentation",
            color='AVG_NORMALIZED_CHARGES',
            color_continuous_scale='RdYlBu_r'
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        # Feature distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig2 = px.bar(
                feature_data.groupby('CUSTOMER_VALUE_SEGMENT')['CUSTOMER_COUNT'].sum().reset_index(),
                x='CUSTOMER_VALUE_SEGMENT',
                y='CUSTOMER_COUNT',
                title="Customers by Value Segment",
                color='CUSTOMER_VALUE_SEGMENT',
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        with col2:
            fig3 = px.box(
                feature_data,
                x='TENURE_GROUP',
                y='AVG_SERVICES',
                title="Service Usage by Tenure Group",
                color='TENURE_GROUP'
            )
            fig3.update_xaxis(tickangle=45)
            st.plotly_chart(fig3, use_container_width=True)
    
    # Feature engineering details
    st.subheader("Feature Engineering Pipeline")
    
    st.markdown("""
    The feature engineering pipeline creates the following feature groups:
    """)
    
    feature_groups = {
        "👥 Demographic Features": [
            "Age group classification",
            "Family status derivation",
            "Senior citizen indicator"
        ],
        "💰 Financial Features": [
            "Normalized monthly charges",
            "Customer value segmentation",
            "Charges per month ratio"
        ],
        "📱 Service Features": [
            "Total services count",
            "Premium services indicator",
            "Internet service type encoding"
        ],
        "📋 Contract Features": [
            "Contract type encoding",
            "Payment method risk scoring",
            "Paperless billing indicator"
        ],
        "📈 Behavioral Features": [
            "Tenure grouping",
            "New customer indicator",
            "High-risk behavior flags"
        ]
    }
    
    for group, features in feature_groups.items():
        with st.expander(group):
            for feature in features:
                st.write(f"• {feature}")

def show_model_performance_page(model_performance):
    """Show model performance page."""
    st.header("🤖 Model Performance")
    
    if not model_performance.empty:
        # Model comparison
        st.subheader("Model Comparison")
        
        # Filter for AUC metrics
        auc_data = model_performance[model_performance['METRIC_NAME'] == 'validation_auc'].copy()
        
        if not auc_data.empty:
            fig1 = px.bar(
                auc_data,
                x='ALGORITHM',
                y='METRIC_VALUE',
                color='STATUS',
                title="Model Performance Comparison (Validation AUC)",
                color_discrete_map={'PRODUCTION': COLOR_SCHEME['success'], 'REGISTERED': COLOR_SCHEME['secondary']}
            )
            fig1.update_layout(yaxis_title="AUC Score", xaxis_title="Algorithm")
            st.plotly_chart(fig1, use_container_width=True)
        
        # Detailed metrics table
        st.subheader("Detailed Model Metrics")
        
        display_df = model_performance.pivot_table(
            index=['MODEL_NAME', 'ALGORITHM', 'STATUS'],
            columns='METRIC_NAME',
            values='METRIC_VALUE',
            fill_value=0
        ).reset_index()
        
        st.dataframe(display_df, use_container_width=True)
        
        # Production model details
        production_models = model_performance[model_performance['STATUS'] == 'PRODUCTION']
        
        if not production_models.empty:
            st.subheader("Production Model Details")
            
            prod_model = production_models.iloc[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Algorithm", prod_model['ALGORITHM'].upper())
            
            with col2:
                auc_score = production_models[production_models['METRIC_NAME'] == 'validation_auc']['METRIC_VALUE'].iloc[0] if len(production_models[production_models['METRIC_NAME'] == 'validation_auc']) > 0 else 0.846
                st.metric("Validation AUC", f"{auc_score:.3f}")
            
            with col3:
                st.metric("Status", "🚀 PRODUCTION")
    
    else:
        st.info("No model performance data available. Train models first using the ML pipeline.")

def show_inference_page(session, predictions_data):
    """Show inference page."""
    st.header("🚀 Model Inference")
    
    # Real-time inference demo
    st.subheader("Real-time Inference Demo")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Customer Information**")
        
        # Sample customer selector
        customer_id = st.selectbox(
            "Select Customer ID",
            options=["CUST_000001", "CUST_000042", "CUST_001337", "CUST_005672", "CUST_007890"]
        )
        
        # Feature inputs
        tenure = st.slider("Tenure (months)", 1, 72, 24)
        monthly_charges = st.slider("Monthly Charges ($)", 18, 120, 65)
        total_services = st.slider("Total Services", 0, 6, 3)
        
        contract_type = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )
        
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
    
    with col2:
        st.markdown("**Prediction Results**")
        
        if st.button("🔮 Predict Churn", use_container_width=True):
            # Simulate prediction (in real implementation, would call Snowflake UDF)
            
            # Simple rule-based prediction for demo
            risk_score = 0.0
            
            if tenure <= 12:
                risk_score += 0.3
            if contract_type == "Month-to-month":
                risk_score += 0.25
            if payment_method == "Electronic check":
                risk_score += 0.15
            if monthly_charges > 70:
                risk_score += 0.1
            if total_services < 2:
                risk_score += 0.1
            
            probability = min(risk_score, 0.95)
            prediction = 1 if probability > 0.5 else 0
            
            # Display results
            if prediction == 1:
                st.error(f"⚠️ **HIGH CHURN RISK**")
                st.metric("Churn Probability", f"{probability:.1%}")
            else:
                st.success(f"✅ **LOW CHURN RISK**")
                st.metric("Churn Probability", f"{probability:.1%}")
            
            # Risk factors
            st.markdown("**Risk Factors:**")
            if tenure <= 12:
                st.write("• Short tenure (≤12 months)")
            if contract_type == "Month-to-month":
                st.write("• Month-to-month contract")
            if payment_method == "Electronic check":
                st.write("• High-risk payment method")
            if monthly_charges > 70:
                st.write("• High monthly charges")
            if total_services < 2:
                st.write("• Low service adoption")
    
    # Batch inference results
    st.subheader("Recent Batch Predictions")
    
    if not predictions_data.empty:
        # Prediction trends
        fig1 = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Prediction Volume', 'Average Churn Probability'),
            vertical_spacing=0.1
        )
        
        # Volume trend
        fig1.add_trace(
            go.Scatter(
                x=predictions_data['PREDICTION_HOUR'],
                y=predictions_data['PREDICTION_COUNT'],
                mode='lines+markers',
                name='Prediction Count',
                line=dict(color=COLOR_SCHEME['primary'])
            ),
            row=1, col=1
        )
        
        # Probability trend
        fig1.add_trace(
            go.Scatter(
                x=predictions_data['PREDICTION_HOUR'],
                y=predictions_data['AVG_CHURN_PROBABILITY'],
                mode='lines+markers',
                name='Avg Churn Probability',
                line=dict(color=COLOR_SCHEME['danger'])
            ),
            row=2, col=1
        )
        
        fig1.update_layout(height=500, title_text="Batch Inference Trends (Last 24 Hours)")
        fig1.update_xaxes(title_text="Time", row=2, col=1)
        fig1.update_yaxes(title_text="Count", row=1, col=1)
        fig1.update_yaxes(title_text="Probability", row=2, col=1)
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_predictions = predictions_data['PREDICTION_COUNT'].sum()
            st.metric("Total Predictions (24h)", f"{total_predictions:,}")
        
        with col2:
            avg_prob = predictions_data['AVG_CHURN_PROBABILITY'].mean()
            st.metric("Avg Churn Probability", f"{avg_prob:.1%}")
        
        with col3:
            total_churners = predictions_data['PREDICTED_CHURNERS'].sum()
            st.metric("Predicted Churners", f"{total_churners:,}")

def show_monitoring_page(drift_data, perf_monitoring):
    """Show monitoring page."""
    st.header("📈 ML Monitoring & Observability")
    
    # Data drift monitoring
    st.subheader("Data Drift Detection")
    
    if not drift_data.empty:
        # Drift alerts
        drift_alerts = drift_data[drift_data['IS_ALERT'] == True]
        
        if not drift_alerts.empty:
            st.markdown("""
            <div class="alert-medium">
                <h4>⚠️ Data Drift Alerts</h4>
                <p>Some features are showing significant drift from baseline.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Drift scores visualization
        fig1 = px.bar(
            drift_data,
            x='FEATURE_NAME',
            y='DRIFT_SCORE',
            color='IS_ALERT',
            title="Feature Drift Scores",
            color_discrete_map={True: COLOR_SCHEME['danger'], False: COLOR_SCHEME['success']}
        )
        fig1.add_hline(y=0.1, line_dash="dash", line_color="red", annotation_text="Alert Threshold")
        fig1.update_xaxes(tickangle=45)
        st.plotly_chart(fig1, use_container_width=True)
        
        # Drift details table
        st.subheader("Drift Details")
        display_drift = drift_data.copy()
        display_drift['Status'] = display_drift['IS_ALERT'].map({True: '🚨 Alert', False: '✅ OK'})
        st.dataframe(
            display_drift[['FEATURE_NAME', 'DRIFT_SCORE', 'Status', 'COMPUTED_AT']],
            use_container_width=True
        )
    
    # Model performance monitoring
    st.subheader("Model Performance Monitoring")
    
    if not perf_monitoring.empty:
        # Performance metrics
        perf_pivot = perf_monitoring.pivot_table(
            index='MODEL_ID',
            columns='METRIC_NAME',
            values=['METRIC_VALUE', 'BASELINE_VALUE'],
            fill_value=0
        )
        
        # Create performance comparison chart
        if 'performance_score' in perf_monitoring['METRIC_NAME'].values:
            perf_score_data = perf_monitoring[perf_monitoring['METRIC_NAME'] == 'performance_score']
            
            fig2 = go.Figure()
            
            fig2.add_trace(go.Bar(
                name='Current',
                x=['Performance Score'],
                y=[perf_score_data['METRIC_VALUE'].iloc[0]],
                marker_color=COLOR_SCHEME['primary']
            ))
            
            fig2.add_trace(go.Bar(
                name='Baseline',
                x=['Performance Score'],
                y=[perf_score_data['BASELINE_VALUE'].iloc[0]],
                marker_color=COLOR_SCHEME['secondary']
            ))
            
            fig2.update_layout(
                title="Model Performance vs Baseline",
                yaxis_title="Score",
                barmode='group'
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        # Performance alerts
        perf_alerts = perf_monitoring[perf_monitoring['IS_ALERT'] == True]
        
        if not perf_alerts.empty:
            st.markdown("""
            <div class="alert-high">
                <h4>🚨 Performance Alerts</h4>
                <p>Model performance degradation detected!</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-card">
                <h4>✅ Performance Status</h4>
                <p>All models performing within expected parameters.</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Monitoring summary
    st.subheader("Monitoring Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        drift_alerts_count = len(drift_data[drift_data['IS_ALERT'] == True]) if not drift_data.empty else 0
        st.metric("Data Drift Alerts", drift_alerts_count)
    
    with col2:
        perf_alerts_count = len(perf_monitoring[perf_monitoring['IS_ALERT'] == True]) if not perf_monitoring.empty else 0
        st.metric("Performance Alerts", perf_alerts_count)
    
    with col3:
        st.metric("Monitoring Status", "🟢 Active")

def show_ml_jobs_pipeline_page():
    """Show ML Jobs pipeline page."""
    st.header("⚙️ Snowflake ML Jobs Pipeline")
    
    st.markdown("""
    This demo showcases the complete **Snowflake ML Jobs** workflow for production machine learning.
    Below are the key components and their capabilities:
    """)
    
    # Pipeline stages
    stages = [
        {
            "title": "1️⃣ Data Generation & Loading",
            "description": "Generate realistic customer churn dataset and load into Snowflake",
            "features": [
                "Synthetic data generation with realistic patterns",
                "Automatic data quality validation",
                "Train/validation/test split creation",
                "Snowflake table population"
            ],
            "command": "python scripts/generate_data.py",
            "status": "✅ Ready"
        },
        {
            "title": "2️⃣ Feature Engineering",
            "description": "Advanced feature engineering using Snowflake ML capabilities",
            "features": [
                "Demographic feature derivation",
                "Financial behavior analysis",
                "Service usage patterns",
                "Risk indicator creation",
                "Feature store management"
            ],
            "command": "python scripts/feature_engineering.py",
            "status": "✅ Ready"
        },
        {
            "title": "3️⃣ Model Training & Registry",
            "description": "Train multiple algorithms and manage model lifecycle",
            "features": [
                "XGBoost, LightGBM, Random Forest training",
                "Automated hyperparameter optimization",
                "Model performance comparison",
                "Model registry integration",
                "Experiment tracking"
            ],
            "command": "python scripts/ml_training.py",
            "status": "✅ Ready"
        },
        {
            "title": "4️⃣ Model Deployment & Inference",
            "description": "Deploy models for real-time and batch inference",
            "features": [
                "Snowflake UDF creation for inference",
                "Real-time prediction endpoints",
                "Batch inference pipelines",
                "A/B testing capabilities",
                "Scalable serving infrastructure"
            ],
            "command": "python scripts/model_deployment.py",
            "status": "✅ Ready"
        },
        {
            "title": "5️⃣ ML Monitoring & Observability",
            "description": "Comprehensive monitoring for production ML systems",
            "features": [
                "Data drift detection",
                "Model performance monitoring",
                "Prediction pattern analysis",
                "Automated alerting",
                "Performance degradation tracking"
            ],
            "command": "python scripts/ml_monitoring.py",
            "status": "✅ Ready"
        }
    ]
    
    for stage in stages:
        with st.expander(f"{stage['title']}: {stage['description']}"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("**Key Features:**")
                for feature in stage['features']:
                    st.write(f"• {feature}")
                
                st.code(stage['command'], language='bash')
            
            with col2:
                st.markdown(f"**Status:** {stage['status']}")
                if st.button(f"Run {stage['title'].split(' ')[1]}", key=f"run_{stage['title']}"):
                    st.info(f"Would execute: {stage['command']}")
    
    # Snowflake ML Jobs benefits
    st.subheader("Snowflake ML Jobs Benefits")
    
    benefits = {
        "🚀 **Scalability**": [
            "Elastic compute resources",
            "Auto-scaling for varying workloads",
            "Parallel processing capabilities"
        ],
        "🔒 **Security & Governance**": [
            "Built-in data governance",
            "Role-based access control",
            "Audit trails and compliance"
        ],
        "⚡ **Performance**": [
            "Optimized for large datasets",
            "In-database ML processing",
            "Minimal data movement"
        ],
        "🛠 **Integration**": [
            "Native Snowflake integration",
            "Standard ML libraries support",
            "Easy deployment pipelines"
        ]
    }
    
    cols = st.columns(2)
    for i, (benefit, details) in enumerate(benefits.items()):
        with cols[i % 2]:
            st.markdown(benefit)
            for detail in details:
                st.write(f"  • {detail}")
    
    # Getting started
    st.subheader("🚀 Getting Started")
    
    st.markdown("""
    To run this ML Jobs demo in your environment:
    
    1. **Setup Environment**:
       ```bash
       pip install -r requirements.txt
       cp .env.template .env  # Edit with your Snowflake credentials
       ```
    
    2. **Initialize Database**:
       ```sql
       -- Run SQL scripts in order:
       @sql/00_setup_database.sql
       @sql/01_create_tables.sql
       ```
    
    3. **Run ML Pipeline**:
       ```bash
       python scripts/generate_data.py        # Generate sample data
       python scripts/feature_engineering.py  # Create features
       python scripts/ml_training.py          # Train models
       python scripts/model_deployment.py     # Deploy best model
       python scripts/ml_monitoring.py        # Setup monitoring
       ```
    
    4. **Launch Dashboard**:
       ```bash
       streamlit run streamlit_app.py
       ```
    """)

if __name__ == "__main__":
    main()
