"""
Configuration module for Snowflake ML Jobs Demo
"""
import os
from dotenv import load_dotenv
from typing import Dict, Any

# Load environment variables
load_dotenv()

# Snowflake configuration
SNOWFLAKE_CONFIG = {
    'account': os.getenv('SNOWFLAKE_ACCOUNT'),
    'user': os.getenv('SNOWFLAKE_USER'),
    'password': os.getenv('SNOWFLAKE_PASSWORD'),
    'warehouse': os.getenv('SNOWFLAKE_WAREHOUSE', 'COMPUTE_WH'),
    'database': os.getenv('SNOWFLAKE_DATABASE', 'ML_JOBS_DEMO'),
    'schema': os.getenv('SNOWFLAKE_SCHEMA', 'PUBLIC'),
    'role': os.getenv('SNOWFLAKE_ROLE')
}

# ML Jobs configuration
ML_CONFIG = {
    'feature_store_schema': 'FEATURE_STORE',
    'model_registry_schema': 'MODEL_REGISTRY',
    'compute_pool': os.getenv('SNOWFLAKE_COMPUTE_POOL', 'ML_POOL'),
    'job_warehouse': os.getenv('ML_JOB_WAREHOUSE', 'ML_WH'),
    'feature_view_refresh_interval': '1 HOUR',
    'model_monitoring_frequency': 'DAILY'
}

# Application settings
APP_CONFIG = {
    'title': 'Snowflake ML Jobs Demo: Customer Churn Prediction',
    'page_icon': '🚀',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
    'theme': 'light'
}

# Model configuration
MODEL_CONFIG = {
    'target_column': 'CHURN',
    'feature_columns': [
        'TENURE', 'MONTHLY_CHARGES', 'TOTAL_CHARGES', 'CONTRACT_LENGTH',
        'PAYMENT_METHOD', 'INTERNET_SERVICE', 'STREAMING_TV', 'STREAMING_MOVIES',
        'TECH_SUPPORT', 'DEVICE_PROTECTION', 'ONLINE_BACKUP', 'ONLINE_SECURITY',
        'PAPERLESS_BILLING', 'SENIOR_CITIZEN', 'PARTNER', 'DEPENDENTS',
        'PHONE_SERVICE', 'MULTIPLE_LINES'
    ],
    'algorithms': {
        'xgboost': {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8
        },
        'lightgbm': {
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5
        },
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 2,
            'min_samples_leaf': 1
        }
    },
    'evaluation_metrics': ['accuracy', 'precision', 'recall', 'f1', 'auc'],
    'cross_validation_folds': 5
}

# Data generation settings
DATA_CONFIG = {
    'n_customers': 10000,
    'churn_rate': 0.27,
    'seed': 42,
    'train_split': 0.7,
    'validation_split': 0.15,
    'test_split': 0.15
}

# Feature engineering settings
FEATURE_CONFIG = {
    'numerical_features': ['TENURE', 'MONTHLY_CHARGES', 'TOTAL_CHARGES'],
    'categorical_features': [
        'CONTRACT_LENGTH', 'PAYMENT_METHOD', 'INTERNET_SERVICE',
        'STREAMING_TV', 'STREAMING_MOVIES', 'TECH_SUPPORT',
        'DEVICE_PROTECTION', 'ONLINE_BACKUP', 'ONLINE_SECURITY'
    ],
    'binary_features': [
        'PAPERLESS_BILLING', 'SENIOR_CITIZEN', 'PARTNER', 'DEPENDENTS',
        'PHONE_SERVICE', 'MULTIPLE_LINES'
    ],
    'derived_features': [
        'CHARGES_PER_MONTH_RATIO',
        'TOTAL_SERVICES_COUNT',
        'PREMIUM_SERVICES_COUNT',
        'CUSTOMER_VALUE_SEGMENT'
    ]
}

# Monitoring thresholds
MONITORING_CONFIG = {
    'data_drift_threshold': 0.1,
    'model_performance_threshold': 0.8,
    'prediction_volume_threshold': 1000,
    'alert_channels': ['email', 'slack'],
    'monitoring_frequency': 'HOURLY'
}

# Color scheme for visualizations
COLOR_SCHEME = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'success': '#2ca02c',
    'warning': '#ff8c00',
    'danger': '#d62728',
    'info': '#17a2b8',
    'churn': '#d62728',
    'no_churn': '#2ca02c'
}

def validate_config() -> bool:
    """Validate that all required configuration values are present."""
    required_snowflake_keys = ['account', 'user', 'password']
    
    for key in required_snowflake_keys:
        if not SNOWFLAKE_CONFIG.get(key):
            print(f"Missing required Snowflake configuration: {key}")
            return False
    
    return True

def get_snowflake_connection_params() -> Dict[str, Any]:
    """Get Snowflake connection parameters."""
    return {
        'account': SNOWFLAKE_CONFIG['account'],
        'user': SNOWFLAKE_CONFIG['user'],
        'password': SNOWFLAKE_CONFIG['password'],
        'warehouse': SNOWFLAKE_CONFIG['warehouse'],
        'database': SNOWFLAKE_CONFIG['database'],
        'schema': SNOWFLAKE_CONFIG['schema'],
        'role': SNOWFLAKE_CONFIG['role']
    }
