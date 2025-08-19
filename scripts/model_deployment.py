"""
Model Deployment and Inference Script for Snowflake ML Jobs Demo

This script demonstrates model deployment and real-time inference
using Snowflake ML Jobs for customer churn prediction.
"""

import pandas as pd
import numpy as np
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col, when, lit, current_timestamp
from snowflake.ml.registry import Registry
from snowflake.ml.utils.connection_params import SnowflakeLoginOptions
import sys
import os
from pathlib import Path
import click
from typing import Dict, List, Tuple, Any, Optional
import json
import time
from datetime import datetime, timedelta
import uuid

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SNOWFLAKE_CONFIG, ML_CONFIG, MODEL_CONFIG, 
    get_snowflake_connection_params, validate_config
)


class ModelDeploymentManager:
    """Manages model deployment and inference operations."""
    
    def __init__(self, session: Session):
        self.session = session
        self.registry = Registry(
            session=session,
            database_name=SNOWFLAKE_CONFIG['database'],
            schema_name=ML_CONFIG['model_registry_schema']
        )
        self.feature_columns = [
            'TOTAL_SERVICES_COUNT', 'PREMIUM_SERVICES_COUNT', 'MONTHLY_CHARGES_NORMALIZED',
            'TOTAL_CHARGES_NORMALIZED', 'CHARGES_PER_MONTH_RATIO', 'CONTRACT_TYPE_ENCODED',
            'PAYMENT_METHOD_ENCODED', 'IS_PAPERLESS', 'HIGH_RISK_PAYMENT', 'TENURE_MONTHS',
            'TENURE_YEARS', 'IS_NEW_CUSTOMER', 'HIGH_MONTHLY_CHARGES', 'LOW_TENURE', 'MONTHLY_CONTRACT'
        ]
        
    def get_production_model(self) -> Optional[Dict]:
        """Get the current production model."""
        print("Retrieving production model...")
        
        production_model_sql = """
        SELECT 
            MODEL_ID,
            MODEL_NAME,
            MODEL_VERSION,
            ALGORITHM,
            EXPERIMENT_ID,
            PERFORMANCE_METRICS,
            FEATURE_SCHEMA,
            PROMOTED_AT
        FROM MODEL_REGISTRY.MODEL_REGISTRY_MAIN
        WHERE STATUS = 'PRODUCTION'
        ORDER BY PROMOTED_AT DESC
        LIMIT 1
        """
        
        result = self.session.sql(production_model_sql).collect()
        
        if not result:
            print("  No production model found")
            return None
        
        model_info = result[0].as_dict()
        print(f"  Found production model: {model_info['MODEL_NAME']} ({model_info['MODEL_ID']})")
        print(f"  Algorithm: {model_info['ALGORITHM']}")
        print(f"  Promoted at: {model_info['PROMOTED_AT']}")
        
        return model_info
    
    def create_inference_function(self, model_info: Dict) -> str:
        """Create a Snowflake function for model inference."""
        print("Creating inference function...")
        
        function_name = f"PREDICT_CHURN_{model_info['ALGORITHM'].upper()}"
        
        # Create UDF for inference (simplified implementation)
        function_sql = f"""
        CREATE OR REPLACE FUNCTION {function_name}(
            TOTAL_SERVICES_COUNT FLOAT,
            PREMIUM_SERVICES_COUNT FLOAT,
            MONTHLY_CHARGES_NORMALIZED FLOAT,
            TOTAL_CHARGES_NORMALIZED FLOAT,
            CHARGES_PER_MONTH_RATIO FLOAT,
            CONTRACT_TYPE_ENCODED FLOAT,
            PAYMENT_METHOD_ENCODED FLOAT,
            IS_PAPERLESS FLOAT,
            HIGH_RISK_PAYMENT FLOAT,
            TENURE_MONTHS FLOAT,
            TENURE_YEARS FLOAT,
            IS_NEW_CUSTOMER FLOAT,
            HIGH_MONTHLY_CHARGES FLOAT,
            LOW_TENURE FLOAT,
            MONTHLY_CONTRACT FLOAT
        )
        RETURNS VARIANT
        LANGUAGE PYTHON
        RUNTIME_VERSION = '3.8'
        PACKAGES = ('scikit-learn', 'pandas', 'numpy')
        HANDLER = 'predict_churn'
        AS $$
import pandas as pd
import numpy as np
import json

def predict_churn(total_services, premium_services, monthly_norm, total_norm, 
                 charges_ratio, contract_encoded, payment_encoded, paperless,
                 high_risk_payment, tenure_months, tenure_years, new_customer,
                 high_charges, low_tenure, monthly_contract):
    
    # Simple rule-based prediction (in practice, would load actual model)
    # This is a simplified version for demonstration
    
    risk_score = 0.0
    
    # Tenure risk
    if new_customer > 0:
        risk_score += 0.3
    if low_tenure > 0:
        risk_score += 0.2
    
    # Contract risk
    if monthly_contract > 0:
        risk_score += 0.25
    
    # Payment risk
    if high_risk_payment > 0:
        risk_score += 0.15
    
    # Service risk
    if total_services < 2:
        risk_score += 0.1
    
    # Financial risk
    if high_charges > 0:
        risk_score += 0.1
    
    # Calculate probability
    probability = min(risk_score, 0.95)
    prediction = 1 if probability > 0.5 else 0
    
    return {{
        "prediction": prediction,
        "probability": round(probability, 4),
        "risk_factors": {{
            "tenure_risk": new_customer + low_tenure,
            "contract_risk": monthly_contract,
            "payment_risk": high_risk_payment,
            "service_risk": 1 if total_services < 2 else 0,
            "financial_risk": high_charges
        }},
        "model_id": "{model_info['MODEL_ID']}",
        "prediction_timestamp": str(pd.Timestamp.now())
    }}
$$
        """
        
        self.session.sql(function_sql).collect()
        print(f"  Inference function created: {function_name}")
        
        return function_name
    
    def create_inference_view(self, function_name: str) -> str:
        """Create a view for easy inference on customer data."""
        print("Creating inference view...")
        
        view_name = "CUSTOMER_CHURN_PREDICTIONS"
        
        view_sql = f"""
        CREATE OR REPLACE VIEW {view_name} AS
        SELECT 
            cf.CUSTOMER_ID,
            {function_name}(
                cf.TOTAL_SERVICES_COUNT,
                cf.PREMIUM_SERVICES_COUNT,
                cf.MONTHLY_CHARGES_NORMALIZED,
                cf.TOTAL_CHARGES_NORMALIZED,
                cf.CHARGES_PER_MONTH_RATIO,
                cf.CONTRACT_TYPE_ENCODED,
                cf.PAYMENT_METHOD_ENCODED,
                cf.IS_PAPERLESS,
                cf.HIGH_RISK_PAYMENT,
                cf.TENURE_MONTHS,
                cf.TENURE_YEARS,
                cf.IS_NEW_CUSTOMER,
                cf.HIGH_MONTHLY_CHARGES,
                cf.LOW_TENURE,
                cf.MONTHLY_CONTRACT
            ) AS PREDICTION_RESULT,
            cf.CUSTOMER_VALUE_SEGMENT,
            cf.TENURE_GROUP,
            CURRENT_TIMESTAMP() AS PREDICTION_TIMESTAMP
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        """
        
        self.session.sql(view_sql).collect()
        print(f"  Inference view created: {view_name}")
        
        return view_name
    
    def run_batch_inference(self, model_info: Dict) -> Dict:
        """Run batch inference on all customers."""
        print("Running batch inference...")
        
        batch_inference_sql = """
        SELECT 
            CUSTOMER_ID,
            PREDICTION_RESULT:prediction::INT AS CHURN_PREDICTION,
            PREDICTION_RESULT:probability::FLOAT AS CHURN_PROBABILITY,
            PREDICTION_RESULT:risk_factors AS RISK_FACTORS,
            CUSTOMER_VALUE_SEGMENT,
            TENURE_GROUP,
            PREDICTION_TIMESTAMP
        FROM CUSTOMER_CHURN_PREDICTIONS
        """
        
        predictions_df = self.session.sql(batch_inference_sql).to_pandas()
        
        # Store predictions in monitoring table
        for _, row in predictions_df.iterrows():
            prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
            
            insert_sql = """
            INSERT INTO MONITORING.MODEL_PREDICTIONS
            (PREDICTION_ID, MODEL_ID, CUSTOMER_ID, PREDICTION_VALUE, 
             PREDICTION_PROBABILITY, INPUT_FEATURES, MODEL_VERSION, SERVING_ENVIRONMENT)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            input_features = {
                "customer_value_segment": row['CUSTOMER_VALUE_SEGMENT'],
                "tenure_group": row['TENURE_GROUP']
            }
            
            self.session.sql(insert_sql).bind([
                prediction_id,
                model_info['MODEL_ID'],
                row['CUSTOMER_ID'],
                float(row['CHURN_PREDICTION']),
                float(row['CHURN_PROBABILITY']),
                json.dumps(input_features),
                model_info['MODEL_VERSION'],
                'BATCH'
            ]).collect()
        
        # Calculate batch statistics
        stats = {
            'total_predictions': len(predictions_df),
            'predicted_churners': len(predictions_df[predictions_df['CHURN_PREDICTION'] == 1]),
            'churn_rate': predictions_df['CHURN_PREDICTION'].mean(),
            'avg_churn_probability': predictions_df['CHURN_PROBABILITY'].mean(),
            'high_risk_customers': len(predictions_df[predictions_df['CHURN_PROBABILITY'] > 0.7])
        }
        
        print(f"  Batch inference completed:")
        print(f"    Total predictions: {stats['total_predictions']:,}")
        print(f"    Predicted churners: {stats['predicted_churners']:,}")
        print(f"    Predicted churn rate: {stats['churn_rate']:.2%}")
        print(f"    High-risk customers (>70% prob): {stats['high_risk_customers']:,}")
        
        return stats
    
    def create_real_time_inference_endpoint(self, model_info: Dict) -> str:
        """Create a stored procedure for real-time inference."""
        print("Creating real-time inference endpoint...")
        
        procedure_name = "PREDICT_CUSTOMER_CHURN"
        
        procedure_sql = f"""
        CREATE OR REPLACE PROCEDURE {procedure_name}(CUSTOMER_ID_INPUT VARCHAR)
        RETURNS VARIANT
        LANGUAGE PYTHON
        RUNTIME_VERSION = '3.8'
        PACKAGES = ('snowflake-snowpark-python')
        HANDLER = 'predict_customer'
        AS $$
def predict_customer(session, customer_id):
    # Get customer features
    feature_query = f'''
    SELECT * FROM FEATURE_STORE.CUSTOMER_FEATURES 
    WHERE CUSTOMER_ID = '{customer_id}'
    '''
    
    features = session.sql(feature_query).collect()
    
    if not features:
        return {{"error": "Customer not found"}}
    
    customer_data = features[0].as_dict()
    
    # Call inference function
    inference_query = f'''
    SELECT PREDICT_CHURN_{model_info['ALGORITHM'].upper()}(
        {customer_data['TOTAL_SERVICES_COUNT']},
        {customer_data['PREMIUM_SERVICES_COUNT']},
        {customer_data['MONTHLY_CHARGES_NORMALIZED']},
        {customer_data['TOTAL_CHARGES_NORMALIZED']},
        {customer_data['CHARGES_PER_MONTH_RATIO']},
        {customer_data['CONTRACT_TYPE_ENCODED']},
        {customer_data['PAYMENT_METHOD_ENCODED']},
        {customer_data['IS_PAPERLESS']},
        {customer_data['HIGH_RISK_PAYMENT']},
        {customer_data['TENURE_MONTHS']},
        {customer_data['TENURE_YEARS']},
        {customer_data['IS_NEW_CUSTOMER']},
        {customer_data['HIGH_MONTHLY_CHARGES']},
        {customer_data['LOW_TENURE']},
        {customer_data['MONTHLY_CONTRACT']}
    ) AS PREDICTION
    '''
    
    result = session.sql(inference_query).collect()
    prediction = result[0]['PREDICTION']
    
    return {{
        "customer_id": customer_id,
        "prediction": prediction,
        "model_id": "{model_info['MODEL_ID']}",
        "inference_type": "real_time"
    }}
$$
        """
        
        self.session.sql(procedure_sql).collect()
        print(f"  Real-time inference endpoint created: {procedure_name}")
        
        return procedure_name
    
    def test_real_time_inference(self, procedure_name: str, sample_customer_ids: List[str]) -> List[Dict]:
        """Test real-time inference with sample customers."""
        print("Testing real-time inference...")
        
        results = []
        
        for customer_id in sample_customer_ids[:3]:  # Test with first 3 customers
            try:
                test_sql = f"CALL {procedure_name}('{customer_id}')"
                result = self.session.sql(test_sql).collect()
                
                if result:
                    prediction_result = result[0][0]  # Get the returned variant
                    results.append({
                        'customer_id': customer_id,
                        'prediction': prediction_result,
                        'status': 'success'
                    })
                    print(f"  ✓ {customer_id}: {prediction_result}")
                
            except Exception as e:
                results.append({
                    'customer_id': customer_id,
                    'error': str(e),
                    'status': 'error'
                })
                print(f"  ✗ {customer_id}: Error - {str(e)}")
        
        return results
    
    def create_monitoring_alerts(self, model_info: Dict) -> None:
        """Create monitoring and alerting for the deployed model."""
        print("Setting up model monitoring...")
        
        # Create alert for high churn rate
        alert_sql = """
        CREATE OR REPLACE TASK CHURN_RATE_MONITOR
        WAREHOUSE = ML_WH
        SCHEDULE = 'USING CRON 0 */4 * * * UTC'  -- Every 4 hours
        AS
        INSERT INTO MONITORING.MODEL_PERFORMANCE_MONITORING
        (MONITORING_ID, MODEL_ID, METRIC_NAME, METRIC_VALUE, BASELINE_VALUE,
         PERFORMANCE_DEGRADATION, MONITORING_PERIOD_START, MONITORING_PERIOD_END,
         IS_ALERT, ALERT_THRESHOLD)
        SELECT 
            'monitor_' || UUID_STRING() AS MONITORING_ID,
            ? AS MODEL_ID,
            'predicted_churn_rate' AS METRIC_NAME,
            AVG(PREDICTION_VALUE) AS METRIC_VALUE,
            0.27 AS BASELINE_VALUE,  -- Expected churn rate
            ABS(AVG(PREDICTION_VALUE) - 0.27) AS PERFORMANCE_DEGRADATION,
            CURRENT_TIMESTAMP() - INTERVAL '4 HOURS' AS MONITORING_PERIOD_START,
            CURRENT_TIMESTAMP() AS MONITORING_PERIOD_END,
            CASE WHEN ABS(AVG(PREDICTION_VALUE) - 0.27) > 0.05 THEN TRUE ELSE FALSE END AS IS_ALERT,
            0.05 AS ALERT_THRESHOLD
        FROM MONITORING.MODEL_PREDICTIONS
        WHERE PREDICTION_TIMESTAMP >= CURRENT_TIMESTAMP() - INTERVAL '4 HOURS'
        AND MODEL_ID = ?
        """
        
        self.session.sql(alert_sql).bind([
            model_info['MODEL_ID'], 
            model_info['MODEL_ID']
        ]).collect()
        
        print("  ✓ Monitoring task created: CHURN_RATE_MONITOR")
        
        # Create data drift monitoring
        drift_monitoring_sql = """
        CREATE OR REPLACE VIEW MONITORING.FEATURE_DRIFT_SUMMARY AS
        SELECT 
            'monthly_charges_normalized' AS FEATURE_NAME,
            CURRENT_DATE() AS MONITORING_DATE,
            AVG(cf.MONTHLY_CHARGES_NORMALIZED) AS CURRENT_MEAN,
            0.5 AS BASELINE_MEAN,
            ABS(AVG(cf.MONTHLY_CHARGES_NORMALIZED) - 0.5) AS DRIFT_SCORE,
            CASE WHEN ABS(AVG(cf.MONTHLY_CHARGES_NORMALIZED) - 0.5) > 0.1 THEN TRUE ELSE FALSE END AS IS_DRIFT_ALERT
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        WHERE cf.FEATURE_TIMESTAMP >= CURRENT_DATE() - 7
        
        UNION ALL
        
        SELECT 
            'total_services_count' AS FEATURE_NAME,
            CURRENT_DATE() AS MONITORING_DATE,
            AVG(cf.TOTAL_SERVICES_COUNT) AS CURRENT_MEAN,
            2.5 AS BASELINE_MEAN,
            ABS(AVG(cf.TOTAL_SERVICES_COUNT) - 2.5) AS DRIFT_SCORE,
            CASE WHEN ABS(AVG(cf.TOTAL_SERVICES_COUNT) - 2.5) > 0.5 THEN TRUE ELSE FALSE END AS IS_DRIFT_ALERT
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        WHERE cf.FEATURE_TIMESTAMP >= CURRENT_DATE() - 7
        """
        
        self.session.sql(drift_monitoring_sql).collect()
        print("  ✓ Data drift monitoring view created")
    
    def deploy_model(self) -> Dict:
        """Deploy the production model and set up inference infrastructure."""
        print("=== Starting Model Deployment ===")
        
        # Get production model
        model_info = self.get_production_model()
        if not model_info:
            raise ValueError("No production model found. Please train and promote a model first.")
        
        # Create inference function
        function_name = self.create_inference_function(model_info)
        
        # Create inference view
        view_name = self.create_inference_view(function_name)
        
        # Run batch inference
        batch_stats = self.run_batch_inference(model_info)
        
        # Create real-time endpoint
        procedure_name = self.create_real_time_inference_endpoint(model_info)
        
        # Test real-time inference
        sample_customers_sql = "SELECT CUSTOMER_ID FROM CUSTOMERS LIMIT 5"
        sample_customers = [row['CUSTOMER_ID'] for row in self.session.sql(sample_customers_sql).collect()]
        test_results = self.test_real_time_inference(procedure_name, sample_customers)
        
        # Set up monitoring
        self.create_monitoring_alerts(model_info)
        
        deployment_info = {
            'model_info': model_info,
            'inference_function': function_name,
            'inference_view': view_name,
            'batch_stats': batch_stats,
            'real_time_endpoint': procedure_name,
            'test_results': test_results,
            'deployment_timestamp': datetime.now().isoformat()
        }
        
        print("=== Model Deployment Completed Successfully ===")
        print(f"Model ID: {model_info['MODEL_ID']}")
        print(f"Inference Function: {function_name}")
        print(f"Real-time Endpoint: {procedure_name}")
        print(f"Batch Predictions: {batch_stats['total_predictions']:,} customers processed")
        
        return deployment_info


def create_snowflake_session() -> Session:
    """Create and return Snowflake session."""
    if not validate_config():
        raise ValueError("Invalid Snowflake configuration")
    
    connection_params = get_snowflake_connection_params()
    
    session = Session.builder.configs(connection_params).create()
    
    # Set context
    session.use_database(SNOWFLAKE_CONFIG['database'])
    session.use_schema(SNOWFLAKE_CONFIG['schema'])
    session.use_warehouse(SNOWFLAKE_CONFIG['warehouse'])
    
    return session


@click.command()
@click.option('--deploy-only', is_flag=True, 
              help='Only deploy existing production model')
@click.option('--test-inference', is_flag=True, 
              help='Test inference endpoints after deployment')
@click.option('--verbose', is_flag=True, 
              help='Enable verbose output')
def main(deploy_only: bool, test_inference: bool, verbose: bool):
    """Deploy ML model for customer churn prediction."""
    
    try:
        # Create Snowflake session
        session = create_snowflake_session()
        
        if verbose:
            print(f"Connected to Snowflake: {SNOWFLAKE_CONFIG['account']}")
            print(f"Using database: {SNOWFLAKE_CONFIG['database']}")
            print(f"Using warehouse: {SNOWFLAKE_CONFIG['warehouse']}")
        
        # Initialize deployment manager
        deployment_manager = ModelDeploymentManager(session)
        
        # Deploy model
        deployment_info = deployment_manager.deploy_model()
        
        if test_inference:
            print("\n=== Additional Inference Testing ===")
            # Additional testing could be added here
            pass
        
        session.close()
        print("\n✓ Model deployment completed successfully!")
        
        # Save deployment info for reference
        deployment_file = Path(__file__).parent.parent / 'data' / 'deployment_info.json'
        deployment_file.parent.mkdir(exist_ok=True)
        
        with open(deployment_file, 'w') as f:
            json.dump(deployment_info, f, indent=2, default=str)
        
        print(f"Deployment info saved to: {deployment_file}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
