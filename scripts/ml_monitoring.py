"""
ML Monitoring and Observability Script for Snowflake ML Jobs Demo

This script provides comprehensive monitoring for deployed ML models
including data drift detection, model performance tracking, and alerting.
"""

import pandas as pd
import numpy as np
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col, when, lit, current_timestamp, avg, stddev, count
from snowflake.snowpark.types import StructType, StructField, StringType, FloatType, BooleanType
import sys
import os
from pathlib import Path
import click
from typing import Dict, List, Tuple, Optional
import json
import time
from datetime import datetime, timedelta
import uuid
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SNOWFLAKE_CONFIG, ML_CONFIG, MONITORING_CONFIG,
    get_snowflake_connection_params, validate_config
)


class MLMonitoringSystem:
    """Comprehensive ML monitoring and observability system."""
    
    def __init__(self, session: Session):
        self.session = session
        self.drift_threshold = MONITORING_CONFIG['data_drift_threshold']
        self.performance_threshold = MONITORING_CONFIG['model_performance_threshold']
        
    def calculate_data_drift(self, baseline_period_days: int = 30, 
                           comparison_period_days: int = 7) -> Dict:
        """Calculate data drift metrics for key features."""
        print("Calculating data drift metrics...")
        
        baseline_end = datetime.now() - timedelta(days=comparison_period_days)
        baseline_start = baseline_end - timedelta(days=baseline_period_days)
        comparison_start = datetime.now() - timedelta(days=comparison_period_days)
        
        drift_results = {}
        
        # Key features to monitor for drift
        features_to_monitor = [
            'MONTHLY_CHARGES_NORMALIZED',
            'TOTAL_SERVICES_COUNT',
            'TENURE_MONTHS',
            'CONTRACT_TYPE_ENCODED',
            'PAYMENT_METHOD_ENCODED'
        ]
        
        for feature in features_to_monitor:
            # Get baseline statistics
            baseline_sql = f"""
            SELECT 
                AVG({feature}) AS mean_value,
                STDDEV({feature}) AS std_value,
                COUNT(*) AS sample_size
            FROM FEATURE_STORE.CUSTOMER_FEATURES
            WHERE FEATURE_TIMESTAMP BETWEEN '{baseline_start}' AND '{baseline_end}'
            """
            
            baseline_stats = self.session.sql(baseline_sql).collect()
            
            if not baseline_stats or baseline_stats[0]['SAMPLE_SIZE'] == 0:
                print(f"  Warning: No baseline data for {feature}")
                continue
                
            baseline_mean = baseline_stats[0]['MEAN_VALUE'] or 0
            baseline_std = baseline_stats[0]['STD_VALUE'] or 0
            
            # Get comparison statistics
            comparison_sql = f"""
            SELECT 
                AVG({feature}) AS mean_value,
                STDDEV({feature}) AS std_value,
                COUNT(*) AS sample_size
            FROM FEATURE_STORE.CUSTOMER_FEATURES
            WHERE FEATURE_TIMESTAMP >= '{comparison_start}'
            """
            
            comparison_stats = self.session.sql(comparison_sql).collect()
            
            if not comparison_stats or comparison_stats[0]['SAMPLE_SIZE'] == 0:
                print(f"  Warning: No comparison data for {feature}")
                continue
                
            comparison_mean = comparison_stats[0]['MEAN_VALUE'] or 0
            comparison_std = comparison_stats[0]['STD_VALUE'] or 0
            
            # Calculate drift metrics
            mean_drift = abs(baseline_mean - comparison_mean)
            std_drift = abs(baseline_std - comparison_std)
            
            # Normalized drift score (using coefficient of variation)
            baseline_cv = baseline_std / (baseline_mean + 1e-10)
            comparison_cv = comparison_std / (comparison_mean + 1e-10)
            cv_drift = abs(baseline_cv - comparison_cv)
            
            # Overall drift score
            drift_score = min(mean_drift + cv_drift, 1.0)
            
            # Determine if alert should be triggered
            is_alert = drift_score > self.drift_threshold
            
            drift_results[feature] = {
                'baseline_mean': baseline_mean,
                'comparison_mean': comparison_mean,
                'baseline_std': baseline_std,
                'comparison_std': comparison_std,
                'mean_drift': mean_drift,
                'std_drift': std_drift,
                'drift_score': drift_score,
                'is_alert': is_alert,
                'baseline_period': f"{baseline_start} to {baseline_end}",
                'comparison_period': f"{comparison_start} to now"
            }
            
            # Store in monitoring table
            drift_metric_id = f"drift_{feature}_{uuid.uuid4().hex[:8]}"
            
            insert_drift_sql = """
            INSERT INTO MONITORING.DATA_DRIFT_METRICS
            (METRIC_ID, FEATURE_NAME, DRIFT_SCORE, DRIFT_TYPE, 
             REFERENCE_PERIOD_START, REFERENCE_PERIOD_END,
             COMPARISON_PERIOD_START, COMPARISON_PERIOD_END,
             ALERT_THRESHOLD, IS_ALERT)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            self.session.sql(insert_drift_sql).bind([
                drift_metric_id, feature, drift_score, 'STATISTICAL',
                baseline_start, baseline_end, comparison_start, datetime.now(),
                self.drift_threshold, is_alert
            ]).collect()
            
            status = "⚠️ ALERT" if is_alert else "✓ OK"
            print(f"  {feature}: {drift_score:.4f} {status}")
        
        return drift_results
    
    def monitor_model_performance(self, lookback_hours: int = 24) -> Dict:
        """Monitor model performance metrics."""
        print("Monitoring model performance...")
        
        performance_results = {}
        
        # Get recent predictions
        lookback_time = datetime.now() - timedelta(hours=lookback_hours)
        
        predictions_sql = f"""
        SELECT 
            MODEL_ID,
            AVG(PREDICTION_PROBABILITY) AS avg_prediction_probability,
            STDDEV(PREDICTION_PROBABILITY) AS std_prediction_probability,
            COUNT(*) AS total_predictions,
            SUM(CASE WHEN PREDICTION_VALUE = 1 THEN 1 ELSE 0 END) AS predicted_churners,
            AVG(PREDICTION_VALUE) AS predicted_churn_rate
        FROM MONITORING.MODEL_PREDICTIONS
        WHERE PREDICTION_TIMESTAMP >= '{lookback_time}'
        GROUP BY MODEL_ID
        """
        
        results = self.session.sql(predictions_sql).collect()
        
        for row in results:
            model_id = row['MODEL_ID']
            avg_prob = row['AVG_PREDICTION_PROBABILITY'] or 0
            predicted_rate = row['PREDICTED_CHURN_RATE'] or 0
            total_preds = row['TOTAL_PREDICTIONS'] or 0
            
            # Expected baseline values
            expected_churn_rate = 0.27
            expected_avg_prob = 0.35
            
            # Performance degradation metrics
            churn_rate_deviation = abs(predicted_rate - expected_churn_rate)
            prob_deviation = abs(avg_prob - expected_avg_prob)
            
            # Volume check
            expected_volume = 1000  # Expected predictions per day
            volume_ratio = total_preds / (expected_volume * lookback_hours / 24)
            
            # Overall performance score
            performance_score = 1.0 - min(churn_rate_deviation + prob_deviation, 1.0)
            
            # Alert conditions
            performance_alert = performance_score < self.performance_threshold
            volume_alert = volume_ratio < 0.5  # Less than 50% expected volume
            
            performance_results[model_id] = {
                'avg_prediction_probability': avg_prob,
                'predicted_churn_rate': predicted_rate,
                'total_predictions': total_preds,
                'churn_rate_deviation': churn_rate_deviation,
                'probability_deviation': prob_deviation,
                'performance_score': performance_score,
                'volume_ratio': volume_ratio,
                'performance_alert': performance_alert,
                'volume_alert': volume_alert,
                'lookback_period_hours': lookback_hours
            }
            
            # Store performance monitoring
            monitoring_id = f"perf_{model_id}_{uuid.uuid4().hex[:8]}"
            
            perf_metrics = [
                ('predicted_churn_rate', predicted_rate, expected_churn_rate, churn_rate_deviation),
                ('avg_prediction_probability', avg_prob, expected_avg_prob, prob_deviation),
                ('performance_score', performance_score, self.performance_threshold, 1.0 - performance_score)
            ]
            
            for metric_name, metric_value, baseline, degradation in perf_metrics:
                insert_perf_sql = """
                INSERT INTO MONITORING.MODEL_PERFORMANCE_MONITORING
                (MONITORING_ID, MODEL_ID, METRIC_NAME, METRIC_VALUE, BASELINE_VALUE,
                 PERFORMANCE_DEGRADATION, MONITORING_PERIOD_START, MONITORING_PERIOD_END,
                 IS_ALERT, ALERT_THRESHOLD)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                
                is_alert = degradation > 0.1  # 10% degradation threshold
                
                self.session.sql(insert_perf_sql).bind([
                    f"{monitoring_id}_{metric_name}", model_id, metric_name, metric_value,
                    baseline, degradation, lookback_time, datetime.now(),
                    is_alert, 0.1
                ]).collect()
            
            status = "⚠️ ALERT" if performance_alert or volume_alert else "✓ OK"
            print(f"  Model {model_id}: Performance={performance_score:.3f}, Volume={volume_ratio:.2f} {status}")
        
        return performance_results
    
    def analyze_prediction_patterns(self) -> Dict:
        """Analyze patterns in model predictions."""
        print("Analyzing prediction patterns...")
        
        pattern_analysis = {}
        
        # Analyze predictions by customer segments
        segment_analysis_sql = """
        SELECT 
            cf.CUSTOMER_VALUE_SEGMENT,
            cf.TENURE_GROUP,
            COUNT(*) AS customer_count,
            AVG(mp.PREDICTION_PROBABILITY) AS avg_churn_probability,
            SUM(CASE WHEN mp.PREDICTION_VALUE = 1 THEN 1 ELSE 0 END) AS predicted_churners,
            AVG(mp.PREDICTION_VALUE) AS churn_rate
        FROM MONITORING.MODEL_PREDICTIONS mp
        JOIN FEATURE_STORE.CUSTOMER_FEATURES cf ON mp.CUSTOMER_ID = cf.CUSTOMER_ID
        WHERE mp.PREDICTION_TIMESTAMP >= CURRENT_DATE() - 7
        GROUP BY cf.CUSTOMER_VALUE_SEGMENT, cf.TENURE_GROUP
        ORDER BY avg_churn_probability DESC
        """
        
        segment_results = self.session.sql(segment_analysis_sql).collect()
        
        segments = []
        for row in segment_results:
            segments.append({
                'value_segment': row['CUSTOMER_VALUE_SEGMENT'],
                'tenure_group': row['TENURE_GROUP'],
                'customer_count': row['CUSTOMER_COUNT'],
                'avg_churn_probability': row['AVG_CHURN_PROBABILITY'],
                'predicted_churners': row['PREDICTED_CHURNERS'],
                'churn_rate': row['CHURN_RATE']
            })
        
        pattern_analysis['segment_analysis'] = segments
        
        # Analyze prediction distribution over time
        temporal_analysis_sql = """
        SELECT 
            DATE_TRUNC('hour', PREDICTION_TIMESTAMP) AS prediction_hour,
            COUNT(*) AS prediction_count,
            AVG(PREDICTION_PROBABILITY) AS avg_probability,
            AVG(PREDICTION_VALUE) AS avg_prediction
        FROM MONITORING.MODEL_PREDICTIONS
        WHERE PREDICTION_TIMESTAMP >= CURRENT_TIMESTAMP() - INTERVAL '24 HOURS'
        GROUP BY DATE_TRUNC('hour', PREDICTION_TIMESTAMP)
        ORDER BY prediction_hour
        """
        
        temporal_results = self.session.sql(temporal_analysis_sql).collect()
        
        temporal_patterns = []
        for row in temporal_results:
            temporal_patterns.append({
                'hour': row['PREDICTION_HOUR'],
                'prediction_count': row['PREDICTION_COUNT'],
                'avg_probability': row['AVG_PROBABILITY'],
                'avg_prediction': row['AVG_PREDICTION']
            })
        
        pattern_analysis['temporal_patterns'] = temporal_patterns
        
        # Identify high-risk customers
        high_risk_sql = """
        SELECT 
            mp.CUSTOMER_ID,
            mp.PREDICTION_PROBABILITY,
            cf.CUSTOMER_VALUE_SEGMENT,
            cf.TENURE_GROUP,
            mp.PREDICTION_TIMESTAMP
        FROM MONITORING.MODEL_PREDICTIONS mp
        JOIN FEATURE_STORE.CUSTOMER_FEATURES cf ON mp.CUSTOMER_ID = cf.CUSTOMER_ID
        WHERE mp.PREDICTION_PROBABILITY > 0.7
        AND mp.PREDICTION_TIMESTAMP >= CURRENT_DATE() - 1
        ORDER BY mp.PREDICTION_PROBABILITY DESC
        LIMIT 50
        """
        
        high_risk_results = self.session.sql(high_risk_sql).collect()
        
        high_risk_customers = []
        for row in high_risk_results:
            high_risk_customers.append({
                'customer_id': row['CUSTOMER_ID'],
                'churn_probability': row['PREDICTION_PROBABILITY'],
                'value_segment': row['CUSTOMER_VALUE_SEGMENT'],
                'tenure_group': row['TENURE_GROUP'],
                'prediction_timestamp': row['PREDICTION_TIMESTAMP']
            })
        
        pattern_analysis['high_risk_customers'] = high_risk_customers
        
        print(f"  Analyzed {len(segments)} customer segments")
        print(f"  Tracked {len(temporal_patterns)} hourly patterns")
        print(f"  Identified {len(high_risk_customers)} high-risk customers")
        
        return pattern_analysis
    
    def generate_monitoring_alerts(self, drift_results: Dict, performance_results: Dict) -> List[Dict]:
        """Generate monitoring alerts based on analysis results."""
        print("Generating monitoring alerts...")
        
        alerts = []
        
        # Data drift alerts
        for feature, drift_info in drift_results.items():
            if drift_info['is_alert']:
                alerts.append({
                    'type': 'DATA_DRIFT',
                    'severity': 'HIGH' if drift_info['drift_score'] > 0.2 else 'MEDIUM',
                    'feature': feature,
                    'drift_score': drift_info['drift_score'],
                    'threshold': self.drift_threshold,
                    'message': f"Data drift detected in {feature}: {drift_info['drift_score']:.4f} > {self.drift_threshold}",
                    'timestamp': datetime.now()
                })
        
        # Performance alerts
        for model_id, perf_info in performance_results.items():
            if perf_info['performance_alert']:
                alerts.append({
                    'type': 'MODEL_PERFORMANCE',
                    'severity': 'HIGH',
                    'model_id': model_id,
                    'performance_score': perf_info['performance_score'],
                    'threshold': self.performance_threshold,
                    'message': f"Model performance degradation: {perf_info['performance_score']:.3f} < {self.performance_threshold}",
                    'timestamp': datetime.now()
                })
            
            if perf_info['volume_alert']:
                alerts.append({
                    'type': 'PREDICTION_VOLUME',
                    'severity': 'MEDIUM',
                    'model_id': model_id,
                    'volume_ratio': perf_info['volume_ratio'],
                    'message': f"Low prediction volume: {perf_info['volume_ratio']:.2f} of expected volume",
                    'timestamp': datetime.now()
                })
        
        # Store alerts in database (simplified)
        for alert in alerts:
            alert_id = f"alert_{uuid.uuid4().hex[:8]}"
            
            # In a real system, you would store these in an alerts table
            print(f"  🚨 {alert['severity']} ALERT: {alert['message']}")
        
        return alerts
    
    def generate_monitoring_report(self) -> Dict:
        """Generate comprehensive monitoring report."""
        print("=== Generating ML Monitoring Report ===")
        
        # Calculate data drift
        drift_results = self.calculate_data_drift()
        
        # Monitor model performance
        performance_results = self.monitor_model_performance()
        
        # Analyze prediction patterns
        pattern_analysis = self.analyze_prediction_patterns()
        
        # Generate alerts
        alerts = self.generate_monitoring_alerts(drift_results, performance_results)
        
        # Compile report
        report = {
            'report_timestamp': datetime.now().isoformat(),
            'data_drift': drift_results,
            'model_performance': performance_results,
            'prediction_patterns': pattern_analysis,
            'alerts': alerts,
            'summary': {
                'total_features_monitored': len(drift_results),
                'features_with_drift': len([f for f, r in drift_results.items() if r['is_alert']]),
                'models_monitored': len(performance_results),
                'models_with_issues': len([m for m, r in performance_results.items() if r['performance_alert']]),
                'total_alerts': len(alerts),
                'high_severity_alerts': len([a for a in alerts if a['severity'] == 'HIGH'])
            }
        }
        
        print("=== Monitoring Report Summary ===")
        print(f"Features monitored: {report['summary']['total_features_monitored']}")
        print(f"Features with drift: {report['summary']['features_with_drift']}")
        print(f"Models monitored: {report['summary']['models_monitored']}")
        print(f"Total alerts: {report['summary']['total_alerts']}")
        
        return report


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
@click.option('--drift-only', is_flag=True, 
              help='Only run data drift analysis')
@click.option('--performance-only', is_flag=True, 
              help='Only run model performance monitoring')
@click.option('--save-report', is_flag=True, 
              help='Save monitoring report to file')
@click.option('--verbose', is_flag=True, 
              help='Enable verbose output')
def main(drift_only: bool, performance_only: bool, save_report: bool, verbose: bool):
    """Run ML monitoring and observability analysis."""
    
    try:
        # Create Snowflake session
        session = create_snowflake_session()
        
        if verbose:
            print(f"Connected to Snowflake: {SNOWFLAKE_CONFIG['account']}")
            print(f"Using database: {SNOWFLAKE_CONFIG['database']}")
            print(f"Using warehouse: {SNOWFLAKE_CONFIG['warehouse']}")
        
        # Initialize monitoring system
        monitoring_system = MLMonitoringSystem(session)
        
        if drift_only:
            # Only run drift analysis
            drift_results = monitoring_system.calculate_data_drift()
            print(f"\nDrift analysis completed. {len(drift_results)} features analyzed.")
            
        elif performance_only:
            # Only run performance monitoring
            performance_results = monitoring_system.monitor_model_performance()
            print(f"\nPerformance monitoring completed. {len(performance_results)} models analyzed.")
            
        else:
            # Run full monitoring report
            report = monitoring_system.generate_monitoring_report()
            
            if save_report:
                # Save report to file
                report_file = Path(__file__).parent.parent / 'data' / f'monitoring_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
                report_file.parent.mkdir(exist_ok=True)
                
                with open(report_file, 'w') as f:
                    json.dump(report, f, indent=2, default=str)
                
                print(f"\nMonitoring report saved to: {report_file}")
        
        session.close()
        print("\n✓ ML monitoring completed successfully!")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
