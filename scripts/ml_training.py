"""
ML Model Training Script for Snowflake ML Jobs Demo

This script demonstrates model training using Snowflake ML Jobs
for customer churn prediction with multiple algorithms.
"""

import pandas as pd
import numpy as np
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col, when, count, avg
from snowflake.ml.modeling.xgboost import XGBClassifier
from snowflake.ml.modeling.lightgbm import LGBMClassifier
from snowflake.ml.modeling.ensemble import RandomForestClassifier
from snowflake.ml.modeling.linear_model import LogisticRegression
from snowflake.ml.registry import Registry
from snowflake.ml.utils.connection_params import SnowflakeLoginOptions
from snowflake.ml.modeling.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import sys
import os
from pathlib import Path
import click
from typing import Dict, List, Tuple, Any
import json
import time
from datetime import datetime
import uuid

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SNOWFLAKE_CONFIG, ML_CONFIG, MODEL_CONFIG, 
    get_snowflake_connection_params, validate_config
)


class MLModelTrainer:
    """ML model training pipeline for customer churn prediction."""
    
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
        self.target_column = MODEL_CONFIG['target_column']
        
    def load_training_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load training, validation, and test datasets."""
        print("Loading training data...")
        
        # Load training data
        training_query = """
        SELECT * FROM FEATURE_STORE.TRAINING_FEATURES
        WHERE CUSTOMER_ID IS NOT NULL
        """
        train_df = self.session.sql(training_query).to_pandas()
        
        # Load validation data
        validation_query = """
        SELECT * FROM FEATURE_STORE.VALIDATION_FEATURES
        WHERE CUSTOMER_ID IS NOT NULL
        """
        val_df = self.session.sql(validation_query).to_pandas()
        
        # Load test data
        test_query = """
        SELECT * FROM FEATURE_STORE.TEST_FEATURES
        WHERE CUSTOMER_ID IS NOT NULL
        """
        test_df = self.session.sql(test_query).to_pandas()
        
        print(f"  Training set: {len(train_df):,} samples")
        print(f"  Validation set: {len(val_df):,} samples")
        print(f"  Test set: {len(test_df):,} samples")
        
        return train_df, val_df, test_df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for model training."""
        # Select feature columns
        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy()
        
        # Handle any missing values
        X = X.fillna(0)
        
        return X, y
    
    def train_xgboost_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                           X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict]:
        """Train XGBoost model."""
        print("Training XGBoost model...")
        
        # Initialize model with hyperparameters
        model = XGBClassifier(
            **MODEL_CONFIG['algorithms']['xgboost'],
            random_state=42,
            eval_metric='logloss'
        )
        
        # Train model
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        train_pred = model.predict(X_train)
        train_pred_proba = model.predict_proba(X_train)[:, 1]
        val_pred = model.predict(X_val)
        val_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        metrics = {
            'training_accuracy': accuracy_score(y_train, train_pred),
            'training_precision': precision_score(y_train, train_pred),
            'training_recall': recall_score(y_train, train_pred),
            'training_f1': f1_score(y_train, train_pred),
            'training_auc': roc_auc_score(y_train, train_pred_proba),
            'validation_accuracy': accuracy_score(y_val, val_pred),
            'validation_precision': precision_score(y_val, val_pred),
            'validation_recall': recall_score(y_val, val_pred),
            'validation_f1': f1_score(y_val, val_pred),
            'validation_auc': roc_auc_score(y_val, val_pred_proba),
            'training_time_seconds': training_time
        }
        
        print(f"  Training completed in {training_time:.2f} seconds")
        print(f"  Validation AUC: {metrics['validation_auc']:.4f}")
        
        return model, metrics
    
    def train_lightgbm_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                            X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict]:
        """Train LightGBM model."""
        print("Training LightGBM model...")
        
        # Initialize model with hyperparameters
        model = LGBMClassifier(
            **MODEL_CONFIG['algorithms']['lightgbm'],
            random_state=42,
            verbose=-1
        )
        
        # Train model
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        train_pred = model.predict(X_train)
        train_pred_proba = model.predict_proba(X_train)[:, 1]
        val_pred = model.predict(X_val)
        val_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        metrics = {
            'training_accuracy': accuracy_score(y_train, train_pred),
            'training_precision': precision_score(y_train, train_pred),
            'training_recall': recall_score(y_train, train_pred),
            'training_f1': f1_score(y_train, train_pred),
            'training_auc': roc_auc_score(y_train, train_pred_proba),
            'validation_accuracy': accuracy_score(y_val, val_pred),
            'validation_precision': precision_score(y_val, val_pred),
            'validation_recall': recall_score(y_val, val_pred),
            'validation_f1': f1_score(y_val, val_pred),
            'validation_auc': roc_auc_score(y_val, val_pred_proba),
            'training_time_seconds': training_time
        }
        
        print(f"  Training completed in {training_time:.2f} seconds")
        print(f"  Validation AUC: {metrics['validation_auc']:.4f}")
        
        return model, metrics
    
    def train_random_forest_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                                 X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict]:
        """Train Random Forest model."""
        print("Training Random Forest model...")
        
        # Initialize model with hyperparameters
        model = RandomForestClassifier(
            **MODEL_CONFIG['algorithms']['random_forest'],
            random_state=42
        )
        
        # Train model
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        train_pred = model.predict(X_train)
        train_pred_proba = model.predict_proba(X_train)[:, 1]
        val_pred = model.predict(X_val)
        val_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        metrics = {
            'training_accuracy': accuracy_score(y_train, train_pred),
            'training_precision': precision_score(y_train, train_pred),
            'training_recall': recall_score(y_train, train_pred),
            'training_f1': f1_score(y_train, train_pred),
            'training_auc': roc_auc_score(y_train, train_pred_proba),
            'validation_accuracy': accuracy_score(y_val, val_pred),
            'validation_precision': precision_score(y_val, val_pred),
            'validation_recall': recall_score(y_val, val_pred),
            'validation_f1': f1_score(y_val, val_pred),
            'validation_auc': roc_auc_score(y_val, val_pred_proba),
            'training_time_seconds': training_time
        }
        
        print(f"  Training completed in {training_time:.2f} seconds")
        print(f"  Validation AUC: {metrics['validation_auc']:.4f}")
        
        return model, metrics
    
    def evaluate_model_on_test(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate model on test set."""
        print("Evaluating model on test set...")
        
        # Make predictions
        test_pred = model.predict(X_test)
        test_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate test metrics
        test_metrics = {
            'test_accuracy': accuracy_score(y_test, test_pred),
            'test_precision': precision_score(y_test, test_pred),
            'test_recall': recall_score(y_test, test_pred),
            'test_f1': f1_score(y_test, test_pred),
            'test_auc': roc_auc_score(y_test, test_pred_proba)
        }
        
        print(f"  Test AUC: {test_metrics['test_auc']:.4f}")
        
        return test_metrics
    
    def log_experiment(self, algorithm: str, metrics: Dict, hyperparameters: Dict, 
                      training_time: float) -> str:
        """Log experiment to model registry."""
        experiment_id = f"churn_{algorithm}_{uuid.uuid4().hex[:8]}"
        
        # Insert experiment record
        experiment_sql = """
        INSERT INTO MODEL_REGISTRY.MODEL_EXPERIMENTS
        (EXPERIMENT_ID, EXPERIMENT_NAME, MODEL_TYPE, ALGORITHM, HYPERPARAMETERS,
         TRAINING_START_TIME, TRAINING_END_TIME, TRAINING_DURATION_SECONDS,
         DATASET_VERSION, FEATURE_VERSION, STATUS, CREATED_BY)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        
        current_time = datetime.now()
        training_start = current_time - pd.Timedelta(seconds=training_time)
        
        self.session.sql(experiment_sql).bind([
            experiment_id,
            f"Customer Churn {algorithm.upper()}",
            "CLASSIFICATION",
            algorithm,
            json.dumps(hyperparameters),
            training_start,
            current_time,
            int(training_time),
            "v1.0",
            "v1.0",
            "COMPLETED",
            self.session.get_current_user()
        ]).collect()
        
        # Insert performance metrics
        for metric_name, metric_value in metrics.items():
            metric_type = "TRAINING" if "training" in metric_name else \
                         "VALIDATION" if "validation" in metric_name else "TEST"
            
            performance_sql = """
            INSERT INTO MODEL_REGISTRY.MODEL_PERFORMANCE
            (EXPERIMENT_ID, METRIC_NAME, METRIC_VALUE, METRIC_TYPE, DATASET_SIZE)
            VALUES (?, ?, ?, ?, ?)
            """
            
            self.session.sql(performance_sql).bind([
                experiment_id,
                metric_name,
                float(metric_value),
                metric_type,
                1000  # Placeholder dataset size
            ]).collect()
        
        print(f"  Experiment logged with ID: {experiment_id}")
        return experiment_id
    
    def register_model(self, model: Any, experiment_id: str, algorithm: str, 
                      metrics: Dict) -> str:
        """Register model in the model registry."""
        model_id = f"churn_model_{algorithm}_{uuid.uuid4().hex[:8]}"
        
        # Register model (simplified - in practice would serialize the actual model)
        register_sql = """
        INSERT INTO MODEL_REGISTRY.MODEL_REGISTRY_MAIN
        (MODEL_ID, MODEL_NAME, MODEL_VERSION, EXPERIMENT_ID, MODEL_TYPE, ALGORITHM,
         STATUS, PERFORMANCE_METRICS, FEATURE_SCHEMA, REGISTERED_BY)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        
        feature_schema = {
            "features": self.feature_columns,
            "target": self.target_column,
            "feature_types": {col: "numeric" for col in self.feature_columns}
        }
        
        self.session.sql(register_sql).bind([
            model_id,
            f"Customer Churn {algorithm.upper()} Model",
            "v1.0",
            experiment_id,
            "CLASSIFICATION",
            algorithm,
            "REGISTERED",
            json.dumps(metrics),
            json.dumps(feature_schema),
            self.session.get_current_user()
        ]).collect()
        
        print(f"  Model registered with ID: {model_id}")
        return model_id
    
    def train_all_models(self) -> Dict:
        """Train all configured models and return results."""
        print("=== Starting ML Model Training Pipeline ===")
        
        # Load data
        train_df, val_df, test_df = self.load_training_data()
        
        # Prepare features
        X_train, y_train = self.prepare_features(train_df)
        X_val, y_val = self.prepare_features(val_df)
        X_test, y_test = self.prepare_features(test_df)
        
        results = {}
        
        # Train XGBoost
        print("\n--- Training XGBoost ---")
        xgb_model, xgb_metrics = self.train_xgboost_model(X_train, y_train, X_val, y_val)
        xgb_test_metrics = self.evaluate_model_on_test(xgb_model, X_test, y_test)
        xgb_metrics.update(xgb_test_metrics)
        xgb_experiment_id = self.log_experiment(
            "xgboost", xgb_metrics, MODEL_CONFIG['algorithms']['xgboost'], 
            xgb_metrics['training_time_seconds']
        )
        xgb_model_id = self.register_model(xgb_model, xgb_experiment_id, "xgboost", xgb_metrics)
        results['xgboost'] = {
            'model': xgb_model,
            'metrics': xgb_metrics,
            'experiment_id': xgb_experiment_id,
            'model_id': xgb_model_id
        }
        
        # Train LightGBM
        print("\n--- Training LightGBM ---")
        lgb_model, lgb_metrics = self.train_lightgbm_model(X_train, y_train, X_val, y_val)
        lgb_test_metrics = self.evaluate_model_on_test(lgb_model, X_test, y_test)
        lgb_metrics.update(lgb_test_metrics)
        lgb_experiment_id = self.log_experiment(
            "lightgbm", lgb_metrics, MODEL_CONFIG['algorithms']['lightgbm'], 
            lgb_metrics['training_time_seconds']
        )
        lgb_model_id = self.register_model(lgb_model, lgb_experiment_id, "lightgbm", lgb_metrics)
        results['lightgbm'] = {
            'model': lgb_model,
            'metrics': lgb_metrics,
            'experiment_id': lgb_experiment_id,
            'model_id': lgb_model_id
        }
        
        # Train Random Forest
        print("\n--- Training Random Forest ---")
        rf_model, rf_metrics = self.train_random_forest_model(X_train, y_train, X_val, y_val)
        rf_test_metrics = self.evaluate_model_on_test(rf_model, X_test, y_test)
        rf_metrics.update(rf_test_metrics)
        rf_experiment_id = self.log_experiment(
            "random_forest", rf_metrics, MODEL_CONFIG['algorithms']['random_forest'], 
            rf_metrics['training_time_seconds']
        )
        rf_model_id = self.register_model(rf_model, rf_experiment_id, "random_forest", rf_metrics)
        results['random_forest'] = {
            'model': rf_model,
            'metrics': rf_metrics,
            'experiment_id': rf_experiment_id,
            'model_id': rf_model_id
        }
        
        # Determine best model
        best_algorithm = max(results.keys(), 
                           key=lambda k: results[k]['metrics']['validation_auc'])
        results['best_model'] = best_algorithm
        
        print(f"\n=== Training Completed ===")
        print(f"Best model: {best_algorithm.upper()} (Validation AUC: {results[best_algorithm]['metrics']['validation_auc']:.4f})")
        
        return results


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
@click.option('--algorithm', type=click.Choice(['xgboost', 'lightgbm', 'random_forest', 'all']),
              default='all', help='Algorithm to train')
@click.option('--register-best', is_flag=True, 
              help='Register best model for production')
@click.option('--verbose', is_flag=True, 
              help='Enable verbose output')
def main(algorithm: str, register_best: bool, verbose: bool):
    """Train ML models for customer churn prediction."""
    
    try:
        # Create Snowflake session
        session = create_snowflake_session()
        
        if verbose:
            print(f"Connected to Snowflake: {SNOWFLAKE_CONFIG['account']}")
            print(f"Using database: {SNOWFLAKE_CONFIG['database']}")
            print(f"Using warehouse: {SNOWFLAKE_CONFIG['warehouse']}")
        
        # Initialize trainer
        trainer = MLModelTrainer(session)
        
        if algorithm == 'all':
            # Train all models
            results = trainer.train_all_models()
            
            # Print summary
            print("\n=== Model Training Summary ===")
            for algo, result in results.items():
                if algo != 'best_model':
                    metrics = result['metrics']
                    print(f"{algo.upper()}:")
                    print(f"  Validation AUC: {metrics['validation_auc']:.4f}")
                    print(f"  Test AUC: {metrics['test_auc']:.4f}")
                    print(f"  Model ID: {result['model_id']}")
            
            if register_best:
                best_algo = results['best_model']
                best_model_id = results[best_algo]['model_id']
                
                # Promote best model to production
                promote_sql = """
                UPDATE MODEL_REGISTRY.MODEL_REGISTRY_MAIN
                SET STATUS = 'PRODUCTION', PROMOTED_AT = CURRENT_TIMESTAMP(),
                    PROMOTED_BY = CURRENT_USER()
                WHERE MODEL_ID = ?
                """
                session.sql(promote_sql).bind([best_model_id]).collect()
                print(f"\n✓ Best model ({best_algo}) promoted to production: {best_model_id}")
        
        else:
            print(f"Single algorithm training not implemented yet: {algorithm}")
            return 1
        
        session.close()
        print("\n✓ ML training completed successfully!")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
