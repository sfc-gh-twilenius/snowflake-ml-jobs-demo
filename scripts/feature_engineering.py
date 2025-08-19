"""
Feature Engineering Pipeline for Snowflake ML Jobs Demo

This script demonstrates feature engineering using Snowflake ML Jobs
for the customer churn prediction model.
"""

import pandas as pd
import numpy as np
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, when, count, avg, sum as sum_, max as max_, min as min_,
    case, lit, round as round_, concat, to_timestamp
)
from snowflake.snowpark.types import (
    StructType, StructField, StringType, IntegerType, 
    DecimalType, TimestampType, BooleanType
)
from snowflake.ml.feature_store import FeatureStore
from snowflake.ml.utils.connection_params import SnowflakeLoginOptions
import sys
import os
from pathlib import Path
import click
from typing import Dict, List, Optional

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SNOWFLAKE_CONFIG, ML_CONFIG, FEATURE_CONFIG, 
    get_snowflake_connection_params, validate_config
)


class CustomerChurnFeatureEngineer:
    """Feature engineering pipeline for customer churn prediction."""
    
    def __init__(self, session: Session):
        self.session = session
        self.feature_store = FeatureStore(
            session=session,
            database=SNOWFLAKE_CONFIG['database'],
            name=ML_CONFIG['feature_store_schema']
        )
        
    def create_demographic_features(self) -> None:
        """Create demographic-based features."""
        print("Creating demographic features...")
        
        # Age group feature
        age_group_expr = case(
            col("SENIOR_CITIZEN") == 1, lit("Senior")
        ).otherwise(lit("Non-Senior"))
        
        # Family status feature
        family_status_expr = case(
            (col("PARTNER") == 1) & (col("DEPENDENTS") == 1), lit("Family")
        ).when(
            (col("PARTNER") == 1) & (col("DEPENDENTS") == 0), lit("Couple")
        ).when(
            (col("PARTNER") == 0) & (col("DEPENDENTS") == 1), lit("Single Parent")
        ).otherwise(lit("Single"))
        
        # Execute feature creation
        customers_df = self.session.table("CUSTOMERS")
        
        demographic_features = customers_df.select(
            col("CUSTOMER_ID"),
            age_group_expr.alias("AGE_GROUP"),
            family_status_expr.alias("FAMILY_STATUS"),
            col("SENIOR_CITIZEN"),
            col("PARTNER"),
            col("DEPENDENTS")
        )
        
        # Store in temporary view
        demographic_features.create_or_replace_temp_view("DEMOGRAPHIC_FEATURES_TEMP")
        print("  ✓ Demographic features created")
    
    def create_service_features(self) -> None:
        """Create service-based features."""
        print("Creating service features...")
        
        customers_df = self.session.table("CUSTOMERS")
        
        # Total services count
        total_services_expr = (
            col("ONLINE_SECURITY") + col("ONLINE_BACKUP") + 
            col("DEVICE_PROTECTION") + col("TECH_SUPPORT") + 
            col("STREAMING_TV") + col("STREAMING_MOVIES")
        )
        
        # Premium services count (streaming services)
        premium_services_expr = col("STREAMING_TV") + col("STREAMING_MOVIES")
        
        # Internet type encoding
        internet_type_expr = case(
            col("INTERNET_SERVICE") == "Fiber optic", lit("Fiber")
        ).when(
            col("INTERNET_SERVICE") == "DSL", lit("DSL")
        ).otherwise(lit("No"))
        
        service_features = customers_df.select(
            col("CUSTOMER_ID"),
            total_services_expr.alias("TOTAL_SERVICES_COUNT"),
            premium_services_expr.alias("PREMIUM_SERVICES_COUNT"),
            internet_type_expr.alias("INTERNET_TYPE"),
            col("PHONE_SERVICE"),
            col("MULTIPLE_LINES"),
            col("INTERNET_SERVICE")
        )
        
        service_features.create_or_replace_temp_view("SERVICE_FEATURES_TEMP")
        print("  ✓ Service features created")
    
    def create_financial_features(self) -> None:
        """Create financial-based features."""
        print("Creating financial features...")
        
        customers_df = self.session.table("CUSTOMERS")
        
        # Get statistics for normalization
        stats = customers_df.agg(
            min_("MONTHLY_CHARGES").alias("MIN_MONTHLY"),
            max_("MONTHLY_CHARGES").alias("MAX_MONTHLY"),
            avg("MONTHLY_CHARGES").alias("AVG_MONTHLY"),
            min_("TOTAL_CHARGES").alias("MIN_TOTAL"),
            max_("TOTAL_CHARGES").alias("MAX_TOTAL"),
            avg("TOTAL_CHARGES").alias("AVG_TOTAL")
        ).collect()[0]
        
        # Normalized features
        monthly_norm_expr = (
            (col("MONTHLY_CHARGES") - lit(stats["MIN_MONTHLY"])) / 
            (lit(stats["MAX_MONTHLY"]) - lit(stats["MIN_MONTHLY"]))
        )
        
        total_norm_expr = (
            (col("TOTAL_CHARGES") - lit(stats["MIN_TOTAL"])) / 
            (lit(stats["MAX_TOTAL"]) - lit(stats["MIN_TOTAL"]))
        )
        
        # Charges per month ratio
        charges_ratio_expr = when(
            col("TENURE") > 0, 
            col("TOTAL_CHARGES") / col("TENURE")
        ).otherwise(col("MONTHLY_CHARGES"))
        
        # Customer value segment
        value_segment_expr = case(
            col("MONTHLY_CHARGES") <= 35, lit("Low Value")
        ).when(
            col("MONTHLY_CHARGES") <= 65, lit("Medium Value")
        ).otherwise(lit("High Value"))
        
        financial_features = customers_df.select(
            col("CUSTOMER_ID"),
            round_(monthly_norm_expr, 6).alias("MONTHLY_CHARGES_NORMALIZED"),
            round_(total_norm_expr, 6).alias("TOTAL_CHARGES_NORMALIZED"),
            round_(charges_ratio_expr, 6).alias("CHARGES_PER_MONTH_RATIO"),
            value_segment_expr.alias("CUSTOMER_VALUE_SEGMENT"),
            col("MONTHLY_CHARGES"),
            col("TOTAL_CHARGES")
        )
        
        financial_features.create_or_replace_temp_view("FINANCIAL_FEATURES_TEMP")
        print("  ✓ Financial features created")
    
    def create_contract_features(self) -> None:
        """Create contract-based features."""
        print("Creating contract features...")
        
        customers_df = self.session.table("CUSTOMERS")
        
        # Contract type encoding
        contract_encoded_expr = case(
            col("CONTRACT_LENGTH") == "Month-to-month", lit(0)
        ).when(
            col("CONTRACT_LENGTH") == "One year", lit(1)
        ).otherwise(lit(2))  # Two year
        
        # Payment method encoding (risk-based)
        payment_encoded_expr = case(
            col("PAYMENT_METHOD") == "Electronic check", lit(3)  # Highest risk
        ).when(
            col("PAYMENT_METHOD") == "Mailed check", lit(2)
        ).when(
            col("PAYMENT_METHOD") == "Bank transfer (automatic)", lit(1)
        ).otherwise(lit(0))  # Credit card (automatic) - Lowest risk
        
        # High risk payment indicator
        high_risk_payment_expr = when(
            col("PAYMENT_METHOD") == "Electronic check", lit(1)
        ).otherwise(lit(0))
        
        contract_features = customers_df.select(
            col("CUSTOMER_ID"),
            contract_encoded_expr.alias("CONTRACT_TYPE_ENCODED"),
            payment_encoded_expr.alias("PAYMENT_METHOD_ENCODED"),
            high_risk_payment_expr.alias("HIGH_RISK_PAYMENT"),
            col("PAPERLESS_BILLING").alias("IS_PAPERLESS"),
            col("CONTRACT_LENGTH"),
            col("PAYMENT_METHOD")
        )
        
        contract_features.create_or_replace_temp_view("CONTRACT_FEATURES_TEMP")
        print("  ✓ Contract features created")
    
    def create_behavioral_features(self) -> None:
        """Create behavioral-based features."""
        print("Creating behavioral features...")
        
        customers_df = self.session.table("CUSTOMERS")
        
        # Tenure-based features
        tenure_years_expr = round_(col("TENURE") / 12.0, 2)
        
        tenure_group_expr = case(
            col("TENURE") <= 12, lit("New (0-12 months)")
        ).when(
            col("TENURE") <= 24, lit("Intermediate (13-24 months)")
        ).when(
            col("TENURE") <= 48, lit("Established (25-48 months)")
        ).otherwise(lit("Loyal (48+ months)"))
        
        # Risk indicators
        is_new_customer_expr = when(col("TENURE") <= 12, lit(1)).otherwise(lit(0))
        high_monthly_charges_expr = when(col("MONTHLY_CHARGES") > 70, lit(1)).otherwise(lit(0))
        low_tenure_expr = when(col("TENURE") <= 6, lit(1)).otherwise(lit(0))
        monthly_contract_expr = when(col("CONTRACT_LENGTH") == "Month-to-month", lit(1)).otherwise(lit(0))
        
        behavioral_features = customers_df.select(
            col("CUSTOMER_ID"),
            col("TENURE").alias("TENURE_MONTHS"),
            tenure_years_expr.alias("TENURE_YEARS"),
            tenure_group_expr.alias("TENURE_GROUP"),
            is_new_customer_expr.alias("IS_NEW_CUSTOMER"),
            high_monthly_charges_expr.alias("HIGH_MONTHLY_CHARGES"),
            low_tenure_expr.alias("LOW_TENURE"),
            monthly_contract_expr.alias("MONTHLY_CONTRACT")
        )
        
        behavioral_features.create_or_replace_temp_view("BEHAVIORAL_FEATURES_TEMP")
        print("  ✓ Behavioral features created")
    
    def combine_features(self) -> None:
        """Combine all features into the feature store."""
        print("Combining all features...")
        
        # Join all feature views
        base_query = """
        SELECT 
            c.CUSTOMER_ID,
            -- Demographic features
            d.AGE_GROUP,
            d.FAMILY_STATUS,
            -- Service features
            s.TOTAL_SERVICES_COUNT,
            s.PREMIUM_SERVICES_COUNT,
            s.INTERNET_TYPE,
            -- Financial features
            f.MONTHLY_CHARGES_NORMALIZED,
            f.TOTAL_CHARGES_NORMALIZED,
            f.CHARGES_PER_MONTH_RATIO,
            f.CUSTOMER_VALUE_SEGMENT,
            -- Contract features
            ct.CONTRACT_TYPE_ENCODED,
            ct.PAYMENT_METHOD_ENCODED,
            ct.IS_PAPERLESS,
            ct.HIGH_RISK_PAYMENT,
            -- Behavioral features
            b.TENURE_MONTHS,
            b.TENURE_YEARS,
            b.TENURE_GROUP,
            b.IS_NEW_CUSTOMER,
            b.HIGH_MONTHLY_CHARGES,
            b.LOW_TENURE,
            b.MONTHLY_CONTRACT,
            -- Metadata
            CURRENT_TIMESTAMP() AS FEATURE_TIMESTAMP,
            'v1.0' AS FEATURE_VERSION
        FROM CUSTOMERS c
        JOIN DEMOGRAPHIC_FEATURES_TEMP d ON c.CUSTOMER_ID = d.CUSTOMER_ID
        JOIN SERVICE_FEATURES_TEMP s ON c.CUSTOMER_ID = s.CUSTOMER_ID
        JOIN FINANCIAL_FEATURES_TEMP f ON c.CUSTOMER_ID = f.CUSTOMER_ID
        JOIN CONTRACT_FEATURES_TEMP ct ON c.CUSTOMER_ID = ct.CUSTOMER_ID
        JOIN BEHAVIORAL_FEATURES_TEMP b ON c.CUSTOMER_ID = b.CUSTOMER_ID
        """
        
        # Execute and store in feature store
        combined_features = self.session.sql(base_query)
        
        # Clear existing features and insert new ones
        self.session.sql("DELETE FROM FEATURE_STORE.CUSTOMER_FEATURES").collect()
        
        combined_features.write.mode("append").save_as_table(
            "FEATURE_STORE.CUSTOMER_FEATURES",
            mode="append"
        )
        
        print("  ✓ All features combined and stored in feature store")
    
    def create_feature_views(self) -> None:
        """Create feature views for different model training scenarios."""
        print("Creating feature views...")
        
        # Training feature view
        training_view_sql = """
        CREATE OR REPLACE VIEW FEATURE_STORE.TRAINING_FEATURES AS
        SELECT 
            cf.*,
            c.CHURN
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        JOIN TRAINING_DATA c ON cf.CUSTOMER_ID = c.CUSTOMER_ID
        """
        
        # Validation feature view
        validation_view_sql = """
        CREATE OR REPLACE VIEW FEATURE_STORE.VALIDATION_FEATURES AS
        SELECT 
            cf.*,
            c.CHURN
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        JOIN VALIDATION_DATA c ON cf.CUSTOMER_ID = c.CUSTOMER_ID
        """
        
        # Test feature view
        test_view_sql = """
        CREATE OR REPLACE VIEW FEATURE_STORE.TEST_FEATURES AS
        SELECT 
            cf.*,
            c.CHURN
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        JOIN TEST_DATA c ON cf.CUSTOMER_ID = c.CUSTOMER_ID
        """
        
        # Inference feature view (all active customers)
        inference_view_sql = """
        CREATE OR REPLACE VIEW FEATURE_STORE.INFERENCE_FEATURES AS
        SELECT 
            cf.*
        FROM FEATURE_STORE.CUSTOMER_FEATURES cf
        """
        
        self.session.sql(training_view_sql).collect()
        self.session.sql(validation_view_sql).collect()
        self.session.sql(test_view_sql).collect()
        self.session.sql(inference_view_sql).collect()
        
        print("  ✓ Feature views created for training, validation, test, and inference")
    
    def validate_features(self) -> Dict:
        """Validate the created features."""
        print("Validating features...")
        
        # Get feature statistics
        validation_results = {}
        
        # Check feature count
        feature_count = self.session.table("FEATURE_STORE.CUSTOMER_FEATURES").count()
        validation_results['feature_count'] = feature_count
        
        # Check for null values
        null_check_sql = """
        SELECT 
            COUNT(*) AS total_rows,
            SUM(CASE WHEN CUSTOMER_ID IS NULL THEN 1 ELSE 0 END) AS null_customer_ids,
            SUM(CASE WHEN TOTAL_SERVICES_COUNT IS NULL THEN 1 ELSE 0 END) AS null_service_counts,
            SUM(CASE WHEN CUSTOMER_VALUE_SEGMENT IS NULL THEN 1 ELSE 0 END) AS null_value_segments,
            SUM(CASE WHEN MONTHLY_CHARGES_NORMALIZED IS NULL THEN 1 ELSE 0 END) AS null_normalized_charges
        FROM FEATURE_STORE.CUSTOMER_FEATURES
        """
        
        null_results = self.session.sql(null_check_sql).collect()[0]
        validation_results['null_check'] = null_results.as_dict()
        
        # Check feature distributions
        distribution_sql = """
        SELECT 
            CUSTOMER_VALUE_SEGMENT,
            COUNT(*) AS count,
            AVG(MONTHLY_CHARGES_NORMALIZED) AS avg_normalized_charges,
            AVG(TOTAL_SERVICES_COUNT) AS avg_services
        FROM FEATURE_STORE.CUSTOMER_FEATURES
        GROUP BY CUSTOMER_VALUE_SEGMENT
        ORDER BY count DESC
        """
        
        distribution_results = self.session.sql(distribution_sql).collect()
        validation_results['value_segment_distribution'] = [row.as_dict() for row in distribution_results]
        
        print("  ✓ Feature validation completed")
        return validation_results
    
    def run_feature_pipeline(self) -> Dict:
        """Run the complete feature engineering pipeline."""
        print("=== Starting Feature Engineering Pipeline ===")
        
        try:
            # Create individual feature groups
            self.create_demographic_features()
            self.create_service_features()
            self.create_financial_features()
            self.create_contract_features()
            self.create_behavioral_features()
            
            # Combine features
            self.combine_features()
            
            # Create feature views
            self.create_feature_views()
            
            # Validate features
            validation_results = self.validate_features()
            
            print("=== Feature Engineering Pipeline Completed Successfully ===")
            return validation_results
            
        except Exception as e:
            print(f"Error in feature engineering pipeline: {str(e)}")
            raise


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
@click.option('--validate-only', is_flag=True, 
              help='Only validate existing features, do not recreate')
@click.option('--verbose', is_flag=True, 
              help='Enable verbose output')
def main(validate_only: bool, verbose: bool):
    """Run feature engineering pipeline for customer churn prediction."""
    
    try:
        # Create Snowflake session
        session = create_snowflake_session()
        
        if verbose:
            print(f"Connected to Snowflake: {SNOWFLAKE_CONFIG['account']}")
            print(f"Using database: {SNOWFLAKE_CONFIG['database']}")
            print(f"Using warehouse: {SNOWFLAKE_CONFIG['warehouse']}")
        
        # Initialize feature engineer
        feature_engineer = CustomerChurnFeatureEngineer(session)
        
        if validate_only:
            # Only validate existing features
            validation_results = feature_engineer.validate_features()
            print("\nValidation Results:")
            print(f"Total features: {validation_results['feature_count']:,}")
            print(f"Null values check: {validation_results['null_check']}")
        else:
            # Run full pipeline
            validation_results = feature_engineer.run_feature_pipeline()
            
            print("\nPipeline Results:")
            print(f"Total features created: {validation_results['feature_count']:,}")
            print("\nValue Segment Distribution:")
            for segment in validation_results['value_segment_distribution']:
                print(f"  {segment['CUSTOMER_VALUE_SEGMENT']}: {segment['COUNT']:,} customers")
        
        session.close()
        print("\n✓ Feature engineering completed successfully!")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
