-- Snowflake ML Jobs Demo: Database Setup
-- This script sets up the database and schemas for the ML Jobs demonstration

-- Set context
USE ROLE SYSADMIN;

-- Create database
CREATE DATABASE IF NOT EXISTS ML_JOBS_DEMO
    COMMENT = 'Database for Snowflake ML Jobs demonstration - Customer Churn Prediction';

USE DATABASE ML_JOBS_DEMO;

-- Create schemas
CREATE SCHEMA IF NOT EXISTS PUBLIC
    COMMENT = 'Main schema for raw data and views';

CREATE SCHEMA IF NOT EXISTS FEATURE_STORE
    COMMENT = 'Schema for feature store tables and views';

CREATE SCHEMA IF NOT EXISTS MODEL_REGISTRY
    COMMENT = 'Schema for ML model registry';

CREATE SCHEMA IF NOT EXISTS MONITORING
    COMMENT = 'Schema for ML monitoring and observability';

-- Create compute resources
USE ROLE SYSADMIN;

-- Create warehouse for ML workloads
CREATE WAREHOUSE IF NOT EXISTS ML_WH 
    WITH 
        WAREHOUSE_SIZE = 'MEDIUM'
        AUTO_SUSPEND = 60
        AUTO_RESUME = TRUE
        MIN_CLUSTER_COUNT = 1
        MAX_CLUSTER_COUNT = 3
        SCALING_POLICY = 'STANDARD'
    COMMENT = 'Warehouse for ML Jobs and model training';

-- Create compute pool for ML Jobs (if available)
-- Note: Compute pools require Snowpark Container Services
-- CREATE COMPUTE POOL IF NOT EXISTS ML_POOL
--     MIN_NODES = 1
--     MAX_NODES = 3
--     INSTANCE_FAMILY = 'CPU_X64_M'
--     COMMENT = 'Compute pool for ML Jobs execution';

-- Grant necessary privileges
USE ROLE SECURITYADMIN;

-- Create ML role
CREATE ROLE IF NOT EXISTS ML_ENGINEER
    COMMENT = 'Role for ML engineers to develop and deploy models';

-- Grant database privileges
GRANT USAGE ON DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT USAGE ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT CREATE TABLE ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT CREATE VIEW ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT CREATE FUNCTION ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT CREATE PROCEDURE ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;

-- Grant warehouse privileges
GRANT USAGE ON WAREHOUSE ML_WH TO ROLE ML_ENGINEER;
GRANT OPERATE ON WAREHOUSE ML_WH TO ROLE ML_ENGINEER;

-- Grant additional privileges for ML operations
GRANT CREATE SNOWFLAKE.ML.CLASSIFICATION ON SCHEMA MODEL_REGISTRY TO ROLE ML_ENGINEER;
GRANT CREATE SNOWFLAKE.ML.REGRESSION ON SCHEMA MODEL_REGISTRY TO ROLE ML_ENGINEER;
GRANT CREATE SNOWFLAKE.ML.ANOMALY_DETECTION ON SCHEMA MODEL_REGISTRY TO ROLE ML_ENGINEER;

-- Grant role to user (adjust as needed)
-- GRANT ROLE ML_ENGINEER TO USER YOUR_USERNAME;

-- Set default context
USE ROLE ML_ENGINEER;
USE DATABASE ML_JOBS_DEMO;
USE SCHEMA PUBLIC;
USE WAREHOUSE ML_WH;

-- Create file format for CSV data loading
CREATE OR REPLACE FILE FORMAT CSV_FORMAT
    TYPE = 'CSV'
    FIELD_DELIMITER = ','
    SKIP_HEADER = 1
    NULL_IF = ('NULL', 'null', '')
    EMPTY_FIELD_AS_NULL = TRUE
    FIELD_OPTIONALLY_ENCLOSED_BY = '"'
    TRIM_SPACE = TRUE
    ERROR_ON_COLUMN_COUNT_MISMATCH = FALSE
    REPLACE_INVALID_CHARACTERS = TRUE
    COMMENT = 'CSV file format for data loading';

-- Create stage for data files
CREATE OR REPLACE STAGE DATA_STAGE
    FILE_FORMAT = CSV_FORMAT
    COMMENT = 'Stage for uploading ML demo data files';

-- Display setup confirmation
SELECT 'Database ML_JOBS_DEMO created successfully' AS STATUS;
SELECT 'Schemas created: PUBLIC, FEATURE_STORE, MODEL_REGISTRY, MONITORING' AS STATUS;
SELECT 'Warehouse ML_WH created and configured' AS STATUS;
SELECT 'Role ML_ENGINEER created with appropriate permissions' AS STATUS;
SELECT 'File format and stage configured for data loading' AS STATUS;

-- Show current context
SELECT CURRENT_ROLE() AS CURRENT_ROLE,
       CURRENT_DATABASE() AS CURRENT_DATABASE,
       CURRENT_SCHEMA() AS CURRENT_SCHEMA,
       CURRENT_WAREHOUSE() AS CURRENT_WAREHOUSE;
