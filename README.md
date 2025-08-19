# 🚀 Snowflake ML Jobs Demo: Customer Churn Prediction

A comprehensive demonstration of **Snowflake ML Jobs** capabilities showcasing the complete machine learning lifecycle from data engineering to model deployment and monitoring. This project demonstrates how to build, deploy, and monitor production ML systems using Snowflake's native ML platform.

## 🎯 Overview

This demo implements a customer churn prediction system that demonstrates:

- **Feature Engineering** with Snowflake's data processing capabilities
- **Model Training** using multiple algorithms (XGBoost, LightGBM, Random Forest)
- **Model Registry** for versioning and lifecycle management
- **Model Deployment** with real-time and batch inference
- **ML Monitoring** for data drift and performance tracking
- **Interactive Dashboard** for visualization and management

## 🏗️ Architecture

```mermaid
graph TD
    A[Data Generation] --> B[Feature Store]
    B --> C[Model Training]
    C --> D[Model Registry]
    D --> E[Model Deployment]
    E --> F[Inference Services]
    F --> G[Monitoring & Alerting]
    G --> H[Dashboard]
    
    B --> I[Feature Engineering Pipeline]
    C --> J[Experiment Tracking]
    E --> K[Real-time Inference]
    E --> L[Batch Inference]
    G --> M[Data Drift Detection]
    G --> N[Performance Monitoring]
```

## 🎨 Key Features

### 📊 Data & Feature Engineering
- **Synthetic Data Generation**: Creates realistic customer churn dataset with 10,000+ records
- **Advanced Feature Engineering**: 15+ engineered features including behavioral, demographic, and financial indicators
- **Feature Store Management**: Centralized feature repository with versioning and lineage tracking
- **Data Quality Validation**: Automated data quality checks and validation pipelines

### 🤖 Model Development
- **Multi-Algorithm Training**: Supports XGBoost, LightGBM, and Random Forest
- **Automated Hyperparameter Tuning**: Optimized model configurations
- **Experiment Tracking**: Complete model lifecycle management with performance metrics
- **Model Comparison**: Side-by-side algorithm performance analysis

### 🚀 Deployment & Inference
- **Real-time Inference**: Snowflake UDFs for low-latency predictions
- **Batch Processing**: Scalable batch inference pipelines
- **A/B Testing Ready**: Infrastructure for model comparison in production
- **Auto-scaling**: Elastic compute resources based on demand

### 📈 Monitoring & Observability
- **Data Drift Detection**: Statistical drift monitoring for key features
- **Model Performance Tracking**: Continuous performance evaluation
- **Automated Alerting**: Proactive notifications for issues
- **Business Metrics**: Customer-focused KPIs and insights

### 🎛️ Interactive Dashboard
- **Real-time Visualization**: Live monitoring and analytics
- **Model Management**: Deploy, promote, and retire models
- **Inference Testing**: Interactive prediction interface
- **Performance Analytics**: Comprehensive reporting and insights

## 🚀 Quick Start

### Prerequisites

- **Snowflake Account** with appropriate permissions
- **Python 3.8+** with pip
- **Snowflake ML** functions enabled
- **Compute resources** (warehouse or compute pool)

### Installation

1. **Clone and navigate to the project**:
   ```bash
   cd /path/to/your/projects
   git clone <repository-url>  # Or copy the project files
   cd snowflake-ml-jobs-demo
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Snowflake connection**:
   ```bash
   cp .env.template .env
   # Edit .env with your Snowflake credentials
   ```

   Required environment variables:
   ```env
   SNOWFLAKE_ACCOUNT=your_account_identifier
   SNOWFLAKE_USER=your_username
   SNOWFLAKE_PASSWORD=your_password
   SNOWFLAKE_WAREHOUSE=COMPUTE_WH
   SNOWFLAKE_DATABASE=ML_JOBS_DEMO
   SNOWFLAKE_SCHEMA=PUBLIC
   SNOWFLAKE_ROLE=your_role
   ```

4. **Set up Snowflake database**:
   ```bash
   # Execute SQL scripts in order:
   snowsql -f sql/00_setup_database.sql
   snowsql -f sql/01_create_tables.sql
   snowsql -f sql/02_load_data.sql
   ```

5. **Run the ML pipeline**:
   ```bash
   # Generate sample data
   python scripts/generate_data.py --n-customers 10000
   
   # Create features
   python scripts/feature_engineering.py
   
   # Train models
   python scripts/ml_training.py --register-best
   
   # Deploy best model
   python scripts/model_deployment.py
   
   # Setup monitoring
   python scripts/ml_monitoring.py
   ```

6. **Launch the dashboard**:
   ```bash
   streamlit run streamlit_app.py
   ```

## 📁 Project Structure

```
snowflake-ml-jobs-demo/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration management
├── .env.template               # Environment template
├── streamlit_app.py            # Interactive dashboard
├── 
├── scripts/                    # ML pipeline scripts
│   ├── generate_data.py        # Data generation
│   ├── feature_engineering.py  # Feature pipeline
│   ├── ml_training.py          # Model training
│   ├── model_deployment.py     # Model deployment
│   └── ml_monitoring.py        # Monitoring system
├── 
├── sql/                        # Snowflake SQL scripts
│   ├── 00_setup_database.sql   # Database setup
│   ├── 01_create_tables.sql    # Table creation
│   └── 02_load_data.sql        # Data loading
├── 
├── data/                       # Generated data files
│   ├── customer_churn_train.csv
│   ├── customer_churn_validation.csv
│   └── customer_churn_test.csv
└── 
└── notebooks/                  # Jupyter notebooks (optional)
    └── exploratory_analysis.ipynb
```

## 🛠️ Detailed Usage

### Data Generation

Generate realistic customer churn data:

```bash
# Generate default dataset (10,000 customers)
python scripts/generate_data.py

# Generate custom dataset
python scripts/generate_data.py --n-customers 50000 --seed 123

# Generate without train/test split
python scripts/generate_data.py --no-split
```

**Output**: CSV files with realistic customer data including demographics, services, contracts, and churn labels.

### Feature Engineering

Create advanced features for ML training:

```bash
# Run complete feature engineering pipeline
python scripts/feature_engineering.py

# Validate existing features only
python scripts/feature_engineering.py --validate-only

# Verbose output
python scripts/feature_engineering.py --verbose
```

**Features Created**:
- Demographic features (age groups, family status)
- Financial features (normalized charges, value segments)
- Service features (service counts, premium indicators)
- Contract features (risk scoring, payment methods)
- Behavioral features (tenure groups, risk flags)

### Model Training

Train and compare multiple ML algorithms:

```bash
# Train all algorithms and register best model
python scripts/ml_training.py --register-best

# Train specific algorithm
python scripts/ml_training.py --algorithm xgboost

# Verbose training output
python scripts/ml_training.py --verbose
```

**Algorithms Supported**:
- **XGBoost**: Gradient boosting with optimized hyperparameters
- **LightGBM**: Fast gradient boosting with categorical support
- **Random Forest**: Ensemble method with feature importance

### Model Deployment

Deploy models for production inference:

```bash
# Deploy production model
python scripts/model_deployment.py

# Test inference endpoints
python scripts/model_deployment.py --test-inference

# Verbose deployment output
python scripts/model_deployment.py --verbose
```

**Deployment Features**:
- Snowflake UDF creation for real-time inference
- Batch inference views and procedures
- Model serving infrastructure
- Performance monitoring setup

### ML Monitoring

Monitor deployed models for performance and drift:

```bash
# Full monitoring analysis
python scripts/ml_monitoring.py --save-report

# Data drift analysis only
python scripts/ml_monitoring.py --drift-only

# Model performance monitoring only
python scripts/ml_monitoring.py --performance-only
```

**Monitoring Capabilities**:
- Statistical data drift detection
- Model performance degradation tracking
- Prediction pattern analysis
- Automated alerting system

## 📊 Dashboard Features

The Streamlit dashboard provides:

### 🏠 Overview
- Key metrics and KPIs
- ML pipeline status
- Recent prediction activity
- Quick action buttons

### 📊 Data & Features
- Feature store summary
- Customer segmentation analysis
- Feature distribution visualization
- Engineering pipeline details

### 🤖 Model Performance
- Algorithm comparison charts
- Detailed metrics tables
- Production model status
- Performance trends

### 🚀 Inference
- Real-time prediction demo
- Interactive feature input
- Batch inference results
- Prediction trend analysis

### 📈 Monitoring
- Data drift alerts and visualization
- Model performance tracking
- Automated alert summary
- System health dashboard

### ⚙️ ML Jobs Pipeline
- Complete workflow overview
- Pipeline stage details
- Snowflake ML Jobs benefits
- Getting started guide

## 🎯 Key ML Use Cases Demonstrated

### 1. Feature Store Management
- **Centralized Features**: Single source of truth for ML features
- **Feature Versioning**: Track feature evolution and lineage
- **Reusability**: Share features across multiple models
- **Consistency**: Ensure training/inference feature consistency

### 2. Model Lifecycle Management
- **Experiment Tracking**: Compare model performance and configurations
- **Model Registry**: Centralized model storage and versioning
- **Automated Deployment**: Seamless promotion from staging to production
- **Rollback Capabilities**: Quick reversion to previous model versions

### 3. Production ML Operations
- **Scalable Inference**: Handle varying prediction loads
- **Real-time Serving**: Low-latency prediction endpoints
- **Batch Processing**: Large-scale batch inference jobs
- **A/B Testing**: Compare model performance in production

### 4. ML Observability
- **Data Quality Monitoring**: Track data distribution changes
- **Model Drift Detection**: Identify performance degradation
- **Business Impact Tracking**: Monitor model business value
- **Automated Alerting**: Proactive issue notification

## 🔧 Configuration

### Snowflake Settings

Adjust settings in `config.py`:

```python
# Snowflake configuration
SNOWFLAKE_CONFIG = {
    'warehouse': 'ML_WH',           # ML workload warehouse
    'database': 'ML_JOBS_DEMO',     # Demo database
    'schema': 'PUBLIC',             # Default schema
    # ... other settings
}

# ML Jobs configuration
ML_CONFIG = {
    'feature_store_schema': 'FEATURE_STORE',
    'model_registry_schema': 'MODEL_REGISTRY',
    'compute_pool': 'ML_POOL',      # For ML Jobs
    # ... other settings
}
```

### Model Configuration

Customize model hyperparameters:

```python
MODEL_CONFIG = {
    'algorithms': {
        'xgboost': {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8
        },
        # ... other algorithms
    }
}
```

### Monitoring Thresholds

Adjust monitoring sensitivity:

```python
MONITORING_CONFIG = {
    'data_drift_threshold': 0.1,          # Drift alert threshold
    'model_performance_threshold': 0.8,    # Performance threshold
    'monitoring_frequency': 'HOURLY',      # Check frequency
    # ... other settings
}
```

## 📈 Performance & Scalability

### Compute Resources

The demo is designed to scale with your Snowflake resources:

- **Warehouse Sizing**: Adjust based on data volume and processing needs
- **Auto-scaling**: Automatic resource adjustment for varying workloads
- **Compute Pools**: Dedicated resources for ML Jobs (if available)
- **Parallel Processing**: Leverage Snowflake's parallel architecture

### Optimization Tips

1. **Warehouse Management**:
   ```sql
   -- Optimize warehouse for ML workloads
   ALTER WAREHOUSE ML_WH SET 
       AUTO_SUSPEND = 60
       AUTO_RESUME = TRUE
       MIN_CLUSTER_COUNT = 1
       MAX_CLUSTER_COUNT = 3;
   ```

2. **Query Optimization**:
   - Use appropriate indexes and clustering keys
   - Leverage Snowflake's automatic query optimization
   - Monitor query performance with QUERY_HISTORY

3. **Data Organization**:
   - Partition large tables by date or customer segments
   - Use appropriate data types for storage efficiency
   - Implement data retention policies

## 🔒 Security & Governance

### Access Control

The demo implements role-based access:

```sql
-- ML Engineer role with appropriate permissions
CREATE ROLE ML_ENGINEER;
GRANT USAGE ON DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
GRANT CREATE TABLE ON ALL SCHEMAS IN DATABASE ML_JOBS_DEMO TO ROLE ML_ENGINEER;
-- ... other permissions
```

### Data Governance

- **Audit Trails**: Track all model training and deployment activities
- **Data Lineage**: Understand feature dependencies and transformations
- **Compliance**: Built-in compliance with data governance policies
- **Privacy Protection**: Secure handling of sensitive customer data

### Best Practices

1. **Credential Management**:
   - Use environment variables for credentials
   - Implement key rotation policies
   - Never commit credentials to version control

2. **Network Security**:
   - Configure Snowflake network policies
   - Use private endpoints where possible
   - Implement IP whitelisting

3. **Data Classification**:
   - Tag sensitive data appropriately
   - Implement masking policies for PII
   - Monitor data access patterns

## 🧪 Testing & Validation

### Model Validation

The demo includes comprehensive model validation:

- **Cross-validation**: K-fold validation for robust performance estimates
- **Holdout Testing**: Separate test set for unbiased evaluation
- **Statistical Tests**: Significance testing for model comparison
- **Business Metrics**: Customer-focused success metrics

### Data Quality Tests

Automated data quality validation:

```python
# Example data quality checks
def validate_data(df):
    assert df['customer_id'].nunique() == len(df)  # Unique customers
    assert df['churn'].isin([0, 1]).all()          # Valid labels
    assert df['monthly_charges'].min() > 0         # Positive charges
    # ... other checks
```

### Integration Testing

Test the complete ML pipeline:

```bash
# Run integration tests
python -m pytest tests/ -v

# Test specific components
python -m pytest tests/test_feature_engineering.py
python -m pytest tests/test_model_training.py
```

## 🚀 Advanced Features

### Experiment Tracking

Advanced experiment management:

- **Hyperparameter Optimization**: Automated tuning with Optuna or similar
- **Model Comparison**: Statistical significance testing
- **Reproducibility**: Seed management and environment versioning
- **Collaboration**: Team-based experiment sharing

### Model Interpretability

Understanding model decisions:

- **Feature Importance**: SHAP and permutation importance
- **Model Explanations**: Local and global interpretability
- **Fairness Metrics**: Bias detection and mitigation
- **Regulatory Compliance**: Explainable AI for compliance

### Advanced Monitoring

Enhanced monitoring capabilities:

- **Concept Drift**: Detect changes in target distribution
- **Performance Segmentation**: Monitor across customer segments
- **Causal Analysis**: Understand root causes of drift
- **Predictive Alerting**: Forecast potential issues

## 🤝 Contributing

### Development Setup

1. **Fork the repository** and clone your fork
2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```
3. **Install development dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # If available
   ```
4. **Run tests** before making changes:
   ```bash
   python -m pytest tests/
   ```

### Contribution Guidelines

- Follow PEP 8 style guidelines
- Add tests for new functionality
- Update documentation for changes
- Use meaningful commit messages
- Create pull requests for review

## 📚 Additional Resources

### Snowflake ML Documentation
- [Snowflake ML Quickstart](https://quickstarts.snowflake.com/guide/end-to-end-ml-workflow/)
- [Snowflake ML Python API](https://docs.snowflake.com/en/developer-guide/snowpark-ml/index)
- [Model Registry Guide](https://docs.snowflake.com/en/developer-guide/snowpark-ml/model-registry)

### Learning Resources
- [Customer Churn Analysis Fundamentals](https://en.wikipedia.org/wiki/Customer_attrition)
- [MLOps Best Practices](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Feature Store Concepts](https://www.featurestore.org/)

### Community
- [Snowflake Community](https://community.snowflake.com/)
- [Snowflake ML GitHub Examples](https://github.com/Snowflake-Labs/)
- [Data Science and ML Blog Posts](https://www.snowflake.com/blog/topic/data-science-machine-learning/)

## 🐛 Troubleshooting

### Common Issues

1. **Connection Errors**:
   ```
   Error: Failed to connect to Snowflake
   Solution: Check credentials in .env file and network connectivity
   ```

2. **Permission Errors**:
   ```
   Error: Insufficient privileges
   Solution: Ensure your role has necessary permissions (see sql/00_setup_database.sql)
   ```

3. **Data Loading Issues**:
   ```
   Error: File not found or cannot be loaded
   Solution: Verify data files exist and check file format configuration
   ```

4. **Model Training Failures**:
   ```
   Error: Out of memory or timeout
   Solution: Increase warehouse size or reduce dataset size for testing
   ```

### Performance Issues

- **Slow Queries**: Check warehouse size and query optimization
- **High Costs**: Monitor credit usage and implement auto-suspend
- **Memory Errors**: Increase warehouse size or optimize data processing

### Getting Help

1. **Check the documentation** and examples
2. **Search existing issues** in the repository
3. **Create a detailed issue** with error messages and context
4. **Join the Snowflake community** for broader support

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Snowflake Team** for the excellent ML platform and documentation
- **Open Source Community** for the ML libraries and tools used
- **Data Science Community** for best practices and methodologies
- **Contributors** who help improve this demo

## 📞 Support

For questions, issues, or contributions:

- **GitHub Issues**: Create an issue for bugs or feature requests
- **Discussions**: Use GitHub Discussions for questions and ideas
- **Snowflake Community**: Post in the Snowflake Community forums
- **Documentation**: Refer to this README and inline code documentation

---

**🚀 Happy ML Engineering with Snowflake ML Jobs!**

This demo provides a comprehensive foundation for building production ML systems using Snowflake's native capabilities. Use it as a starting point for your own ML projects and customize it to fit your specific use cases and requirements.
