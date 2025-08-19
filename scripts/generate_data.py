"""
Data generation script for Customer Churn ML Jobs Demo

This script generates realistic customer churn data for demonstrating
Snowflake ML Jobs capabilities.
"""

import pandas as pd
import numpy as np
from typing import Tuple
import click
from pathlib import Path
import sys
import os

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_CONFIG, MODEL_CONFIG

class CustomerChurnDataGenerator:
    """Generate realistic customer churn data for ML demonstration."""
    
    def __init__(self, n_customers: int = 10000, seed: int = 42):
        self.n_customers = n_customers
        self.seed = seed
        np.random.seed(seed)
        
    def generate_demographics(self) -> pd.DataFrame:
        """Generate customer demographic information."""
        data = {
            'CUSTOMER_ID': [f'CUST_{i:06d}' for i in range(1, self.n_customers + 1)],
            'SENIOR_CITIZEN': np.random.choice([0, 1], self.n_customers, p=[0.84, 0.16]),
            'PARTNER': np.random.choice([0, 1], self.n_customers, p=[0.52, 0.48]),
            'DEPENDENTS': np.random.choice([0, 1], self.n_customers, p=[0.70, 0.30]),
            'TENURE': np.random.exponential(scale=24, size=self.n_customers).astype(int),
        }
        
        # Clip tenure to reasonable bounds
        data['TENURE'] = np.clip(data['TENURE'], 1, 72)
        
        return pd.DataFrame(data)
    
    def generate_services(self) -> pd.DataFrame:
        """Generate service subscription information."""
        data = {
            'CUSTOMER_ID': [f'CUST_{i:06d}' for i in range(1, self.n_customers + 1)],
            'PHONE_SERVICE': np.random.choice([0, 1], self.n_customers, p=[0.1, 0.9]),
            'MULTIPLE_LINES': np.random.choice([0, 1], self.n_customers, p=[0.5, 0.5]),
            'INTERNET_SERVICE': np.random.choice(
                ['No', 'DSL', 'Fiber optic'], 
                self.n_customers, 
                p=[0.21, 0.34, 0.45]
            ),
            'ONLINE_SECURITY': np.random.choice([0, 1], self.n_customers, p=[0.5, 0.5]),
            'ONLINE_BACKUP': np.random.choice([0, 1], self.n_customers, p=[0.64, 0.36]),
            'DEVICE_PROTECTION': np.random.choice([0, 1], self.n_customers, p=[0.66, 0.34]),
            'TECH_SUPPORT': np.random.choice([0, 1], self.n_customers, p=[0.51, 0.49]),
            'STREAMING_TV': np.random.choice([0, 1], self.n_customers, p=[0.6, 0.4]),
            'STREAMING_MOVIES': np.random.choice([0, 1], self.n_customers, p=[0.6, 0.4]),
        }
        
        return pd.DataFrame(data)
    
    def generate_contracts(self) -> pd.DataFrame:
        """Generate contract and billing information."""
        contract_types = ['Month-to-month', 'One year', 'Two year']
        payment_methods = ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
        
        data = {
            'CUSTOMER_ID': [f'CUST_{i:06d}' for i in range(1, self.n_customers + 1)],
            'CONTRACT_LENGTH': np.random.choice(
                contract_types, 
                self.n_customers, 
                p=[0.55, 0.21, 0.24]
            ),
            'PAPERLESS_BILLING': np.random.choice([0, 1], self.n_customers, p=[0.4, 0.6]),
            'PAYMENT_METHOD': np.random.choice(
                payment_methods, 
                self.n_customers, 
                p=[0.34, 0.23, 0.22, 0.21]
            ),
        }
        
        return pd.DataFrame(data)
    
    def generate_charges(self, demographics: pd.DataFrame, services: pd.DataFrame, 
                        contracts: pd.DataFrame) -> pd.DataFrame:
        """Generate monthly and total charges based on services."""
        
        # Base charges
        base_charges = np.random.normal(20, 5, self.n_customers)
        
        # Add charges for services
        service_charges = np.zeros(self.n_customers)
        
        # Internet service premiums
        fiber_mask = services['INTERNET_SERVICE'] == 'Fiber optic'
        dsl_mask = services['INTERNET_SERVICE'] == 'DSL'
        service_charges[fiber_mask] += np.random.normal(50, 10, fiber_mask.sum())
        service_charges[dsl_mask] += np.random.normal(35, 8, dsl_mask.sum())
        
        # Additional service premiums
        for service in ['ONLINE_SECURITY', 'ONLINE_BACKUP', 'DEVICE_PROTECTION', 
                       'TECH_SUPPORT', 'STREAMING_TV', 'STREAMING_MOVIES']:
            mask = services[service] == 1
            service_charges[mask] += np.random.normal(10, 3, mask.sum())
        
        monthly_charges = base_charges + service_charges
        monthly_charges = np.clip(monthly_charges, 18.25, 118.75)
        
        # Calculate total charges based on tenure
        total_charges = monthly_charges * demographics['TENURE']
        
        # Add some noise to total charges (accounting for price changes over time)
        total_charges *= np.random.normal(1.0, 0.1, self.n_customers)
        total_charges = np.clip(total_charges, 0, None)
        
        data = {
            'CUSTOMER_ID': demographics['CUSTOMER_ID'],
            'MONTHLY_CHARGES': np.round(monthly_charges, 2),
            'TOTAL_CHARGES': np.round(total_charges, 2)
        }
        
        return pd.DataFrame(data)
    
    def generate_churn_labels(self, complete_data: pd.DataFrame) -> pd.DataFrame:
        """Generate churn labels based on realistic patterns."""
        
        # Base churn probability
        churn_prob = np.full(self.n_customers, 0.1)
        
        # Tenure effect (newer customers more likely to churn)
        churn_prob += np.where(complete_data['TENURE'] <= 12, 0.3, 0)
        churn_prob += np.where(complete_data['TENURE'] <= 6, 0.2, 0)
        
        # Contract length effect
        churn_prob += np.where(complete_data['CONTRACT_LENGTH'] == 'Month-to-month', 0.25, 0)
        churn_prob -= np.where(complete_data['CONTRACT_LENGTH'] == 'Two year', 0.15, 0)
        
        # Payment method effect
        churn_prob += np.where(complete_data['PAYMENT_METHOD'] == 'Electronic check', 0.1, 0)
        
        # Internet service effect (Fiber optic users might churn due to high costs)
        churn_prob += np.where(complete_data['INTERNET_SERVICE'] == 'Fiber optic', 0.05, 0)
        
        # High charges effect
        high_charges_threshold = complete_data['MONTHLY_CHARGES'].quantile(0.8)
        churn_prob += np.where(complete_data['MONTHLY_CHARGES'] > high_charges_threshold, 0.15, 0)
        
        # Senior citizen effect
        churn_prob += np.where(complete_data['SENIOR_CITIZEN'] == 1, 0.05, 0)
        
        # Services effect (more services = less churn)
        service_count = (
            complete_data['ONLINE_SECURITY'] + complete_data['ONLINE_BACKUP'] + 
            complete_data['DEVICE_PROTECTION'] + complete_data['TECH_SUPPORT'] + 
            complete_data['STREAMING_TV'] + complete_data['STREAMING_MOVIES']
        )
        churn_prob -= service_count * 0.02
        
        # Clip probabilities
        churn_prob = np.clip(churn_prob, 0.01, 0.9)
        
        # Generate churn labels
        churn = np.random.binomial(1, churn_prob, self.n_customers)
        
        data = {
            'CUSTOMER_ID': complete_data['CUSTOMER_ID'],
            'CHURN': churn,
            'CHURN_PROBABILITY': np.round(churn_prob, 3)
        }
        
        return pd.DataFrame(data)
    
    def generate_complete_dataset(self) -> pd.DataFrame:
        """Generate complete customer churn dataset."""
        print(f"Generating {self.n_customers} customer records...")
        
        # Generate individual components
        demographics = self.generate_demographics()
        services = self.generate_services()
        contracts = self.generate_contracts()
        
        # Merge data
        complete_data = demographics.merge(services, on='CUSTOMER_ID')
        complete_data = complete_data.merge(contracts, on='CUSTOMER_ID')
        
        # Generate charges
        charges = self.generate_charges(demographics, services, contracts)
        complete_data = complete_data.merge(charges, on='CUSTOMER_ID')
        
        # Generate churn labels
        churn_labels = self.generate_churn_labels(complete_data)
        complete_data = complete_data.merge(churn_labels, on='CUSTOMER_ID')
        
        print(f"Generated dataset with churn rate: {complete_data['CHURN'].mean():.2%}")
        
        return complete_data
    
    def split_dataset(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train, validation, and test sets."""
        
        # Shuffle data
        data = data.sample(frac=1, random_state=self.seed).reset_index(drop=True)
        
        n_total = len(data)
        n_train = int(n_total * DATA_CONFIG['train_split'])
        n_val = int(n_total * DATA_CONFIG['validation_split'])
        
        train_data = data[:n_train].copy()
        val_data = data[n_train:n_train + n_val].copy()
        test_data = data[n_train + n_val:].copy()
        
        print(f"Split dataset:")
        print(f"  Training: {len(train_data):,} records ({len(train_data)/n_total:.1%})")
        print(f"  Validation: {len(val_data):,} records ({len(val_data)/n_total:.1%})")
        print(f"  Test: {len(test_data):,} records ({len(test_data)/n_total:.1%})")
        
        return train_data, val_data, test_data


@click.command()
@click.option('--n-customers', default=DATA_CONFIG['n_customers'], 
              help='Number of customers to generate')
@click.option('--output-dir', default='../data', 
              help='Output directory for generated data files')
@click.option('--seed', default=DATA_CONFIG['seed'], 
              help='Random seed for reproducibility')
@click.option('--split/--no-split', default=True,
              help='Whether to split data into train/val/test sets')
def main(n_customers: int, output_dir: str, seed: int, split: bool):
    """Generate customer churn dataset for ML Jobs demo."""
    
    # Setup output directory
    output_path = Path(__file__).parent / output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate data
    generator = CustomerChurnDataGenerator(n_customers=n_customers, seed=seed)
    data = generator.generate_complete_dataset()
    
    if split:
        # Split and save datasets
        train_data, val_data, test_data = generator.split_dataset(data)
        
        train_data.to_csv(output_path / 'customer_churn_train.csv', index=False)
        val_data.to_csv(output_path / 'customer_churn_validation.csv', index=False)
        test_data.to_csv(output_path / 'customer_churn_test.csv', index=False)
        
        print(f"\nSaved split datasets to {output_path}/")
        print(f"  - customer_churn_train.csv ({len(train_data):,} records)")
        print(f"  - customer_churn_validation.csv ({len(val_data):,} records)")
        print(f"  - customer_churn_test.csv ({len(test_data):,} records)")
    else:
        # Save complete dataset
        data.to_csv(output_path / 'customer_churn_complete.csv', index=False)
        print(f"\nSaved complete dataset to {output_path}/customer_churn_complete.csv ({len(data):,} records)")
    
    # Display dataset summary
    print(f"\nDataset Summary:")
    print(f"Total Customers: {len(data):,}")
    print(f"Churn Rate: {data['CHURN'].mean():.2%}")
    print(f"Average Tenure: {data['TENURE'].mean():.1f} months")
    print(f"Average Monthly Charges: ${data['MONTHLY_CHARGES'].mean():.2f}")
    print(f"Average Total Charges: ${data['TOTAL_CHARGES'].mean():.2f}")
    
    print(f"\nContract Distribution:")
    contract_dist = data['CONTRACT_LENGTH'].value_counts(normalize=True)
    for contract, pct in contract_dist.items():
        print(f"  {contract}: {pct:.1%}")


if __name__ == '__main__':
    main()
