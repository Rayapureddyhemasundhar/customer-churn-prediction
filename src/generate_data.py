import numpy as np
import pandas as pd
import os

def generate_customer_data(n_samples=10000):
    np.random.seed(42)
    
    data = {
        'customer_id': range(1000, 1000 + n_samples),
        'age': np.random.randint(18, 70, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'income': np.random.normal(50000, 15000, n_samples),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], n_samples),
        'tenure_months': np.random.randint(1, 72, n_samples),
        'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.3, 0.2]),
        'payment_method': np.random.choice(['Electronic', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
        'monthly_charges': np.random.uniform(20, 120, n_samples),
        'total_charges': np.random.uniform(100, 8000, n_samples),
        'num_services': np.random.randint(1, 8, n_samples),
        'avg_monthly_usage': np.random.uniform(0, 500, n_samples),
        'support_tickets': np.random.poisson(2, n_samples),
        'late_payments': np.random.poisson(1, n_samples),
        'login_frequency': np.random.randint(0, 30, n_samples),
        'feature_usage_count': np.random.randint(0, 20, n_samples),
        'feedback_score': np.random.uniform(1, 5, n_samples).round(1)
    }
    
    df = pd.DataFrame(data)
    
    churn_probability = (
        (df['tenure_months'] < 12) * 0.3 +
        (df['contract_type'] == 'Month-to-month') * 0.2 +
        (df['support_tickets'] > 5) * 0.25 +
        (df['late_payments'] > 2) * 0.15 +
        (df['feedback_score'] < 2.5) * 0.2 +
        (df['login_frequency'] < 5) * 0.1
    )
    
    churn_probability += np.random.uniform(-0.1, 0.1, n_samples)
    churn_probability = np.clip(churn_probability, 0, 1)
    
    df['churn'] = np.random.binomial(1, churn_probability)
    
    return df

if __name__ == "__main__":
    print("Generating customer data...")
    df = generate_customer_data(10000)
    
    os.makedirs('data/raw', exist_ok=True)
    
    df.to_csv('data/raw/customer_data.csv', index=False)
    print(f"Dataset generated successfully")
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print(f"Saved to: data/raw/customer_data.csv")