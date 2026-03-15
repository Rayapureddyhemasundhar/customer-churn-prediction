import pandas as pd
import numpy as np
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    def __init__(self):
        self.engineered_features = []
        
    def create_interaction_features(self, X):
        print("Creating interaction features...")
        X_new = X.copy()
        
        if 'tenure_months' in X.columns and 'monthly_charges' in X.columns:
            X_new['tenure_x_monthly'] = X['tenure_months'] * X['monthly_charges']
            self.engineered_features.append('tenure_x_monthly')
        
        if 'total_charges' in X.columns and 'tenure_months' in X.columns:
            X_new['charge_ratio'] = X['total_charges'] / (X['tenure_months'] + 1)
            self.engineered_features.append('charge_ratio')
        
        feature_pairs = [
            ('support_tickets', 'late_payments'),
            ('age', 'income'),
            ('login_frequency', 'feature_usage_count')
        ]
        
        interaction_count = 2
        for feat1, feat2 in feature_pairs:
            if feat1 in X.columns and feat2 in X.columns:
                interaction_name = f"{feat1}_x_{feat2}"
                X_new[interaction_name] = X[feat1] * X[feat2]
                self.engineered_features.append(interaction_name)
                interaction_count += 1
                print(f"Created: {interaction_name}")
        
        print(f"Created {interaction_count} interaction features")
        return X_new
    
    def create_ngram_features(self, X):
        print("Creating n-gram features...")
        bigram_cols = []
        
        categorical_cols = ['gender', 'marital_status', 'contract_type', 'payment_method']
        valid_cats = []
        
        for col in categorical_cols:
            if col in X.columns:
                valid_cats.append(col)
                print(f"Found column: {col}")
            else:
                print(f"Column not found: {col}")
        
        if len(valid_cats) < 2:
            print("Not enough categorical columns for n-gram features")
            return X, bigram_cols
        
        print(f"Using categorical columns: {valid_cats}")
        
        for c1, c2 in combinations(valid_cats, 2):
            col_name = f"bg_{c1}_{c2}"
            X[col_name] = (X[c1].astype(str) + "_" + X[c2].astype(str)).astype('category')
            bigram_cols.append(col_name)
            self.engineered_features.append(col_name)
            print(f"Created: {col_name}")
        
        print(f"Created {len(bigram_cols)} n-gram features")
        return X, bigram_cols
    
    def create_aggregate_features(self, X):
        print("Creating aggregate features...")
        X_new = X.copy()
        agg_count = 0
        
        if 'total_charges' in X.columns and 'tenure_months' in X.columns:
            X_new['avg_charge_per_month'] = X['total_charges'] / (X['tenure_months'] + 1)
            self.engineered_features.append('avg_charge_per_month')
            agg_count += 1
            print("Created: avg_charge_per_month")
        
        if 'support_tickets' in X.columns and 'tenure_months' in X.columns:
            X_new['tickets_per_month'] = X['support_tickets'] / (X['tenure_months'] + 1)
            self.engineered_features.append('tickets_per_month')
            agg_count += 1
            print("Created: tickets_per_month")
        
        risk_components = []
        if 'late_payments' in X.columns:
            X_new['late_payments_score'] = X['late_payments'] * 0.3
            risk_components.append('late_payments_score')
            agg_count += 1
        
        if 'support_tickets' in X.columns:
            X_new['support_tickets_score'] = X['support_tickets'] * 0.3
            risk_components.append('support_tickets_score')
            agg_count += 1
        
        if 'feedback_score' in X.columns:
            X_new['feedback_score_risk'] = (5 - X['feedback_score']) * 0.4
            risk_components.append('feedback_score_risk')
            agg_count += 1
        
        if risk_components:
            X_new['risk_score'] = sum(X_new[col] for col in risk_components)
            self.engineered_features.append('risk_score')
            print("Created: risk_score")
        
        if 'tenure_months' in X.columns:
            X_new['tenure_category'] = pd.cut(
                X['tenure_months'], 
                bins=[0, 6, 12, 24, 48, 100], 
                labels=['0-6mo', '6-12mo', '1-2yr', '2-4yr', '4+yr']
            )
            self.engineered_features.append('tenure_category')
            agg_count += 1
            print("Created: tenure_category")
        
        if 'monthly_charges' in X.columns and 'income' in X.columns:
            X_new['charges_to_income_ratio'] = X['monthly_charges'] / (X['income']/1000)
            agg_count += 1
            print("Created: charges_to_income_ratio")
        
        if 'support_tickets' in X.columns and 'feedback_score' in X.columns:
            X_new['support_feedback_interaction'] = X['support_tickets'] * (5 - X['feedback_score'])
            agg_count += 1
            print("Created: support_feedback_interaction")
        
        if 'tenure_months' in X.columns:
            X_new['is_new_customer'] = (X['tenure_months'] < 6).astype(int)
            X_new['is_long_term'] = (X['tenure_months'] > 24).astype(int)
            agg_count += 2
            print("Created: is_new_customer, is_long_term")
        
        if 'monthly_charges' in X.columns and 'tenure_months' in X.columns:
            X_new['charges_per_tenure'] = X['monthly_charges'] / (X['tenure_months'] + 1)
            agg_count += 1
            print("Created: charges_per_tenure")
        
        if 'support_tickets' in X.columns and 'late_payments' in X.columns:
            X_new['problem_score'] = X['support_tickets'] + X['late_payments']
            agg_count += 1
            print("Created: problem_score")
        
        print(f"Created {agg_count} aggregate features")
        return X_new
    
    def fit_transform(self, X, y=None):
        print("\n" + "="*50)
        print("Starting Feature Engineering")
        print("="*50)
        
        original_columns = X.columns.tolist()
        original_shape = X.shape
        print(f"Initial features: {original_shape[1]}")
        
        X = self.create_interaction_features(X)
        X = self.create_aggregate_features(X)
        
        X, bigram_cols = self.create_ngram_features(X)
        
        categorical_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()
        if len(categorical_cols) > 0:
            print(f"One-hot encoding categorical features: {categorical_cols}")
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
            new_cols = [col for col in X.columns if col not in original_columns]
            print(f"Added {len(new_cols)} dummy features")
        
        print("Skipping PCA to preserve all features")
        print(f"Feature engineering complete")
        print(f"Final features: {X.shape[1]} (from {original_shape[1]})")
        print(f"Shape: {X.shape}")
        
        return X
    
    def transform(self, X):
        print("\n" + "="*50)
        print("Applying Feature Engineering to New Data")
        print("="*50)
        
        X = self.create_interaction_features(X)
        X = self.create_aggregate_features(X)
        
        X, _ = self.create_ngram_features(X)
        
        categorical_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()
        if len(categorical_cols) > 0:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        print(f"Feature engineering complete")
        print(f"Final features: {X.shape[1]}")
        
        return X