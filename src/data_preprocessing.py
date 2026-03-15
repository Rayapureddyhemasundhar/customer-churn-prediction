import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import joblib
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.scaler = StandardScaler()
        self.numerical_cols = None
        self.categorical_cols = None
        
    def handle_missing_values(self, df):
        missing_cols = df.columns[df.isnull().any()].tolist()
        if missing_cols:
            for col in missing_cols:
                if df[col].dtype in ['int64', 'float64']:
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        return df
    
    def fix_total_charges(self, train, test):
        train['TotalCharges'] = pd.to_numeric(train['TotalCharges'], errors='coerce')
        test['TotalCharges'] = pd.to_numeric(test['TotalCharges'], errors='coerce')
        median_val = train['TotalCharges'].median()
        train['TotalCharges'].fillna(median_val, inplace=True)
        test['TotalCharges'].fillna(median_val, inplace=True)
        return train, test
    
    def frequency_encode(self, X, X_test, categorical_cols):
        for col in categorical_cols:
            freq = X[col].value_counts(normalize=True)
            X[col] = X[col].map(freq).astype('float32')
            X_test[col] = X_test[col].map(freq).fillna(0).astype('float32')
        return X, X_test
    
    def handle_outliers(self, df, columns):
        for col in columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            df[col] = df[col].clip(lower_bound, upper_bound)
        return df
    
    def fit_transform(self, df, target_col='churn'):
        print("\n" + "="*50)
        print("Starting Data Preprocessing")
        print("="*50)
        
        if 'customer_id' in df.columns:
            X = df.drop(columns=[target_col, 'customer_id'])
        else:
            X = df.drop(columns=[target_col])
        y = df[target_col]
        
        print(f"Features shape: {X.shape}")
        
        self.numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        X = self.handle_missing_values(X)
        X = self.handle_outliers(X, self.numerical_cols)
        
        X_encoded = X.copy()
        
        for col in self.categorical_cols:
            if X[col].nunique() == 2:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X[col])
                self.label_encoders[col] = le
        
        multi_cat_cols = [col for col in self.categorical_cols if X[col].nunique() > 2]
        if multi_cat_cols:
            onehot_encoded = self.onehot_encoder.fit_transform(X[multi_cat_cols])
            onehot_cols = self.onehot_encoder.get_feature_names_out(multi_cat_cols)
            onehot_df = pd.DataFrame(onehot_encoded, columns=onehot_cols, index=X.index)
            X_encoded = X_encoded.drop(columns=multi_cat_cols)
            X_encoded = pd.concat([X_encoded, onehot_df], axis=1)
        
        X_encoded[self.numerical_cols] = self.scaler.fit_transform(X_encoded[self.numerical_cols])
        
        print(f"Preprocessing complete")
        print(f"Final feature matrix shape: {X_encoded.shape}")
        
        return X_encoded, y
    
    def transform(self, df):
        X = df.drop(columns=['customer_id'] if 'customer_id' in df.columns else [])
        X = self.handle_missing_values(X)
        X = self.handle_outliers(X, self.numerical_cols)
        X_encoded = X.copy()
        
        for col, le in self.label_encoders.items():
            if col in X_encoded.columns:
                X_encoded[col] = le.transform(X_encoded[col])
        
        multi_cat_cols = [col for col in self.categorical_cols if col not in self.label_encoders.keys()]
        if multi_cat_cols and hasattr(self.onehot_encoder, 'categories_'):
            onehot_encoded = self.onehot_encoder.transform(X[multi_cat_cols])
            onehot_cols = self.onehot_encoder.get_feature_names_out(multi_cat_cols)
            onehot_df = pd.DataFrame(onehot_encoded, columns=onehot_cols, index=X.index)
            X_encoded = X_encoded.drop(columns=multi_cat_cols)
            X_encoded = pd.concat([X_encoded, onehot_df], axis=1)
        
        X_encoded[self.numerical_cols] = self.scaler.transform(X_encoded[self.numerical_cols])
        
        return X_encoded
    
    def save_preprocessor(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'label_encoders': self.label_encoders,
            'onehot_encoder': self.onehot_encoder,
            'scaler': self.scaler,
            'numerical_cols': self.numerical_cols,
            'categorical_cols': self.categorical_cols
        }, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        data = joblib.load(filepath)
        self.label_encoders = data['label_encoders']
        self.onehot_encoder = data['onehot_encoder']
        self.scaler = data['scaler']
        self.numerical_cols = data['numerical_cols']
        self.categorical_cols = data['categorical_cols']
        print(f"Preprocessor loaded from {filepath}")