import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class ModelBuilder:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.model_results = {}
        
    def get_models(self):
        return {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=3)
        }
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        print("\n" + "="*60)
        print("Training and Evaluating Models")
        print("="*60)
        
        results = []
        
        for name, model in self.get_models().items():
            print(f"\nTraining {name}...")
            
            model.fit(X_train, y_train)
            self.models[name] = model
            
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
            
            result = {
                'Model': name,
                'Accuracy': accuracy,
                'ROC-AUC': roc_auc,
                'CV Mean': cv_scores.mean(),
                'CV Std': cv_scores.std()
            }
            results.append(result)
            self.model_results[name] = result
            
            print(f"Test Accuracy: {accuracy:.4f}")
            print(f"Test ROC-AUC: {roc_auc:.4f}")
            print(f"CV ROC-AUC: {cv_scores.mean():.4f}")
        
        results_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
        self.best_model_name = results_df.iloc[0]['Model']
        self.best_model = self.models[self.best_model_name]
        
        print("\n" + "="*60)
        print("Model Comparison")
        print("="*60)
        print(results_df.to_string(index=False))
        print(f"\nBest Model: {self.best_model_name}")
        
        return self.best_model
    
    def get_feature_importance(self, feature_names):
        if hasattr(self.best_model, 'feature_importances_'):
            importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': self.best_model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            print("\nTop 10 Feature Importance:")
            print(importance.head(10).to_string(index=False))
            return importance
        elif hasattr(self.best_model, 'coef_'):
            importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': np.abs(self.best_model.coef_[0])
            }).sort_values('Importance', ascending=False)
            
            print("\nTop 10 Feature Importance (Coefficients):")
            print(importance.head(10).to_string(index=False))
            return importance
        else:
            print("\nModel doesn't provide feature importance")
            return None
    
    def save_model(self, filepath='models/best_model.pkl'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.best_model, filepath)
        print(f"\nBest model saved to {filepath}")
        
    def load_model(self, filepath):
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model