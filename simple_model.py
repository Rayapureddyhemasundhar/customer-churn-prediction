import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("Simple Model Training")
print("="*60)

print("\nStep 1: Loading data...")
df = pd.read_csv('data/raw/customer_data.csv')

feature_cols = ['age', 'income', 'tenure_months', 'monthly_charges', 'total_charges', 
                'num_services', 'avg_monthly_usage', 'support_tickets', 'late_payments',
                'login_frequency', 'feature_usage_count', 'feedback_score']

df_encoded = pd.get_dummies(df, columns=['gender', 'marital_status', 'contract_type', 'payment_method'], drop_first=True)

X = df_encoded[feature_cols + [col for col in df_encoded.columns if col.startswith(('gender_', 'marital_status_', 'contract_type_', 'payment_method_'))]]
y = df['churn']

print(f"Features shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

print("\nStep 2: Training models...")

models = {
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
    'DecisionTree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5)
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'ROC-AUC': roc_auc
    })

print("\n" + "="*60)
print("Model Comparison")
print("="*60)
results_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
print(results_df.to_string(index=False))

print("\n" + "="*60)
print("Detailed Analysis of Best Model (RandomForest)")
print("="*60)

best_model = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"True Negatives: {cm[0,0]}")
print(f"False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}")
print(f"True Positives: {cm[1,1]}")

print("\nFeature Importance:")
importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

print(importance.to_string(index=False))

print("\n" + "="*60)
print("Model training complete")
print("="*60)