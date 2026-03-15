import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.models import ModelBuilder

def plot_results(y_test, y_pred, y_pred_proba, model_name):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('models/model_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Graph saved to: models/model_evaluation.png")

def main():
    print("="*70)
    print("CUSTOMER CHURN PREDICTION - MACHINE LEARNING PROJECT")
    print("="*70)
    
    print("\nStep 1: Loading Data")
    print("-" * 40)
    df = pd.read_csv('data/raw/customer_data.csv')
    print(f"Data loaded successfully")
    print(f"Shape: {df.shape}")
    print(f"Churn Rate: {df['churn'].mean():.2%}")
    
    print("\nStep 2: Data Preprocessing")
    print("-" * 40)
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_col='churn')
    print(f"Preprocessed features shape: {X.shape}")
    
    preprocessor.save_preprocessor('models/preprocessor.pkl')
    
    print("\nStep 3: Train-Test Split")
    print("-" * 40)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    print("\nStep 4: Feature Engineering")
    print("-" * 40)
    feature_engineer = FeatureEngineer()
    X_train_eng = feature_engineer.fit_transform(X_train, y_train)
    X_test_eng = feature_engineer.transform(X_test)
    print(f"Features after engineering: {X_train_eng.shape[1]}")
    
    print("\nStep 5: Model Building and Evaluation")
    print("-" * 40)
    model_builder = ModelBuilder()
    best_model = model_builder.train_and_evaluate(
        X_train_eng, X_test_eng, y_train, y_test
    )
    
    print("\nStep 6: Feature Importance Analysis")
    print("-" * 40)
    feature_names = X_train_eng.columns.tolist()
    importance_df = model_builder.get_feature_importance(feature_names)
    
    print("\nStep 7: Generating Visualizations")
    print("-" * 40)
    y_pred = best_model.predict(X_test_eng)
    y_pred_proba = best_model.predict_proba(X_test_eng)[:, 1]
    
    plot_results(y_test, y_pred, y_pred_proba, model_builder.best_model_name)
    
    print("\nStep 8: Saving Model and Results")
    print("-" * 40)
    model_builder.save_model('models/best_model.pkl')
    
    predictions_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred,
        'Probability': y_pred_proba
    })
    predictions_df.to_csv('models/predictions.csv', index=False)
    print("Predictions saved to models/predictions.csv")
    
    if importance_df is not None:
        importance_df.to_csv('models/feature_importance.csv', index=False)
        print("Feature importance saved to models/feature_importance.csv")
    
    print("\n" + "="*70)
    print("PROJECT SUMMARY")
    print("="*70)
    
    best_results = model_builder.model_results[model_builder.best_model_name]
    print(f"""
    Data Processing:
       Total samples: {len(df)}
       Features after preprocessing: 23
       Features after engineering: {X_train_eng.shape[1]}
    
    Best Model: {model_builder.best_model_name}
    
    Performance Metrics:
       Test Accuracy: {best_results['Accuracy']:.4f}
       Test ROC-AUC: {best_results['ROC-AUC']:.4f}
       Cross-Validation ROC-AUC: {best_results['CV Mean']:.4f} 
    
    Model saved to: models/best_model.pkl
    """)
    print("="*70)

if __name__ == "__main__":
    main()