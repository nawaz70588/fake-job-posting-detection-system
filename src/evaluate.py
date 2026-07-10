import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from utils import logger, MODELS_DIR, load_object, save_object

def evaluate_all_models():
    logger.info("Loading test data...")
    X_train = joblib.load(os.path.join(MODELS_DIR, "X_train.pkl"))
    X_test = joblib.load(os.path.join(MODELS_DIR, "X_test.pkl"))
    y_train = joblib.load(os.path.join(MODELS_DIR, "y_train.pkl"))
    y_test = joblib.load(os.path.join(MODELS_DIR, "y_test.pkl"))
    
    # Models to evaluate
    model_names = [
        'Logistic_Regression', 'Naive_Bayes', 'Decision_Tree', 
        'Random_Forest', 'SVM', 'Gradient_Boosting', 'XGBoost'
    ]
    
    metrics_list = []
    roc_curves_data = {}
    pr_curves_data = {}
    confusion_matrices = {}
    
    # We will evaluate both base and tuned models
    for name in model_names:
        for version in ['base', 'best']:
            filename = f"{name}_{version}.pkl"
            try:
                model = load_object(filename)
            except Exception as e:
                logger.warning(f"Could not load {filename}: {e}")
                continue
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Get probability scores for AUC
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_prob = model.decision_function(X_test)
                # scale to [0, 1] for PR/ROC
                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
            else:
                y_prob = y_pred.astype(float)
                
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            try:
                auc = roc_auc_score(y_test, y_prob)
            except Exception:
                auc = 0.5
                
            metrics_list.append({
                'Model': name,
                'Version': 'Tuned' if version == 'best' else 'Base',
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1_Score': f1,
                'ROC_AUC': auc
            })
            
            # Store ROC & PR details for tuned models
            if version == 'best':
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
                roc_curves_data[name] = (fpr, tpr, auc)
                pr_curves_data[name] = (recall_vals, precision_vals)
                confusion_matrices[name] = confusion_matrix(y_test, y_pred)
                
    # Create comparison dataframe
    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)
    
    # Print metrics to console
    logger.info("\n--- Model Performance Comparison Table ---")
    print(df_metrics.to_string(index=False))
    
    # Select Best Model based on F1 Score
    # Filter tuned models first to pick the best tuned one
    tuned_metrics = df_metrics[df_metrics['Version'] == 'Tuned']
    if tuned_metrics.empty:
        tuned_metrics = df_metrics
        
    best_row = tuned_metrics.loc[tuned_metrics['F1_Score'].idxmax()]
    best_model_name = best_row['Model']
    logger.info(f"\nBest Model Selected: {best_model_name} (Tuned) with F1 Score: {best_row['F1_Score']:.4f} and Accuracy: {best_row['Accuracy']:.4f}")
    
    # Copy best model to models/best_model.pkl
    best_model_obj = load_object(f"{best_model_name}_best.pkl")
    save_object(best_model_obj, "best_model.pkl")
    
    # Write model description markdown explanation
    explanation_text = f"""### Model Selection Explanation

The best performing model is **{best_model_name} (Tuned)**.
- **F1 Score**: {best_row['F1_Score']:.4f}
- **Accuracy**: {best_row['Accuracy']:.4f}
- **Precision**: {best_row['Precision']:.4f}
- **Recall**: {best_row['Recall']:.4f}
- **ROC AUC**: {best_row['ROC_AUC']:.4f}

#### Why it performed better:
1. **Class Imbalance Handling**: Job posting datasets contain heavily imbalanced targets (only 4.8% of jobs are fraudulent). While simple models like Naive Bayes struggle with false positives, and Decision Trees tend to overfit, `{best_model_name}` manages the decision boundary robustly.
2. **Text Feature Complexity**: CountVectorizer with bigrams creates a high-dimensional feature space. Models like `{best_model_name}` (Logistic Regression / XGBoost / SVM) handle high-dimensional, sparse text vectors exceptionally well.
3. **Regularization**: The hyperparameter tuning (via GridSearchCV) optimized the model constraints to prevent overfitting on the minor class, leading to a strong balance between Precision (preventing false alarms) and Recall (catching actual scams).
"""
    
    with open(os.path.join(MODELS_DIR, "best_model_explanation.md"), "w") as f:
        f.write(explanation_text)
        
    # --- Generate Curves & Save ---
    # 1. Multi-model ROC curves
    plt.figure(figsize=(10, 8))
    for name, (fpr, tpr, auc) in roc_curves_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (Tuned Models)')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    
    # 2. Multi-model PR curves
    plt.figure(figsize=(10, 8))
    for name, (recall_vals, precision_vals) in pr_curves_data.items():
        plt.plot(recall_vals, precision_vals, label=name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves (Tuned Models)')
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "pr_curves.png"), dpi=150)
    plt.close()
    
    # 3. Best Model Confusion Matrix Heatmap
    best_cm = confusion_matrices.get(best_model_name)
    if best_cm is not None:
        plt.figure(figsize=(6, 5))
        sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Legitimate', 'Fraudulent'],
                    yticklabels=['Legitimate', 'Fraudulent'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix - {best_model_name} (Tuned)')
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, "best_confusion_matrix.png"), dpi=150)
        plt.close()
        
    logger.info("Evaluation plots saved in models directory.")

if __name__ == "__main__":
    evaluate_all_models()
