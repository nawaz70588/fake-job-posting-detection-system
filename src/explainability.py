import os
import numpy as np
import pandas as pd
import shap
import joblib
from utils import MODELS_DIR, load_object

def get_shap_explanation(input_df):
    """Generate SHAP local explanation for a single job posting prediction."""
    # 1. Load objects
    model = load_object("best_model.pkl")
    preprocessor = load_object("vectorizer.pkl")
    
    # 2. Load background training data for SHAP baseline
    X_train_path = os.path.join(MODELS_DIR, "X_train.pkl")
    if not os.path.exists(X_train_path):
        raise FileNotFoundError(f"Training data not found at {X_train_path}. Run training first.")
        
    X_train = joblib.load(X_train_path)
    
    # 3. Transform the single instance input
    X_instance = preprocessor.transform(input_df)
    
    # 4. Dense representation for SHAP compatibility
    if hasattr(X_instance, "toarray"):
        X_instance_dense = X_instance.toarray()
    else:
        X_instance_dense = X_instance
        
    # Get a representative background sample (100 rows)
    if hasattr(X_train, "toarray"):
        X_background = X_train[:100].toarray()
    else:
        X_background = X_train[:100]
        
    # 5. Initialize Explainer
    # Since our best model is Logistic Regression, we use LinearExplainer which is fast and exact
    # If the model is XGBoost or Random Forest, we can use TreeExplainer
    model_classname = model.__class__.__name__
    
    if "Logistic" in model_classname or "SVC" in model_classname or "Linear" in model_classname:
        explainer = shap.LinearExplainer(model, X_background)
    elif "Forest" in model_classname or "Tree" in model_classname or "XGB" in model_classname:
        explainer = shap.TreeExplainer(model, data=X_background)
    else:
        explainer = shap.Explainer(model, X_background)
        
    # 6. Compute SHAP values
    shap_values = explainer(X_instance_dense)
    
    # 7. Map to feature names
    feature_names = preprocessor.get_feature_names_out()
    
    # 8. Organize into a sorted DataFrame of contributions
    # shap_values.values shape is (1, n_features) or (n_features,)
    contribs = shap_values.values[0] if len(shap_values.values.shape) > 1 else shap_values.values
    
    df_contribs = pd.DataFrame({
        'Feature': feature_names,
        'SHAP_Value': contribs,
        'Abs_SHAP': np.abs(contribs)
    })
    
    # Clean up feature names for display
    # ColumnTransformer feature names look like: text__cleaned_text_word or cat__industry_Unspecified or num__has_company_logo
    def clean_name(name):
        if name.startswith("text__"):
            return name.replace("text__", "Text: ")
        elif name.startswith("cat__"):
            return name.replace("cat__", "Category: ")
        elif name.startswith("num__"):
            return name.replace("num__", "Numerical: ")
        return name
        
    df_contribs['Feature_Clean'] = df_contribs['Feature'].apply(clean_name)
    
    # Filter to features that actually contributed (non-zero SHAP value)
    df_contribs = df_contribs[df_contribs['SHAP_Value'] != 0]
    df_contribs = df_contribs.sort_values(by='Abs_SHAP', ascending=False)
    
    return df_contribs, shap_values.base_values[0] if hasattr(shap_values.base_values, "__len__") else shap_values.base_values

def get_global_feature_importance(top_n=20):
    """Get the global feature importance from the best model (using coefficients or feature importances)."""
    model = load_object("best_model.pkl")
    preprocessor = load_object("vectorizer.pkl")
    feature_names = preprocessor.get_feature_names_out()
    
    model_classname = model.__class__.__name__
    
    if hasattr(model, "coef_"):
        # For Logistic Regression / SVM
        # coef_ shape might be (1, n_features) or (n_features,)
        coefs = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
        df_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': coefs,
            'Abs_Importance': np.abs(coefs)
        }).sort_values(by='Abs_Importance', ascending=False)
    elif hasattr(model, "feature_importances_"):
        # For Trees / Forest / XGBoost
        importances = model.feature_importances_
        df_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances,
            'Abs_Importance': importances
        }).sort_values(by='Importance', ascending=False)
    else:
        # Fallback
        df_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': np.zeros(len(feature_names)),
            'Abs_Importance': np.zeros(len(feature_names))
        })
        
    def clean_name(name):
        if name.startswith("text__"):
            return name.replace("text__", "Text: ")
        elif name.startswith("cat__"):
            return name.replace("cat__", "Category: ")
        elif name.startswith("num__"):
            return name.replace("num__", "Numerical: ")
        return name
        
    df_imp['Feature_Clean'] = df_imp['Feature'].apply(clean_name)
    return df_imp.head(top_n)

if __name__ == "__main__":
    # Test global feature importance
    importance = get_global_feature_importance(10)
    print("\n--- Top 10 Global Features by Coefficient / Importance ---")
    print(importance[['Feature_Clean', 'Importance']].to_string(index=False))
