import os
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import joblib

from utils import logger, PROCESSED_DATA_DIR, MODELS_DIR, save_object
from feature_engineering import build_feature_pipeline

def compare_vectorizers(df):
    """Compare TF-IDF and CountVectorizer using a fast Logistic Regression model."""
    logger.info("Comparing TF-IDF and CountVectorizer...")
    
    y = df['fraudulent'].values
    
    # 1. TF-IDF
    tfidf_preprocessor = build_feature_pipeline(vectorizer_type='tfidf')
    X_tfidf = tfidf_preprocessor.fit_transform(df)
    X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
    
    clf_tfidf = LogisticRegression(max_iter=1000, random_state=42)
    start = time.time()
    clf_tfidf.fit(X_train_t, y_train_t)
    tfidf_score = clf_tfidf.score(X_test_t, y_test_t)
    tfidf_time = time.time() - start
    logger.info(f"TF-IDF Vectorizer + Logistic Regression Score: {tfidf_score:.4f} (Time: {tfidf_time:.2f}s)")
    
    # 2. CountVectorizer
    count_preprocessor = build_feature_pipeline(vectorizer_type='count')
    X_count = count_preprocessor.fit_transform(df)
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_count, y, test_size=0.2, random_state=42)
    
    clf_count = LogisticRegression(max_iter=1000, random_state=42)
    start = time.time()
    clf_count.fit(X_train_c, y_train_c)
    count_score = clf_count.score(X_test_c, y_test_c)
    count_time = time.time() - start
    logger.info(f"CountVectorizer + Logistic Regression Score: {count_score:.4f} (Time: {count_time:.2f}s)")
    
    if tfidf_score >= count_score:
        logger.info("TF-IDF Vectorizer performed better or equal. Selecting TF-IDF.")
        return 'tfidf', tfidf_preprocessor
    else:
        logger.info("CountVectorizer performed better. Selecting CountVectorizer.")
        return 'count', count_preprocessor

def train_and_tune_models():
    """Train multiple classification models and tune them with GridSearchCV."""
    processed_path = os.path.join(PROCESSED_DATA_DIR, "processed_job_postings.csv")
    df = pd.read_csv(processed_path)
    df['cleaned_text'] = df['cleaned_text'].fillna("")
    
    # Compare and choose vectorizer
    best_vec_type, preprocessor = compare_vectorizers(df)
    
    # Apply selected preprocessor
    X = preprocessor.fit_transform(df)
    y = df['fraudulent'].values
    
    # Save the fitted preprocessor (acts as the vectorizer/encoder)
    save_object(preprocessor, "vectorizer.pkl")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Save train/test datasets for evaluation script
    joblib.dump(X_train, os.path.join(MODELS_DIR, "X_train.pkl"))
    joblib.dump(X_test, os.path.join(MODELS_DIR, "X_test.pkl"))
    joblib.dump(y_train, os.path.join(MODELS_DIR, "y_train.pkl"))
    joblib.dump(y_test, os.path.join(MODELS_DIR, "y_test.pkl"))
    
    # Define models and their parameter grids for GridSearchCV
    # We use small grids to ensure execution finishes fast but performs true hyperparameter tuning
    models_config = {
        'Logistic_Regression': {
            'model': LogisticRegression(max_iter=1000, random_state=42),
            'grid': {'C': [0.1, 1.0, 10.0]}
        },
        'Naive_Bayes': {
            'model': MultinomialNB(),
            'grid': {'alpha': [0.01, 0.1, 1.0]}
        },
        'Decision_Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'grid': {'max_depth': [10, 20, None]}
        },
        'Random_Forest': {
            'model': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
            'grid': {'max_depth': [10, 20, None]}
        },
        'SVM': {
            # LinearSVC is fast. We wrap it in CalibratedClassifierCV to get probabilities (needed for ROC AUC)
            'model': CalibratedClassifierCV(estimator=LinearSVC(max_iter=1000, random_state=42)),
            'grid': {'estimator__C': [0.1, 1.0]}
        },
        'Gradient_Boosting': {
            'model': GradientBoostingClassifier(n_estimators=50, random_state=42),
            'grid': {'max_depth': [3, 5]}
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(n_estimators=50, random_state=42, n_jobs=-1, eval_metric='logloss'),
            'grid': {'max_depth': [3, 5, 7]}
        }
    }
    
    results = {}
    
    for name, config in models_config.items():
        logger.info(f"Training and tuning model: {name}...")
        clf = config['model']
        grid = config['grid']
        
        # Train base model
        start_time = time.time()
        clf.fit(X_train, y_train)
        base_train_time = time.time() - start_time
        base_score = clf.score(X_test, y_test)
        logger.info(f"Base {name} accuracy: {base_score:.4f} (Fit time: {base_train_time:.2f}s)")
        
        # Grid Search Tuning
        logger.info(f"Running GridSearchCV for {name}...")
        grid_search = GridSearchCV(clf, grid, cv=3, scoring='f1', n_jobs=-1)
        start_time = time.time()
        grid_search.fit(X_train, y_train)
        tune_time = time.time() - start_time
        
        best_model = grid_search.best_estimator_
        best_score = best_model.score(X_test, y_test)
        logger.info(f"Tuned {name} accuracy: {best_score:.4f} (Best params: {grid_search.best_params_}, GridSearch time: {tune_time:.2f}s)")
        
        # Save both base and best models
        save_object(best_model, f"{name}_best.pkl")
        save_object(clf, f"{name}_base.pkl")
        
        results[name] = {
            'best_params': grid_search.best_params_,
            'base_score': base_score,
            'best_score': best_score,
            'tune_time': tune_time
        }
        
    save_object(results, "grid_search_results.pkl")
    logger.info("All models trained and saved successfully.")

if __name__ == "__main__":
    train_and_tune_models()
