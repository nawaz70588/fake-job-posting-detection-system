import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from utils import logger, PROCESSED_DATA_DIR

def build_feature_pipeline(vectorizer_type='tfidf', max_text_features=5000):
    """Build a ColumnTransformer that preprocesses text and categorical columns."""
    logger.info(f"Building feature pipeline with text vectorizer: {vectorizer_type}")
    
    # Text vectorizer
    if vectorizer_type == 'tfidf':
        text_transformer = TfidfVectorizer(max_features=max_text_features, ngram_range=(1, 2))
    elif vectorizer_type == 'count':
        text_transformer = CountVectorizer(max_features=max_text_features, ngram_range=(1, 2))
    else:
        raise ValueError(f"Unknown vectorizer_type: {vectorizer_type}")
        
    # Categorical encoder
    categorical_cols = [
        'employment_type', 
        'required_experience', 
        'required_education', 
        'industry', 
        'function'
    ]
    
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
    
    # Binary/Numerical columns to pass through
    binary_cols = ['telecommuting', 'has_company_logo', 'has_questions']
    
    # Combine using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', text_transformer, 'cleaned_text'),
            ('cat', categorical_transformer, categorical_cols),
            ('num', 'passthrough', binary_cols)
        ]
    )
    
    return preprocessor

if __name__ == "__main__":
    # Test loading preprocessed data and fitting a pipeline
    processed_path = os.path.join(PROCESSED_DATA_DIR, "processed_job_postings.csv")
    if os.path.exists(processed_path):
        df = pd.read_csv(processed_path)
        df['cleaned_text'] = df['cleaned_text'].fillna("")
        
        preprocessor = build_feature_pipeline(vectorizer_type='tfidf')
        X_transformed = preprocessor.fit_transform(df)
        logger.info(f"Feature transformation test successful. Output shape: {X_transformed.shape}")
    else:
        logger.error(f"Processed dataset not found at {processed_path}. Run preprocessing first.")
