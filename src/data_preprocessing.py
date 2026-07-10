import pandas as pd
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from utils import logger, RAW_CSV_PATH, PROCESSED_DATA_DIR, download_dataset

# Initialize NLTK objects
try:
    STOPWORDS = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    STOPWORDS = set(stopwords.words('english'))

LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """Clean raw text string: lowercase, remove punctuation, HTML, URLs, stopwords, tokenize, lemmatize."""
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase text
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 3. Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # 4. Remove punctuation (replace with space to keep words separate)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # 5. Tokenization
    tokens = word_tokenize(text)
    
    # 6. Remove stopwords, filter out non-alphabetic/numeric tokens, and Lemmatize
    cleaned_tokens = [
        LEMMATIZER.lemmatize(token) 
        for token in tokens 
        if token not in STOPWORDS and len(token) > 1
    ]
    
    return " ".join(cleaned_tokens)

def preprocess_dataframe(df):
    """Preprocess the whole job postings DataFrame."""
    logger.info("Starting DataFrame preprocessing...")
    
    # Remove duplicate rows
    initial_shape = df.shape
    df = df.drop_duplicates()
    logger.info(f"Removed duplicates: {initial_shape[0] - df.shape[0]} rows dropped.")
    
    # Text columns to combine
    text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    
    # Fill NaN values in text columns with empty strings
    for col in text_cols:
        df[col] = df[col].fillna("")
        
    # Combine text columns into one feature
    logger.info("Combining text columns...")
    df['combined_text'] = (
        df['title'] + " " + 
        df['company_profile'] + " " + 
        df['description'] + " " + 
        df['requirements'] + " " + 
        df['benefits']
    )
    
    # Clean combined text
    logger.info("Cleaning combined text columns (lemmatization & stopword removal)...")
    df['cleaned_text'] = df['combined_text'].apply(clean_text)
    
    # Handle missing values in structured features
    structured_cols = [
        'location', 'department', 'salary_range', 'employment_type', 
        'required_experience', 'required_education', 'industry', 'function'
    ]
    for col in structured_cols:
        df[col] = df[col].fillna("Unspecified")
        
    # Standardize numerical binary features
    binary_cols = ['telecommuting', 'has_company_logo', 'has_questions']
    for col in binary_cols:
        df[col] = df[col].fillna(0).astype(int)
        
    logger.info("Preprocessing completed successfully.")
    return df

if __name__ == "__main__":
    # Ensure raw dataset is present
    raw_path = download_dataset()
    
    # Load dataset
    logger.info(f"Loading raw dataset from {raw_path}")
    raw_df = pd.read_csv(raw_path)
    
    # Preprocess
    processed_df = preprocess_dataframe(raw_df)
    
    # Save processed dataframe
    output_path = os.path.join(PROCESSED_DATA_DIR, "processed_job_postings.csv")
    processed_df.to_csv(output_path, index=False)
    logger.info(f"Processed dataset saved to {output_path}")
