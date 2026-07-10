import os
import argparse
import pandas as pd
from utils import MODELS_DIR, load_object
from data_preprocessing import clean_text

def predict_job_status(title, description, requirements, company_profile, benefits,
                       employment_type="Unspecified", required_experience="Unspecified",
                       required_education="Unspecified", industry="Unspecified",
                       function="Unspecified", telecommuting=0, has_company_logo=0,
                       has_questions=0):
    """Predict whether a job posting is legitimate or fraudulent."""
    
    # 1. Load model and preprocessor (vectorizer)
    best_model = load_object("best_model.pkl")
    preprocessor = load_object("vectorizer.pkl")
    
    # 2. Combine and clean text fields
    combined = f"{title} {company_profile} {description} {requirements} {benefits}"
    cleaned = clean_text(combined)
    
    # 3. Create DataFrame matching the model's schema
    input_data = pd.DataFrame([{
        'cleaned_text': cleaned,
        'employment_type': employment_type,
        'required_experience': required_experience,
        'required_education': required_education,
        'industry': industry,
        'function': function,
        'telecommuting': int(telecommuting),
        'has_company_logo': int(has_company_logo),
        'has_questions': int(has_questions)
    }])
    
    # 4. Transform features
    X_transformed = preprocessor.transform(input_data)
    
    # 5. Run prediction
    prediction = best_model.predict(X_transformed)[0]
    
    if hasattr(best_model, "predict_proba"):
        probabilities = best_model.predict_proba(X_transformed)[0]
    else:
        # Fallback for models without proba
        probabilities = [1.0, 0.0] if prediction == 0 else [0.0, 1.0]
        
    return {
        'prediction': int(prediction),
        'legitimate_probability': float(probabilities[0]),
        'fraudulent_probability': float(probabilities[1])
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict whether a job posting is Legitimate or Fraudulent.")
    parser.add_argument('--title', type=str, required=True, help="Job Title")
    parser.add_argument('--description', type=str, required=True, help="Job Description")
    parser.add_argument('--requirements', type=str, default="", help="Job Requirements")
    parser.add_argument('--company_profile', type=str, default="", help="Company Profile")
    parser.add_argument('--benefits', type=str, default="", help="Job Benefits")
    
    # Optional arguments for structured features
    parser.add_argument('--employment_type', type=str, default="Unspecified")
    parser.add_argument('--required_experience', type=str, default="Unspecified")
    parser.add_argument('--required_education', type=str, default="Unspecified")
    parser.add_argument('--industry', type=str, default="Unspecified")
    parser.add_argument('--function', type=str, default="Unspecified")
    parser.add_argument('--telecommuting', type=int, default=0)
    parser.add_argument('--has_company_logo', type=int, default=0)
    parser.add_argument('--has_questions', type=int, default=0)
    
    args = parser.parse_args()
    
    res = predict_job_status(
        title=args.title,
        description=args.description,
        requirements=args.requirements,
        company_profile=args.company_profile,
        benefits=args.benefits,
        employment_type=args.employment_type,
        required_experience=args.required_experience,
        required_education=args.required_education,
        industry=args.industry,
        function=args.function,
        telecommuting=args.telecommuting,
        has_company_logo=args.has_company_logo,
        has_questions=args.has_questions
    )
    
    print("\n--- Prediction Results ---")
    if res['prediction'] == 1:
        print("Prediction: [FRAUDULENT] Fraudulent Job Posting")
        print(f"Confidence: {res['fraudulent_probability']*100:.2f}%")
    else:
        print("Prediction: [LEGITIMATE] Legitimate Job Posting")
        print(f"Confidence: {res['legitimate_probability']*100:.2f}%")
    print(f"Details - Legit: {res['legitimate_probability']*100:.2f}%, Fraud: {res['fraudulent_probability']*100:.2f}%")
