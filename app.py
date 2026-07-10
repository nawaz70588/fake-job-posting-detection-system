import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Import pipeline helpers
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_job_status
from explainability import get_shap_explanation, get_global_feature_importance
from utils import MODELS_DIR, RAW_CSV_PATH

# 1. Config & Styling
st.set_page_config(
    page_title="Fake Job Posting Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark theme and glassmorphic styling
custom_css = """
<style>
    /* Dark background and main styles */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f1f5f9;
        font-family: 'Outfit', 'Inter', 'Helvetica Neue', sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid #1e293b;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: #38bdf8 !important;
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 3rem;
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Card layouts */
    .premium-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
    }
    
    .premium-card-border {
        border-left: 5px solid #38bdf8;
    }
    
    .fraud-card {
        border-left: 5px solid #ef4444;
        background: rgba(239, 68, 68, 0.05);
    }
    
    .legit-card {
        border-left: 5px solid #22c55e;
        background: rgba(34, 197, 94, 0.05);
    }
    
    /* Interactive tags */
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #f8fafc;
        margin-top: 10px;
    }
    
    /* Input formatting */
    div[data-baseweb="select"], div[data-baseweb="input"], textarea {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
    }
    
    /* Submit button */
    .stButton>button {
        background: linear-gradient(135deg, #38bdf8 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 28px !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(56, 189, 248, 0.3) !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.5) !important;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# 2. Sidebar Navigation
st.sidebar.markdown("<h2 style='text-align: center; color: #38bdf8;'>🛡️ System Menu</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select a Dashboard page:",
    ["🏠 Home", "📊 Dataset Overview", "📈 EDA Dashboard", "🔍 Job Verification (Prediction)", "⚖️ Model Comparison", "ℹ️ About Project"]
)

# Load cached data helper
@st.cache_data
def get_dataset():
    if os.path.exists(RAW_CSV_PATH):
        return pd.read_csv(RAW_CSV_PATH)
    return None

# Load model comparison
@st.cache_data
def get_comparison():
    comp_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    if os.path.exists(comp_path):
        return pd.read_csv(comp_path)
    return None

df_raw = get_dataset()
df_comp = get_comparison()

# 3. Pages Implementation

# 🏠 HOME PAGE
if page == "🏠 Home":
    st.markdown("<h1 class='main-title'>Fake Job Posting Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.2rem; color: #94a3b8; margin-bottom: 2rem;'>An End-to-End AI-powered verification platform to protect applicants from online recruitment fraud.</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(
            """
            <div class='premium-card premium-card-border'>
                <h3>🎯 Project Objective</h3>
                <p style='color: #cbd5e1; font-size: 1rem; line-height: 1.6;'>
                    Online Recruitment Fraud (ORF) targets vulnerable job seekers to extract sensitive personal information, 
                    bank account data, or processing fees. This system implements a state-of-the-art Natural Language Processing 
                    and Machine Learning classifier to evaluate the authenticity of a job posting instantly.
                </p>
                <p style='color: #cbd5e1; font-size: 1rem; line-height: 1.6;'>
                    Using <b>textual content</b> (Title, Profile, Description, Requirements) and <b>structured metadata</b> 
                    (Education, Experience, Industry, Logo presence), the system outputs a probability score classifying the job as legitimate or fraudulent.
                </p>
            </div>
            """, unsafe_allow_html=True
        )
        
        st.markdown(
            """
            <div class='premium-card'>
                <h3>🛠️ System Pipeline Overview</h3>
                <ol style='color: #cbd5e1; margin-left: 20px; line-height: 1.8;'>
                    <li><b>Data Cleaning:</b> Lowercasing, HTML tag/URL removal, tokenization, lemmatization of combined fields.</li>
                    <li><b>Feature Engineering:</b> Text token features (CountVectorizer with bigrams) hstacked with one-hot encoded metadata.</li>
                    <li><b>Model Ensemble:</b> Evaluated 7 classifiers (Logistic Regression, Naive Bayes, Decision Tree, Random Forest, SVM, Gradient Boosting, XGBoost).</li>
                    <li><b>Tuned Classifier:</b> Tuned Logistic Regression model optimized using GridSearchCV.</li>
                    <li><b>Trust & Explainability:</b> Explaining local decisions in real time using SHAP.</li>
                </ol>
            </div>
            """, unsafe_allow_html=True
        )
        
    with col2:
        st.markdown(
            """
            <div class='premium-card' style='text-align: center; border: 1px solid rgba(56, 189, 248, 0.3);'>
                <h2 style='font-size: 5rem; margin: 0;'>🛡️</h2>
                <h3 style='margin-top: 10px;'>Verify Instantly</h3>
                <p style='color: #94a3b8; font-size: 0.95rem;'>Navigate to the verification page to test a job advertisement.</p>
                <br/>
                <h4 style='color: #818cf8;'>Key Metrics</h4>
                <div style='margin-top: 15px; border-top: 1px solid #334155; padding-top: 15px;'>
                    <span style='color: #94a3b8; font-size: 0.9rem;'>Classifier Accuracy</span>
                    <h2 style='color: #22c55e; margin: 0;'>98.41%</h2>
                </div>
                <div style='margin-top: 15px; border-top: 1px solid #334155; padding-top: 15px;'>
                    <span style='color: #94a3b8; font-size: 0.9rem;'>Class F1-Score</span>
                    <h2 style='color: #38bdf8; margin: 0;'>0.8299</h2>
                </div>
            </div>
            """, unsafe_allow_html=True
        )

# 📊 DATASET OVERVIEW PAGE
elif page == "📊 Dataset Overview":
    st.markdown("<h1>📊 Dataset Overview</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Descriptive overview of the EMSCAD Real / Fake Job Postings dataset.</p>", unsafe_allow_html=True)
    
    if df_raw is not None:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.write("### Raw Dataset Sample")
        st.dataframe(df_raw.head(100), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Dataset Shape & Summary")
            st.write(f"- **Total Postings:** {df_raw.shape[0]}")
            st.write(f"- **Total Features:** {df_raw.shape[1]}")
            st.write(f"- **Legitimate Postings (Class 0):** {len(df_raw[df_raw['fraudulent']==0])} ({len(df_raw[df_raw['fraudulent']==0])/len(df_raw)*100:.2f}%)")
            st.write(f"- **Fraudulent Postings (Class 1):** {len(df_raw[df_raw['fraudulent']==1])} ({len(df_raw[df_raw['fraudulent']==1])/len(df_raw)*100:.2f}%)")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Dataset Attributes Schema")
            schema_info = pd.DataFrame({
                'Field Type': df_raw.dtypes.astype(str),
                'Non-Null Count': df_raw.count(),
                'Null Count': df_raw.isnull().sum()
            })
            st.dataframe(schema_info, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.error("Dataset not found. Please run preprocessing first.")

# 📈 EDA DASHBOARD PAGE
elif page == "📈 EDA Dashboard":
    st.markdown("<h1>📈 Exploratory Data Analysis Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Statistical insights and patterns identified within the job postings dataset.</p>", unsafe_allow_html=True)
    
    img_dir = os.path.join(MODELS_DIR, "eda_images")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Imbalance & Heatmap", "🏢 Industry & Education", "🔍 Logo & Salary Flags", "☁️ Word Clouds"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Class Distribution Imbalance")
            img_p = os.path.join(img_dir, "class_imbalance.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Correlation Heatmap of Numeric Features")
            img_p = os.path.join(img_dir, "correlation_heatmap.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Top 10 Industries for Fraudulent Postings")
            img_p = os.path.join(img_dir, "top_fraud_industries.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Fraud Rate by Required Education Level")
            img_p = os.path.join(img_dir, "education_analysis.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Fraud Probability vs. Company Logo presence")
            img_p = os.path.join(img_dir, "logo_analysis.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Fraud Probability vs. Salary Range Specification")
            img_p = os.path.join(img_dir, "salary_analysis.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Word Cloud - Legitimate Postings")
            img_p = os.path.join(img_dir, "wordcloud_legitimate.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Word Cloud - Fraudulent Postings")
            img_p = os.path.join(img_dir, "wordcloud_fraudulent.png")
            if os.path.exists(img_p):
                st.image(img_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

# 🔍 JOB VERIFICATION (PREDICTION) PAGE
elif page == "🔍 Job Verification (Prediction)":
    st.markdown("<h1>🔍 Job Verification & Explainability</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Enter the details of a job posting below to verify its legitimacy using our trained model.</p>", unsafe_allow_html=True)
    
    # Input Form
    with st.form("job_prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Textual Job Data")
            title = st.text_input("Job Title", "Data Entry Specialist")
            company_profile = st.text_area("Company Profile", "A well-established financial services group serving clients globally.", height=100)
            description = st.text_area("Job Description", "We are looking for work-from-home data entry specialists to join our team. Earn $50/hour. Start immediately. High commission available. Apply today by submitting details.", height=150)
            requirements = st.text_area("Job Requirements", "Must have a personal laptop, high-speed internet, and a bank account for direct payments.", height=100)
            benefits = st.text_area("Job Benefits", "Flexible hours, work from home, weekly payments.", height=100)
            
        with col2:
            st.write("### Metadata & Flags")
            employment_type = st.selectbox("Employment Type", ["Unspecified", "Full-time", "Part-time", "Contract", "Temporary", "Other"])
            required_experience = st.selectbox("Required Experience", ["Unspecified", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive", "Internship"])
            required_education = st.selectbox("Required Education", ["Unspecified", "High School or equivalent", "Bachelor's Degree", "Master's Degree", "Doctorate", "Associate Degree"])
            
            # Default options or type in
            industry = st.text_input("Industry Sector", "Unspecified")
            function = st.text_input("Job Function", "Unspecified")
            
            # Binary checks
            has_company_logo = st.checkbox("Posting Has Company Logo", value=False)
            has_questions = st.checkbox("Posting Has Questionnaire", value=False)
            telecommuting = st.checkbox("Is Telecommuting/Remote", value=True)
            
        submit = st.form_submit_button("Verify Job Posting")
        
    if submit:
        # Run prediction
        with st.spinner("Analyzing text patterns and metadata structure..."):
            res = predict_job_status(
                title=title,
                description=description,
                requirements=requirements,
                company_profile=company_profile,
                benefits=benefits,
                employment_type=employment_type,
                required_experience=required_experience,
                required_education=required_education,
                industry=industry,
                function=function,
                telecommuting=int(telecommuting),
                has_company_logo=int(has_company_logo),
                has_questions=int(has_questions)
            )
            
        # Display Prediction Results in customized containers
        pred_label = res['prediction']
        legit_prob = res['legitimate_probability']
        fraud_prob = res['fraudulent_probability']
        
        st.write("## Analysis Results")
        
        col_res1, col_res2 = st.columns([1, 1])
        
        with col_res1:
            if pred_label == 1:
                st.markdown(
                    f"""
                    <div class='premium-card fraud-card'>
                        <h2 style='color: #ef4444 !important; margin: 0;'>⚠️ Flagged as Fraudulent</h2>
                        <p style='color: #cbd5e1; margin-top: 10px;'>This job posting exhibits typical patterns of recruitment scams.</p>
                        <div class='metric-value' style='color: #ef4444;'>{fraud_prob*100:.1f}% Confidence</div>
                    </div>
                    """, unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class='premium-card legit-card'>
                        <h2 style='color: #22c55e !important; margin: 0;'>✅ Classified as Legitimate</h2>
                        <p style='color: #cbd5e1; margin-top: 10px;'>This job posting appears to be standard and authentic.</p>
                        <div class='metric-value' style='color: #22c55e;'>{legit_prob*100:.1f}% Confidence</div>
                    </div>
                    """, unsafe_allow_html=True
                )
                
            # Details block
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Probability Breakdown")
            chart_data = pd.DataFrame({
                'Class': ['Legitimate', 'Fraudulent'],
                'Probability (%)': [legit_prob * 100, fraud_prob * 100]
            })
            fig, ax = plt.subplots(figsize=(6, 2.5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#0f172a')
            sns.barplot(x='Probability (%)', y='Class', data=chart_data, palette=['#22c55e', '#ef4444'], ax=ax)
            ax.set_xlim(0, 100)
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.set_title("Probability Distribution", color='white')
            st.pyplot(fig)
            plt.close()
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_res2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### 🧠 SHAP Local Explainability")
            st.write("Feature contribution values explaining this specific prediction:")
            
            # Build dataframe for explanation
            input_df = pd.DataFrame([{
                'cleaned_text': title + " " + company_profile + " " + description + " " + requirements + " " + benefits,
                'employment_type': employment_type,
                'required_experience': required_experience,
                'required_education': required_education,
                'industry': industry,
                'function': function,
                'telecommuting': int(telecommuting),
                'has_company_logo': int(has_company_logo),
                'has_questions': int(has_questions)
            }])
            
            try:
                shap_df, base_val = get_shap_explanation(input_df)
                
                # Show plot of top 10 contributing features
                top_shap = shap_df.head(10)
                
                if not top_shap.empty:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    fig.patch.set_facecolor('#0f172a')
                    ax.set_facecolor('#0f172a')
                    # Color bar based on sign of SHAP value
                    colors = ['#ef4444' if v > 0 else '#22c55e' for v in top_shap['SHAP_Value']]
                    sns.barplot(x='SHAP_Value', y='Feature_Clean', data=top_shap, palette=colors, ax=ax)
                    ax.tick_params(colors='white')
                    ax.xaxis.label.set_color('white')
                    ax.yaxis.label.set_color('white')
                    ax.set_title("Top 10 Feature Contributions (SHAP Values)", color='white')
                    ax.set_xlabel("Contribution to Fraud Prediction")
                    st.pyplot(fig)
                    plt.close()
                    
                    st.info("🔴 Red bars push towards Fraudulent classification. 🟢 Green bars pull towards Legitimate.")
                else:
                    st.write("No strong features contributed.")
            except Exception as e:
                st.error(f"Error calculating SHAP explainability: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

# ⚖️ MODEL COMPARISON PAGE
elif page == "⚖️ Model Comparison":
    st.markdown("<h1>⚖️ Model Comparison</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Performance comparison across multiple machine learning models trained on the dataset.</p>", unsafe_allow_html=True)
    
    if df_comp is not None:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.write("### Model Performance Metrics Table")
        st.dataframe(df_comp, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### ROC Curves Comparison")
            roc_img = os.path.join(MODELS_DIR, "roc_curves.png")
            if os.path.exists(roc_img):
                st.image(roc_img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
            st.write("### Precision-Recall Curves Comparison")
            pr_img = os.path.join(MODELS_DIR, "pr_curves.png")
            if os.path.exists(pr_img):
                st.image(pr_img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.write("### 🏆 Global Feature Importance (Top Features across the best model)")
        
        try:
            glob_imp = get_global_feature_importance(15)
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#0f172a')
            sns.barplot(x='Importance', y='Feature_Clean', data=glob_imp, palette='coolwarm', ax=ax)
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.set_title("Global Feature Importance / Coefficient Coefficients", color='white')
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.error(f"Could not load global importances: {e}")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.error("Model metrics not found. Run evaluation script first.")

# ℹ️ ABOUT PROJECT PAGE
elif page == "ℹ️ About Project":
    st.markdown("<h1>ℹ️ About Fake Job Posting Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<div class='premium-card premium-card-border'>", unsafe_allow_html=True)
    st.write("### Project Submission details")
    st.write("- **Project Title:** Fake Job Posting Detection System")
    st.write("- **Internship Submission Category:** AI/ML Final Year Internship Project")
    st.write("- **Author:** Anti Gravity AI Coding Platform & User Pair-Programming")
    st.write("- **Date:** July 2026")
    
    st.write("### Methodology Summary")
    st.write("""
    Recruitment fraud detection requires high-quality NLP representation due to the heavy reliance on semantic description text. 
    Combining multiple text fields (Title, Company Profile, Description, Requirements, Benefits) provides a complete feature map. 
    CountVectorizer is used to vectorize the text, which is then joined with one-hot encoded metadata.
    Logistic Regression (Tuned) serves as our production-grade model due to its speed, regularization, and excellent performance (0.83 F1-score on highly imbalanced targets).
    """)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
    st.write("### Download Project Report")
    
    report_path = os.path.join(os.path.dirname(__file__), "report.pdf")
    if os.path.exists(report_path):
        with open(report_path, "rb") as f:
            pdf_data = f.read()
        st.download_button(
            label="📄 Download Complete PDF Project Report",
            data=pdf_data,
            file_name="Fake_Job_Posting_Detection_Report.pdf",
            mime="application/pdf"
        )
    else:
        st.write("Report PDF not found. Ensure `generate_report.py` has run successfully.")
    st.markdown("</div>", unsafe_allow_html=True)
