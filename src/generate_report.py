import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from utils import logger, PROJECT_ROOT, MODELS_DIR

def build_pdf():
    pdf_path = os.path.join(PROJECT_ROOT, "report.pdf")
    logger.info(f"Generating PDF report at {pdf_path}...")
    
    # 1. Setup Document
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    # 2. Setup Styles
    styles = getSampleStyleSheet()
    
    # Custom Palette
    primary_color = colors.HexColor("#1A365D")   # Dark Navy
    secondary_color = colors.HexColor("#2B6CB0") # Medium Blue
    text_color = colors.HexColor("#2D3748")      # Charcoal
    light_bg = colors.HexColor("#F7FAFC")        # Soft Grey
    accent_color = colors.HexColor("#E53E3E")    # Red
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=primary_color,
        spaceAfter=15,
        alignment=1 # Centered
    )
    
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=12,
        leading=16,
        textColor=secondary_color,
        spaceAfter=30,
        alignment=1 # Centered
    )
    
    h1_style = ParagraphStyle(
        'SecH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=primary_color,
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'SecH2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=secondary_color,
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=text_color,
        spaceAfter=8
    )
    
    bullet_style = ParagraphStyle(
        'BulletDark',
        parent=styles['Bullet'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=text_color,
        spaceAfter=4,
        bulletIndent=10,
        leftIndent=20
    )
    
    table_text = ParagraphStyle(
        'TableTxt',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=text_color
    )
    
    table_header = ParagraphStyle(
        'TableHead',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=colors.white
    )
    
    story = []
    
    # ------------------ COVER PAGE / HEADER ------------------
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("Fake Job Posting Detection System", title_style))
    story.append(Paragraph("A Complete End-to-End Machine Learning System for Online Recruitment Fraud Detection", subtitle_style))
    story.append(Paragraph("<b>Submission Type:</b> Final Year AI/ML Internship Project Submission<br/>"
                           "<b>Date:</b> July 2026<br/>"
                           "<b>Tech Stack:</b> Python, Scikit-learn, XGBoost, Streamlit, SHAP, NLTK, ReportLab", ParagraphStyle('Meta', parent=body_style, alignment=1)))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("<hr color='#2B6CB0' width='100%'/>", body_style))
    story.append(Spacer(1, 0.2 * inch))
    
    # ------------------ SECTION 1: INTRODUCTION ------------------
    story.append(Paragraph("1. Introduction & Problem Statement", h1_style))
    story.append(Paragraph(
        "Online recruitment fraud (ORF) has become a severe issue in the digital era. Fraudulent actors post fake job advertisements to harvest personal data, steal money through application fees, or scam job seekers into phishing schemes. The Aegean Employment Scam Dataset (EMSCAD) provides a platform to build classifiers to detect scams.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Objective:</b> Develop an automated ML system that classifies job postings as either Legitimate (0) or Fraudulent (1) based on a combination of textual data (title, company profile, description, requirements, benefits) and structured metadata (employment type, education, experience, industry, function, and binary indicators like logo presence).",
        body_style
    ))
    
    # ------------------ SECTION 2: DATASET OVERVIEW ------------------
    story.append(Paragraph("2. Dataset & Exploratory Data Analysis (EDA)", h1_style))
    story.append(Paragraph(
        "The dataset contains 17,880 observations with 18 columns. The key challenge is a severe class imbalance: only 866 (4.8%) of the job postings are fraudulent, while 17,014 (95.2%) are legitimate.",
        body_style
    ))
    
    # Add Class Imbalance Image
    class_img_path = os.path.join(MODELS_DIR, "eda_images", "class_imbalance.png")
    if os.path.exists(class_img_path):
        story.append(KeepTogether([
            Image(class_img_path, width=4.5*inch, height=3.5*inch),
            Paragraph("Figure 1: Target Variable Class Imbalance (Legitimate vs Fraudulent)", subtitle_style)
        ]))
        
    story.append(Paragraph(
        "<b>Key Insights from EDA:</b>",
        h2_style
    ))
    story.append(Paragraph("• <b>Logo Presence:</b> Job postings without a company logo have a substantially higher probability of being fake.", bullet_style))
    story.append(Paragraph("• <b>Salary Range:</b> Postings with unspecified salaries have a higher correlation with fraudulent activities.", bullet_style))
    story.append(Paragraph("• <b>Industries:</b> Oil & Energy, Financial Services, and Customer Service have the highest counts of fraudulent postings.", bullet_style))
    
    # ------------------ SECTION 3: PREPROCESSING & FEATURE ENGINEERING ------------------
    story.append(Paragraph("3. Preprocessing & Feature Engineering", h1_style))
    story.append(Paragraph(
        "Text features are processed using natural language processing (NLP) techniques, while categorical metadata are encoded using one-hot encoding.",
        body_style
    ))
    story.append(Paragraph("<b>Text Preprocessing Pipeline:</b>", h2_style))
    story.append(Paragraph("1. Combine 5 fields (Title, Company Profile, Description, Requirements, Benefits).", bullet_style))
    story.append(Paragraph("2. Lowercase text, remove HTML tags, URLs, and punctuation.", bullet_style))
    story.append(Paragraph("3. Tokenize and remove English stopwords.", bullet_style))
    story.append(Paragraph("4. Perform lemmatization using WordNet.", bullet_style))
    
    story.append(Paragraph("<b>Feature Engineering:</b>", h2_style))
    story.append(Paragraph("• <b>Text Representation:</b> CountVectorizer (selected over TF-IDF during model comparison). Max features = 5,000.", bullet_style))
    story.append(Paragraph("• <b>Metadata Encoding:</b> One-Hot Encoding on 5 columns: <i>employment_type, required_experience, required_education, industry, function</i>.", bullet_style))
    story.append(Paragraph("• <b>Binary Flags:</b> Pass-through columns: <i>telecommuting, has_company_logo, has_questions</i>.", bullet_style))
    
    # ------------------ SECTION 4: MODELS USED & HYPERPARAMETER TUNING ------------------
    story.append(PageBreak())
    story.append(Paragraph("4. Model Selection & Tuning", h1_style))
    story.append(Paragraph(
        "We trained and compared seven classification algorithms using an 80/20 train-test split (random state = 42). Hyperparameter tuning was performed using GridSearchCV with 3-fold cross validation optimizing for the F1 score.",
        body_style
    ))
    story.append(Paragraph("<b>Evaluated Models:</b>", h2_style))
    story.append(Paragraph("1. <b>Logistic Regression:</b> Fast linear classifier, excellent for high-dimensional text coefficients.", bullet_style))
    story.append(Paragraph("2. <b>Multinomial Naive Bayes:</b> Probabilistic NLP baseline model.", bullet_style))
    story.append(Paragraph("3. <b>Decision Tree & Random Forest:</b> Ensemble models that capture non-linear feature splits.", bullet_style))
    story.append(Paragraph("4. <b>Support Vector Machine (LinearSVC):</b> High-margin boundary classifier calibrated for probabilities.", bullet_style))
    story.append(Paragraph("5. <b>Gradient Boosting & XGBoost:</b> High-performance boosting models.", bullet_style))
    
    # ------------------ SECTION 5: RESULTS & MODEL COMPARISON ------------------
    story.append(Paragraph("5. Results & Model Comparison", h1_style))
    story.append(Paragraph(
        "Due to severe class imbalance, the F1-Score on the minority class is the primary evaluation metric (rather than raw Accuracy).",
        body_style
    ))
    
    # Add comparison table
    comp_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    if os.path.exists(comp_path):
        df_comp = pd.read_csv(comp_path)
        # Format table data
        table_data = [[
            Paragraph("<b>Model</b>", table_header),
            Paragraph("<b>Version</b>", table_header),
            Paragraph("<b>Accuracy</b>", table_header),
            Paragraph("<b>Precision</b>", table_header),
            Paragraph("<b>Recall</b>", table_header),
            Paragraph("<b>F1 Score</b>", table_header),
            Paragraph("<b>ROC AUC</b>", table_header)
        ]]
        
        for _, row in df_comp.iterrows():
            table_data.append([
                Paragraph(str(row['Model']), table_text),
                Paragraph(str(row['Version']), table_text),
                Paragraph(f"{row['Accuracy']:.4f}", table_text),
                Paragraph(f"{row['Precision']:.4f}", table_text),
                Paragraph(f"{row['Recall']:.4f}", table_text),
                Paragraph(f"{row['F1_Score']:.4f}", table_text),
                Paragraph(f"{row['ROC_AUC']:.4f}", table_text)
            ])
            
        t = Table(table_data, colWidths=[1.8*inch, 0.8*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.9*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), primary_color),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
            ('TOPPADDING', (0, 0), (-1, 0), 6),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, light_bg]),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.15 * inch))
        
    # Add ROC curves image
    roc_img_path = os.path.join(MODELS_DIR, "roc_curves.png")
    if os.path.exists(roc_img_path):
        story.append(KeepTogether([
            Image(roc_img_path, width=4.5*inch, height=3.5*inch),
            Paragraph("Figure 2: ROC Curves comparison on Test Set", subtitle_style)
        ]))
        
    story.append(Paragraph(
        "<b>Model Selection Analysis:</b>",
        h2_style
    ))
    story.append(Paragraph(
        "<b>Logistic Regression (Tuned)</b> achieved the best overall F1 score of <b>0.8299</b>, with an Accuracy of <b>98.41%</b>, and a Precision of <b>90.26%</b>. XGBoost (Tuned) followed closely with an F1 score of <b>0.8165</b> and an AUC of <b>0.9861</b>. Naive Bayes offered high recall (87.85%) but suffered from high false positives (40.46% precision). Thus, the Tuned Logistic Regression model was selected for the final production prediction system.",
        body_style
    ))
    
    # ------------------ SECTION 6: EXPLAINABILITY & SHAP ------------------
    story.append(PageBreak())
    story.append(Paragraph("6. Explainability & Feature Importance", h1_style))
    story.append(Paragraph(
        "To make the system trustworthy and auditable for HR professionals, we implemented local and global explainability using SHAP (SHapley Additive exPlanations).",
        body_style
    ))
    story.append(Paragraph("<b>Global Feature Influences:</b>", h2_style))
    story.append(Paragraph("• <b>Negative Drivers (Increases Legitimate Probability):</b> The presence of a company logo (has_company_logo coefficient of -2.27) is the single most important factor indicating a legitimate posting. Text terms like 'exceptional', 'fun', and 'digital' also strongly indicate real jobs.", bullet_style))
    story.append(Paragraph("• <b>Positive Drivers (Increases Fraudulent Probability):</b> The inclusion of external application links (like 'link') in text, and specific keywords like 'aptitude' or 'american' are strong indicators of scam job postings.", bullet_style))
    
    # ------------------ SECTION 7: WEB APPLICATION ------------------
    story.append(Paragraph("7. Streamlit Web Application", h1_style))
    story.append(Paragraph(
        "An interactive Streamlit web dashboard (`app.py`) was developed to allow end-users to interact with the model. It includes:",
        body_style
    ))
    story.append(Paragraph("1. <b>Home Page:</b> System description and objective.", bullet_style))
    story.append(Paragraph("2. <b>Dataset Overview:</b> Interactive tables and descriptive statistics.", bullet_style))
    story.append(Paragraph("3. <b>EDA Dashboard:</b> Displaying dynamic word clouds, distributions, and correlation maps.", bullet_style))
    story.append(Paragraph("4. <b>Prediction Page:</b> Fields to input Job details and receive prediction label, confidence score, and local SHAP word importance plots.", bullet_style))
    story.append(Paragraph("5. <b>Model Comparison Page:</b> Interactive charts comparing algorithms.", bullet_style))
    
    # ------------------ SECTION 8: CONCLUSION ------------------
    story.append(Paragraph("8. Conclusion & Future Scope", h1_style))
    story.append(Paragraph(
        "<b>Conclusion:</b> This project demonstrates that combined text and categorical features can detect fake job postings with high accuracy (98.4%) and precision (90.3%). This proves highly useful for online job boards to automatically filter scams before they reach applicants.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Future Scope:</b>",
        h2_style
    ))
    story.append(Paragraph("• Integrate deep learning transformer-based embeddings (e.g. BERT or RoBERTa) for superior text semantics.", bullet_style))
    story.append(Paragraph("• Implement active learning to periodically update models as scammers change their vocabularies.", bullet_style))
    story.append(Paragraph("• Integrate company verification API checks directly into the feature pipeline.", bullet_style))
    
    # Build Document
    doc.build(story)
    logger.info("PDF report compiled successfully.")

if __name__ == "__main__":
    build_pdf()
