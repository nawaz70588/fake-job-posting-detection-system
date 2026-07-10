# Fake Job Posting Detection System

An end-to-end, production-quality machine learning system to classify job postings as **Legitimate** or **Fraudulent (Recruitment Scams)**. Built using both textual content and structured job postings metadata. Suitable for a final-year AI/ML internship submission.

---

## 📂 Project Structure

```
Fake_Job_Posting_Detection/
├── data/
│   ├── raw/                 # Raw dataset (downloaded automatically)
│   └── processed/           # Cleaned and processed dataset
├── notebooks/
│   └── EDA.ipynb            # Jupyter notebook for Exploratory Data Analysis
├── src/
│   ├── data_preprocessing.py # Text cleaning and handling missing values
│   ├── feature_engineering.py# TF-IDF vs CountVectorizer pipelines & encoders
│   ├── train_model.py       # Training 7 classifiers + GridSearchCV hyperparameter tuning
│   ├── evaluate.py          # Comparitive metrics, ROC/PR curves & model selection
│   ├── predict.py           # Command-Line prediction interface & API
│   ├── explainability.py    # Local SHAP values and global feature importances
│   ├── generate_report.py   # Programmatically generates project PDF report
│   └── utils.py             # System paths, download functions, and serialization
├── models/
│   ├── best_model.pkl       # Saved best classifier (Tuned Logistic Regression)
│   ├── vectorizer.pkl       # Saved text/metadata ColumnTransformer preprocessor
│   ├── model_comparison.csv # Performance scores across models
│   └── eda_images/          # Figures generated during EDA
├── app.py                   # Premium Streamlit interactive dashboard
├── report.pdf               # Professional compiled project PDF report
└── requirements.txt         # Project dependencies
```

---

## 🚀 Installation & Setup

1. **Clone or Open project directory:**
   Ensure you are inside the directory:
   `C:\Users\Admin\.gemini\antigravity\scratch\Fake_Job_Posting_Detection`

2. **Install Dependencies:**
   Ensure your Python environment has all requirements installed:
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Install NLTK corpora (if not downloaded):**
   The preprocessing script will attempt to download these automatically, or you can run:
   ```bash
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab'); nltk.download('wordnet')"
   ```

---

## 📈 Running the Pipeline

You can run each step of the pipeline sequentially:

1. **Exploratory Data Analysis (EDA):**
   Runs the analysis, saves images, and creates the Jupyter notebook:
   ```bash
   python src/run_eda.py
   ```

2. **Data Preprocessing:**
   Cleans textual and structured fields:
   ```bash
   python src/data_preprocessing.py
   ```

3. **Model Training & Tuning:**
   Compares vectorizers, trains 7 classifiers, and tunes hyperparameters with GridSearchCV:
   ```bash
   python src/train_model.py
   ```

4. **Model Evaluation:**
   Evaluates performance, saves confusion matrices, plots ROC/PR curves, and saves the best model:
   ```bash
   python src/evaluate.py
   ```

5. **Generate PDF Report:**
   Compiles all findings, comparison tables, and figures into `report.pdf`:
   ```bash
   python src/generate_report.py
   ```

---

## 💻 Running the Streamlit Web Application

To run the interactive premium dashboard locally:
```bash
streamlit run app.py
```
This launches a browser interface containing:
* **Home Page:** Project overview, objective, and pipeline.
* **Dataset Overview:** Interactive exploration of raw features.
* **EDA Dashboard:** Visual distribution charts, class imbalance counts, and text word clouds.
* **Job Verification:** Paste custom job listings to get class predictions, probability breakdowns, and local word-level contributions (SHAP values).
* **Model Comparison:** Metrics table, ROC/PR curves, and global feature importance charts.
* **Report Downloader:** Link to download `report.pdf`.

---

## 📊 Comparative Performance Results

| Classifier | Version | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **Tuned** | **0.9841** | **0.9026** | **0.7680** | **0.8299** | **0.9686** |
| XGBoost | Tuned | 0.9838 | 0.9556 | 0.7127 | 0.8165 | 0.9861 |
| SVM | Tuned | 0.9832 | 0.9416 | 0.7127 | 0.8113 | 0.9666 |
| Decision Tree | Tuned | 0.9824 | 0.8882 | 0.7459 | 0.8108 | 0.9031 |
| Random Forest | Tuned | 0.9793 | 1.0000 | 0.5912 | 0.7431 | 0.9845 |
| Naive Bayes | Tuned | 0.9284 | 0.4046 | 0.8785 | 0.5540 | 0.9633 |
| Gradient Boosting | Tuned | 0.9793 | 0.9213 | 0.6464 | 0.7597 | 0.9765 |

### Selected Model: **Logistic Regression (Tuned)**
* **Why?** It achieves the highest minority-class F1 score (0.8299) and balances Precision (90.26%) and Recall (76.80%) perfectly on a highly imbalanced dataset (only 4.8% fraud).

---

## 🔮 Predicting via Command Line

Run `src/predict.py` with arguments to get a quick prediction:
```bash
python src/predict.py --title "Data Entry" --description "Earn $1000/day working from home. No experience needed. Immediate hiring."
```

Output:
```
--- Prediction Results ---
Prediction: [FRAUDULENT] Fraudulent Job Posting
Confidence: 79.49%
Details - Legit: 20.51%, Fraud: 79.49%
```

---

## ℹ️ Author & Internship Submission Details
This project was compiled as part of a final-year AI/ML internship submission. Code standards follow PEP 8 with modular helper components and proper exception handling.
