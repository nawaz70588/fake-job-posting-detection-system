import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from utils import logger, RAW_CSV_PATH, NOTEBOOKS_DIR, MODELS_DIR

def run_eda_and_generate_plots():
    logger.info("Starting EDA analysis...")
    
    # Load dataset
    df = pd.read_csv(RAW_CSV_PATH)
    
    # Setup styles
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    
    # Create directory for images in models or notebooks
    img_dir = os.path.join(MODELS_DIR, "eda_images")
    os.makedirs(img_dir, exist_ok=True)
    
    # 1. Class Imbalance Visualization
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x='fraudulent', data=df, hue='fraudulent', palette='Set2', legend=False)
    plt.title('Class Imbalance: Legitimate vs Fraudulent Jobs', fontsize=14, pad=15)
    plt.xlabel('Fraudulent (0 = Legitimate, 1 = Fraudulent)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    
    # Add counts on top of bars
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width()/2., height + 100, f'{int(height)}', ha="center", fontsize=11)
        
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "class_imbalance.png"), dpi=150)
    plt.close()
    
    # 2. Missing Values Analysis
    plt.figure(figsize=(10, 6))
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage (%)': missing_pct})
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)
    
    if not missing_df.empty:
        sns.barplot(x='Percentage (%)', y=missing_df.index, data=missing_df, hue=missing_df.index, palette='viridis', legend=False)
        plt.title('Percentage of Missing Values by Feature', fontsize=14, pad=15)
        plt.xlabel('Percentage Missing (%)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.xlim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(img_dir, "missing_values.png"), dpi=150)
        plt.close()
        
    # Save missing values data to csv for later use
    missing_df.to_csv(os.path.join(img_dir, "missing_values_summary.csv"))
    
    # 3. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".3f", linewidths=.5)
    plt.title('Correlation Matrix of Numeric Features', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()
    
    # 4. WordClouds for Legitimate and Fraudulent jobs
    # Separate combined texts for legitimate vs fraudulent
    text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    df_filled = df[text_cols].fillna("")
    df['combined_text'] = (
        df_filled['title'] + " " + 
        df_filled['company_profile'] + " " + 
        df_filled['description'] + " " + 
        df_filled['requirements'] + " " + 
        df_filled['benefits']
    )
    
    legit_text = " ".join(df[df['fraudulent'] == 0]['combined_text'].sample(min(1000, len(df[df['fraudulent'] == 0])), random_state=42))
    fraud_text = " ".join(df[df['fraudulent'] == 1]['combined_text'])
    
    # Generate WordClouds
    for text_type, text_data in [('legitimate', legit_text), ('fraudulent', fraud_text)]:
        if text_data.strip():
            wc = WordCloud(width=800, height=450, background_color='white', max_words=100, colormap='Dark2').generate(text_data)
            plt.figure(figsize=(10, 6))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title(f'Word Cloud - {text_type.capitalize()} Job Postings', fontsize=16, pad=15)
            plt.tight_layout()
            plt.savefig(os.path.join(img_dir, f"wordcloud_{text_type}.png"), dpi=150)
            plt.close()
            
    # 5. Most Frequent Industries (Fraudulent vs Legitimate)
    plt.figure(figsize=(10, 6))
    top_fraud_industries = df[df['fraudulent'] == 1]['industry'].value_counts().head(10)
    sns.barplot(x=top_fraud_industries.values, y=top_fraud_industries.index, hue=top_fraud_industries.index, palette='Reds_r', legend=False)
    plt.title('Top 10 Industries with Fraudulent Postings', fontsize=14, pad=15)
    plt.xlabel('Number of Fraudulent Postings', fontsize=12)
    plt.ylabel('Industry', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "top_fraud_industries.png"), dpi=150)
    plt.close()
    
    # 6. Required Education Analysis
    plt.figure(figsize=(10, 6))
    edu_df = df.groupby(['required_education', 'fraudulent']).size().unstack(fill_value=0)
    # Normalize by row to get percentage
    edu_df_pct = edu_df.div(edu_df.sum(axis=1), axis=0) * 100
    # Plot top education requirements
    top_edu = edu_df.sum(axis=1).sort_values(ascending=False).head(8).index
    edu_df_pct.loc[top_edu].plot(kind='barh', stacked=True, color=['#a1dab4', '#f1a340'], figsize=(10, 6))
    plt.title('Percentage of Fraudulent Postings by Education Level (Top 8)', fontsize=14, pad=15)
    plt.xlabel('Percentage (%)', fontsize=12)
    plt.ylabel('Required Education', fontsize=12)
    plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "education_analysis.png"), dpi=150)
    plt.close()
    
    # 7. Experience Analysis
    plt.figure(figsize=(10, 6))
    exp_df = df.groupby(['required_experience', 'fraudulent']).size().unstack(fill_value=0)
    exp_df_pct = exp_df.div(exp_df.sum(axis=1), axis=0) * 100
    exp_df_pct.plot(kind='bar', stacked=True, color=['#7fcdbb', '#df65b0'], figsize=(10, 6))
    plt.title('Distribution of Fraudulent Postings by Required Experience', fontsize=14, pad=15)
    plt.xlabel('Required Experience', fontsize=12)
    plt.ylabel('Percentage (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "experience_analysis.png"), dpi=150)
    plt.close()
    
    # 8. Company Logo Analysis
    plt.figure(figsize=(7, 5))
    logo_df = df.groupby(['has_company_logo', 'fraudulent']).size().unstack(fill_value=0)
    logo_df_pct = logo_df.div(logo_df.sum(axis=1), axis=0) * 100
    logo_df_pct.plot(kind='bar', stacked=True, color=['#fdae61', '#2c7bb6'], figsize=(7, 5))
    plt.title('Fraud Probability by Company Logo Presence', fontsize=14, pad=15)
    plt.xlabel('Has Company Logo (0 = No, 1 = Yes)', fontsize=12)
    plt.ylabel('Percentage (%)', fontsize=12)
    plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='upper right')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "logo_analysis.png"), dpi=150)
    plt.close()

    # 9. Salary Range presence analysis (since salary range is textual e.g. "10000-20000" or empty)
    df['has_salary_range'] = df['salary_range'].notnull().astype(int)
    plt.figure(figsize=(7, 5))
    sal_df = df.groupby(['has_salary_range', 'fraudulent']).size().unstack(fill_value=0)
    sal_df_pct = sal_df.div(sal_df.sum(axis=1), axis=0) * 100
    sal_df_pct.plot(kind='bar', stacked=True, color=['#bebada', '#fb8072'], figsize=(7, 5))
    plt.title('Fraud Probability by Salary Range Specification', fontsize=14, pad=15)
    plt.xlabel('Salary Range Specified (0 = No, 1 = Yes)', fontsize=12)
    plt.ylabel('Percentage (%)', fontsize=12)
    plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='upper right')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, "salary_analysis.png"), dpi=150)
    plt.close()

    logger.info("EDA plots generated and saved successfully.")

def generate_eda_notebook():
    logger.info("Generating notebooks/EDA.ipynb...")
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Exploratory Data Analysis - Fake Job Posting Detection System\n",
                    "This notebook performs exploratory data analysis (EDA) on the Fake Job Postings dataset to understand feature distributions, class imbalances, missing values, correlation patterns, and textual differences between legitimate and fraudulent job postings."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from wordcloud import WordCloud\n",
                    "import os\n",
                    "\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams['font.sans-serif'] = 'Arial'\n",
                    "plt.rcParams['font.family'] = 'sans-serif'"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Dataset"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv('../data/raw/fake_job_postings.csv')\n",
                    "print(f\"Dataset Shape: {df.shape}\")\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Basic Dataset Info & Missing Values"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df.info()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "missing = df.isnull().sum()\n",
                    "missing_pct = (missing / len(df)) * 100\n",
                    "missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage (%)': missing_pct})\n",
                    "missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)\n",
                    "print(\"Features with missing values:\")\n",
                    "print(missing_df)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Class Imbalance Analysis"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(6, 4))\n",
                    "ax = sns.countplot(x='fraudulent', data=df, hue='fraudulent', palette='Set2', legend=False)\n",
                    "plt.title('Class Imbalance: Legitimate vs Fraudulent Jobs')\n",
                    "for p in ax.patches:\n",
                    "    height = p.get_height()\n",
                    "    ax.text(p.get_x() + p.get_width()/2., height + 100, f'{int(height)}', ha=\"center\")\n",
                    "plt.show()\n",
                    "\n",
                    "class_counts = df['fraudulent'].value_counts()\n",
                    "print(f\"Legitimate jobs: {class_counts[0]} ({class_counts[0]/len(df)*100:.2f}%)\")\n",
                    "print(f\"Fraudulent jobs: {class_counts[1]} ({class_counts[1]/len(df)*100:.2f}%)\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Correlation Analysis"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(8, 6))\n",
                    "numeric_cols = df.select_dtypes(include=[np.number]).columns\n",
                    "corr = df[numeric_cols].corr()\n",
                    "sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=\".3f\", linewidths=.5)\n",
                    "plt.title('Correlation Matrix of Numeric Features')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Text Length & WordClouds"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Combine text fields\n",
                    "text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']\n",
                    "df_filled = df[text_cols].fillna(\"\")\n",
                    "df['combined_text'] = df_filled['title'] + \" \" + df_filled['company_profile'] + \" \" + df_filled['description'] + \" \" + df_filled['requirements'] + \" \" + df_filled['benefits']\n",
                    "\n",
                    "legit_text = \" \".join(df[df['fraudulent'] == 0]['combined_text'].sample(1000, random_state=42))\n",
                    "fraud_text = \" \".join(df[df['fraudulent'] == 1]['combined_text'])\n",
                    "\n",
                    "print(\"Generating Word Cloud for Legitimate job postings...\")\n",
                    "wc_legit = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(legit_text)\n",
                    "plt.figure(figsize=(10, 5))\n",
                    "plt.imshow(wc_legit, interpolation='bilinear')\n",
                    "plt.axis('off')\n",
                    "plt.title('Word Cloud - Legitimate Job Postings', fontsize=14)\n",
                    "plt.show()\n",
                    "\n",
                    "print(\"Generating Word Cloud for Fraudulent job postings...\")\n",
                    "wc_fraud = WordCloud(width=800, height=400, background_color='white', max_words=100, colormap='Reds').generate(fraud_text)\n",
                    "plt.figure(figsize=(10, 5))\n",
                    "plt.imshow(wc_fraud, interpolation='bilinear')\n",
                    "plt.axis('off')\n",
                    "plt.title('Word Cloud - Fraudulent Job Postings', fontsize=14)\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Categorical Distributions (Industry, Education, Experience, Logo, Salary)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Top Industries for Fraud\n",
                    "plt.figure(figsize=(10, 5))\n",
                    "top_fraud_industries = df[df['fraudulent'] == 1]['industry'].value_counts().head(10)\n",
                    "sns.barplot(x=top_fraud_industries.values, y=top_fraud_industries.index, hue=top_fraud_industries.index, palette='Reds_r', legend=False)\n",
                    "plt.title('Top 10 Industries with Fraudulent Postings')\n",
                    "plt.xlabel('Number of Fraudulent Postings')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Company Logo Presence\n",
                    "logo_df = df.groupby(['has_company_logo', 'fraudulent']).size().unstack(fill_value=0)\n",
                    "logo_df_pct = logo_df.div(logo_df.sum(axis=1), axis=0) * 100\n",
                    "logo_df_pct.plot(kind='bar', stacked=True, color=['#fdae61', '#2c7bb6'], figsize=(6, 4))\n",
                    "plt.title('Fraud Probability by Company Logo Presence')\n",
                    "plt.xlabel('Has Company Logo (0 = No, 1 = Yes)')\n",
                    "plt.ylabel('Percentage (%)')\n",
                    "plt.xticks(rotation=0)\n",
                    "plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='upper right')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Salary Specified\n",
                    "df['has_salary_range'] = df['salary_range'].notnull().astype(int)\n",
                    "sal_df = df.groupby(['has_salary_range', 'fraudulent']).size().unstack(fill_value=0)\n",
                    "sal_df_pct = sal_df.div(sal_df.sum(axis=1), axis=0) * 100\n",
                    "sal_df_pct.plot(kind='bar', stacked=True, color=['#bebada', '#fb8072'], figsize=(6, 4))\n",
                    "plt.title('Fraud Probability by Salary Range Specification')\n",
                    "plt.xlabel('Salary Range Specified (0 = No, 1 = Yes)')\n",
                    "plt.ylabel('Percentage (%)')\n",
                    "plt.xticks(rotation=0)\n",
                    "plt.legend(['Legitimate (0)', 'Fraudulent (1)'], loc='upper right')\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.14.3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    notebook_path = os.path.join(NOTEBOOKS_DIR, "EDA.ipynb")
    with open(notebook_path, "w") as f:
        json.dump(notebook_content, f, indent=2)
    logger.info(f"Notebook successfully written to {notebook_path}")

if __name__ == "__main__":
    run_eda_and_generate_plots()
    generate_eda_notebook()
