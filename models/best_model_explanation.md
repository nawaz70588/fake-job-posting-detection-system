### Model Selection Explanation

The best performing model is **Logistic_Regression (Tuned)**.
- **F1 Score**: 0.8299
- **Accuracy**: 0.9841
- **Precision**: 0.9026
- **Recall**: 0.7680
- **ROC AUC**: 0.9686

#### Why it performed better:
1. **Class Imbalance Handling**: Job posting datasets contain heavily imbalanced targets (only 4.8% of jobs are fraudulent). While simple models like Naive Bayes struggle with false positives, and Decision Trees tend to overfit, `Logistic_Regression` manages the decision boundary robustly.
2. **Text Feature Complexity**: CountVectorizer with bigrams creates a high-dimensional feature space. Models like `Logistic_Regression` (Logistic Regression / XGBoost / SVM) handle high-dimensional, sparse text vectors exceptionally well.
3. **Regularization**: The hyperparameter tuning (via GridSearchCV) optimized the model constraints to prevent overfitting on the minor class, leading to a strong balance between Precision (preventing false alarms) and Recall (catching actual scams).
