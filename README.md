# Credit Card Fraud Detection System

An end-to-end machine learning project that detects potentially fraudulent credit card transactions using XGBoost. The project includes data investigation, model experimentation, threshold optimization, explainability, automated testing, and an interactive Streamlit dashboard.

## Project Overview

Credit card fraud detection is a highly imbalanced binary classification problem. Fraudulent transactions represent a very small fraction of all transactions, making accuracy an unreliable metric.

This project builds a machine learning system that estimates the probability of fraud for each transaction and flags transactions according to a configurable decision threshold.

### Key Features

- Exploratory Data Analysis and data quality investigation
- Comparison of multiple machine learning approaches
- Handling severe class imbalance
- Precision-recall and threshold analysis
- XGBoost model training and evaluation
- Feature importance and SHAP-based explainability
- Reusable prediction module
- Batch transaction prediction
- Interactive Streamlit dashboard
- Fraud alert investigation and risk analytics
- Automated testing with pytest

## Dataset

The project uses the Credit Card Fraud Detection dataset.

Dataset characteristics:

- 284,807 transactions
- 492 fraudulent transactions
- 284,315 legitimate transactions
- 30 original input features
- Binary target variable: `Class`

### Features

- `Time`: Seconds elapsed from the beginning of the dataset
- `V1`–`V28`: Anonymized PCA-transformed transaction features
- `Amount`: Transaction amount
- `Class`: Target label (0 = legitimate, 1 = fraud)

The PCA-transformed features do not retain their original business meanings, limiting direct interpretation.

## Machine Learning Workflow

1. Data investigation and exploratory analysis
2. Data quality checks and duplicate investigation
3. Analysis of class imbalance and feature distributions
4. Stratified train-validation-test splitting
5. Baseline Logistic Regression
6. Random Forest and XGBoost experimentation
7. LightGBM and class imbalance strategy comparisons
8. Feature engineering experiments
9. Hyperparameter comparisons
10. Threshold selection based on precision and recall
11. Feature importance and SHAP analysis
12. Final model training and serialization
13. Reusable prediction pipeline development
14. Streamlit application development
15. Automated testing

## Model Selection

Several models and strategies were investigated, including:

- Logistic Regression
- Class-weighted Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Feature engineering
- Class weighting
- SMOTE oversampling

XGBoost was selected based on its strong precision-recall performance, average precision, and suitability for tabular classification.

## Evaluation

Because the dataset is highly imbalanced, the project emphasizes:

- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Average Precision (PR-AUC)

Accuracy alone is not considered a meaningful measure of fraud detection performance.

The classification threshold is configurable. Lower thresholds can identify more fraudulent transactions but may increase false alarms.

### Final Model Results

The final model was evaluated on the original held-out test split at a threshold of 0.50.

| Metric | Fraud Class |
|---|---:|
| Precision | 94% |
| Recall | 77% |
| F1-score | 84% |

ROC-AUC: approximately 0.977

Average Precision: approximately 0.829

Confusion Matrix:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,646 | 5 |
| Actual Fraud | 22 | 73 |

Note: The test split was used during earlier model and threshold experimentation. Therefore, it should not be considered a completely untouched final benchmark.

## Explainability

Model behavior was investigated using:

- XGBoost feature importance
- SHAP contribution analysis

Features such as `V14`, `V10`, `V12`, `V4`, and `V3` showed meaningful influence in the model's predictions.

Since the original features are anonymized PCA components, their influence cannot be directly translated into specific real-world transaction characteristics.

Feature importance and SHAP values describe learned model associations, not causal relationships.

## Streamlit Application

The application supports:

- CSV transaction upload
- Batch fraud probability prediction
- Adjustable fraud detection threshold
- Legitimate versus fraud alert summary
- Risk score distribution visualization
- Risk level analysis
- Fraud alert investigation table
- Sorting flagged transactions by fraud probability
- Downloading prediction results

The application is intended for demonstration and analysis, not direct deployment in a production banking environment.

## Project Structure

```text
fraud-detection-system/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│       └── sample_transactions.csv
│
├── models/
│   └── fraud_detection_model.pkl
│
├── notebooks/
│   └── data_investigation.ipynb
│
├── src/
│   └── predict.py
│
├── tests/
│   └── test_predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd fraud-detection-system
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app/streamlit_app.py
```

## Run Automated Tests

```bash
python -m pytest tests/ -v
```

## Limitations

- The dataset is anonymized and does not represent current banking transaction patterns.
- PCA features lack direct business interpretability.
- The model has not been tested against real-time transaction streams.
- The selected threshold is an experimental operating point, not a universal banking policy.
- False positives and false negatives have different operational costs.
- Production deployment would require monitoring, drift detection, security, latency evaluation, and periodic retraining.

## Future Improvements

- Deploy the application to a cloud platform
- Add model monitoring and data drift detection
- Improve transaction-level explainability
- Implement an API-based prediction service
- Develop a real-time fraud detection pipeline
- Investigate more robust validation strategies

## Disclaimer

This project is developed for educational, portfolio, and machine learning engineering purposes. It is not intended to make real financial decisions.