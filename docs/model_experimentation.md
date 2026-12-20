# Credit Card Fraud Detection
## Model Experimentation and Evaluation Report

---

## 1. Objective

The objective of this investigation was to develop a machine learning model capable of identifying potentially fraudulent credit card transactions while controlling false alarms.

Fraud detection is a highly imbalanced binary classification problem. A model can achieve very high accuracy by predicting every transaction as legitimate, while failing to detect fraud.

Therefore, this investigation focused on:

- Fraud detection recall
- Fraud detection precision
- F1-score
- ROC-AUC
- Average Precision
- False Positive and False Negative trade-offs

The goal was not simply to maximize a single metric, but to identify a model suitable for an adjustable fraud detection system.

---

## 2. Dataset Characteristics

| Property | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud proportion | Approximately 0.173% |
| Input features | 30 |
| Target | Class |

### Feature Description

- `Time`: Seconds elapsed from the beginning of the dataset
- `V1`–`V28`: Anonymized PCA-transformed features
- `Amount`: Transaction amount
- `Class`: Binary target

The dataset contains an extreme class imbalance, with legitimate transactions significantly outnumbering fraudulent transactions.

---

## 3. Evaluation Strategy

The dataset was split using stratified sampling.

- Training data: 80%
- Test data: 20%
- Validation data: 20% of the training subset

The validation subset was used for model comparison, threshold analysis, and experimentation.

The test subset was also used during earlier exploratory experiments. Therefore, it was not completely untouched during the project.

This limitation should be considered when interpreting final test results.

---

## 4. Baseline: Logistic Regression

### Objective

Establish a simple baseline model to understand how well a conventional linear classifier performs on this dataset.

### Configuration

- StandardScaler
- LogisticRegression
- Maximum iterations: 1000
- Random state: 42

### Results

| Metric | Value |
|---|---:|
| Fraud Precision | 0.85 |
| Fraud Recall | 0.59 |
| Fraud F1-score | 0.70 |
| ROC-AUC | 0.9562 |
| Average Precision | 0.6887 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,641 | 10 |
| Actual Fraud | 39 | 56 |

### Interpretation

The baseline model identified 56 of the 95 fraudulent transactions in the test subset.

It produced relatively few false positives, but missed 39 fraudulent transactions.

This established a useful initial benchmark.

---

## 5. Class-Weighted Logistic Regression

### Objective

Investigate whether assigning greater importance to the minority fraud class improves fraud detection recall.

### Results

| Metric | Value |
|---|---:|
| Fraud Precision | 0.06 |
| Fraud Recall | 0.87 |
| Fraud F1-score | 0.10 |
| ROC-AUC | 0.9685 |
| Average Precision | 0.6683 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 55,238 | 1,413 |
| Actual Fraud | 12 | 83 |

### Interpretation

Class weighting substantially improved fraud recall.

However, it also generated a very large number of false positives.

The model detected 83 fraudulent transactions but flagged 1,413 legitimate transactions.

This demonstrated that improving recall does not necessarily produce a practically useful fraud detection system.

---

## 6. Random Forest

### Objective

Investigate a nonlinear ensemble model capable of capturing complex relationships between transaction features.

### Configuration

- 100 trees
- Maximum depth: 15
- Minimum samples per leaf: 2
- Random state: 42

### Results

| Metric | Value |
|---|---:|
| Fraud Precision | 0.97 |
| Fraud Recall | 0.74 |
| Fraud F1-score | 0.84 |
| ROC-AUC | 0.9341 |
| Average Precision | 0.8038 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,649 | 2 |
| Actual Fraud | 25 | 70 |

### Interpretation

Random Forest provided strong precision and substantially improved F1-score compared with the baseline.

It generated very few false positives but missed 25 fraudulent transactions.

The model performed well but was later compared with boosting approaches.

---

## 7. Standard XGBoost

### Objective

Evaluate gradient boosting as a candidate for the final model.

### Configuration

```python
XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1
)
```

### Validation Results

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9782 |
| Average Precision | 0.8829 |
| Precision at threshold 0.20 | 0.9701 |
| Recall at threshold 0.20 | 0.8553 |

### Validation Confusion Matrix at Threshold 0.20

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 45,318 | 2 |
| Actual Fraud | 11 | 65 |

### Interpretation

XGBoost demonstrated strong discrimination and precision-recall performance.

At threshold 0.20, it detected 65 of the 76 fraudulent transactions in the validation subset while producing only two false positives.

This made it a strong candidate for further experimentation and final model selection.

---

## 8. LightGBM

### Objective

Compare another gradient boosting implementation with XGBoost.

### Results

| Metric | Value |
|---|---:|
| Fraud Precision | 0.31 |
| Fraud Recall | 0.68 |
| Fraud F1-score | 0.43 |
| ROC-AUC | 0.8628 |
| Average Precision | 0.3394 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,509 | 142 |
| Actual Fraud | 30 | 65 |

### Interpretation

LightGBM performed substantially worse than XGBoost in the tested configuration.

It produced considerably more false positives and lower overall precision-recall performance.

XGBoost was retained as the stronger candidate.

---

## 9. Feature Engineering Experiments

### 9.1 Log Transformation of Amount

The transaction amount was highly right-skewed.

A logarithmic feature was introduced:

```python
Log_Amount = np.log1p(Amount)
```

### Test Results

| Metric | Value |
|---|---:|
| Precision | 0.973 |
| Recall | 0.758 |
| F1-score | 0.85 |
| ROC-AUC | Approximately 0.979 |
| Average Precision | 0.822 |

### Interpretation

The transformation slightly improved recall and F1-score but did not improve Average Precision over the standard XGBoost result.

The overall improvement was small, so the engineered feature was not selected for the final model.

### 9.2 Time-Based Features

Additional features were investigated:

- Hour
- Hour sine transformation
- Hour cosine transformation

The dataset spans approximately 48 hours. Therefore, its `Time` feature does not represent actual clock time or long-term temporal patterns.

### Results

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9793 |
| Average Precision | 0.8298 |
| Precision | 0.97 |
| Recall | 0.75 |

### Interpretation

The features produced only a minor and mixed change in performance.

They were not retained in the final model.

---

## 10. Class Weighting in XGBoost

### Objective

Investigate whether increasing the minority class weight improves fraud detection.

The parameter `scale_pos_weight` was varied.

### Example Configuration

```python
scale_pos_weight=10
```

### Results

| Metric | Value |
|---|---:|
| Precision | 0.96 |
| Recall | 0.76 |
| F1-score | 0.85 |
| ROC-AUC | 0.9769 |
| Average Precision | 0.8159 |

### Interpretation

Class weighting slightly increased recall but reduced Average Precision compared with standard XGBoost.

Different class weights did not produce a consistent improvement.

The standard XGBoost model was retained.

---

## 11. SMOTE Oversampling

### Objective

Investigate whether synthetic minority class samples could improve fraud detection.

### Configuration

- SMOTE
- Sampling strategy: 0.5
- Nearest neighbors: 5
- Applied to training data only

### Results

| Metric | Value |
|---|---:|
| Precision | 0.70 |
| Recall | 0.80 |
| F1-score | 0.75 |
| ROC-AUC | 0.9706 |
| Average Precision | 0.8055 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,618 | 33 |
| Actual Fraud | 19 | 76 |

### Interpretation

SMOTE increased fraud recall to 80%.

However, it also increased false positives and reduced precision.

Since the input features are PCA-transformed, synthetic interpolation may also generate samples that do not correspond to realistic transaction patterns.

SMOTE was not selected as the final approach.

---

## 12. Hyperparameter Experiments

Several XGBoost configurations were compared using the validation subset.

| Configuration | ROC-AUC | Average Precision | Precision at 0.20 | Recall at 0.20 |
|---|---:|---:|---:|---:|
| Baseline | 0.9782 | 0.8829 | 0.9701 | 0.8553 |
| Shallow depth 3 | 0.9738 | 0.8786 | 0.9286 | 0.8553 |
| Deep depth 7 | 0.9717 | 0.8828 | 0.9701 | 0.8553 |
| 500 estimators, LR 0.03 | 0.9761 | 0.8802 | 0.9701 | 0.8553 |
| 200 estimators, LR 0.10 | 0.9692 | 0.8808 | 0.9692 | 0.8289 |

### Interpretation

The original configuration offered a strong balance of performance and model complexity.

Increasing model depth or estimator count did not provide a consistent improvement.

The baseline configuration was retained.

---

## 13. Threshold Optimization

The classification threshold determines when a transaction is flagged as fraud.

A lower threshold generally increases recall but can increase false positives.

A higher threshold generally increases precision but can miss more fraud.

### XGBoost Test Results

| Threshold | TP | FP | FN | TN | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 76 | 15 | 19 | 56,636 | 0.835 | 0.800 |
| 0.10 | 74 | 9 | 21 | 56,642 | 0.892 | 0.779 |
| 0.20 | 73 | 5 | 22 | 56,646 | 0.936 | 0.768 |
| 0.40 | 71 | 2 | 24 | 56,649 | 0.973 | 0.747 |
| 0.50 | 70 | 2 | 25 | 56,649 | 0.972 | 0.737 |
| 0.70 | 69 | 1 | 26 | 56,650 | 0.986 | 0.726 |
| 0.90 | 66 | 1 | 29 | 56,650 | 0.985 | 0.695 |

### Selected Threshold

The application uses a default threshold of 0.20.

This is an adjustable operating point intended to balance fraud detection and false alarms.

The threshold is not a universal banking policy. A real fraud detection system would select it based on transaction volume, investigation capacity, fraud losses, and customer impact.

---

## 14. Explainability

### 14.1 XGBoost Feature Importance

Features with strong model importance included:

- V14
- V10
- V12
- V17
- V16
- V4
- V7

These features influenced the model's prediction process.

Built-in XGBoost feature importance measures tree-based feature usage, not causal influence.

### 14.2 SHAP Analysis

SHAP contribution analysis was performed using native XGBoost prediction contributions.

Global SHAP importance showed strong influence from:

- V4
- V14
- V12
- V10
- V3
- V8

### Interpretation

The importance rankings differed between XGBoost's built-in importance and SHAP.

This is expected because the methods measure different aspects of model behavior.

SHAP values explain how model inputs contribute to individual predictions. They do not establish causal relationships.

The anonymized PCA features limit direct business interpretation.

---

## 15. Final Model

The final model uses standard XGBoost without additional class weighting, SMOTE, or the experimental engineered features.

### Configuration

```python
XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1
)
```

The model was trained using the original training subset and saved using Joblib.

### Final Test Results at Threshold 0.50

| Metric | Value |
|---|---:|
| Fraud Precision | 0.94 |
| Fraud Recall | 0.77 |
| Fraud F1-score | 0.84 |
| ROC-AUC | 0.9768 |
| Average Precision | 0.8288 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,646 | 5 |
| Actual Fraud | 22 | 73 |

The model demonstrates strong performance on the evaluated dataset.

However, the test subset was used during earlier experimentation. These results should therefore be treated as exploratory held-out test results rather than a fully independent final benchmark.

---

## 16. Final Decisions

| Experiment | Decision | Reason |
|---|---|---|
| Logistic Regression | Baseline | Simple benchmark |
| Class-weighted Logistic Regression | Rejected | Excessive false positives |
| Random Forest | Alternative | Strong precision, lower recall |
| Standard XGBoost | Selected | Strong overall performance |
| LightGBM | Rejected | Lower precision and Average Precision |
| Log Amount | Rejected | No consistent overall improvement |
| Time features | Rejected | Minor mixed improvement |
| XGBoost class weighting | Rejected | No consistent improvement |
| SMOTE | Rejected | Increased recall but more false positives |
| Hyperparameter variants | Rejected | No clear improvement over baseline |

---

## 17. Limitations

- The dataset is anonymized and historical.
- The original PCA feature meanings are unavailable.
- The model has not been evaluated on live banking transactions.
- The test set was used during earlier experimentation.
- Fraud detection thresholds depend on operational costs.
- Model drift and changing fraud patterns are not addressed.
- Probability calibration has not been independently assessed.
- Production deployment would require monitoring, security, and operational validation.

---

## Conclusion

This investigation demonstrates an end-to-end machine learning workflow for an extremely imbalanced fraud detection problem.

Rather than relying on a single algorithm, multiple models, class imbalance strategies, feature engineering methods, and threshold configurations were investigated.

Standard XGBoost was selected based on its strong overall performance and relatively low false positive rate.

The resulting model is integrated into a reusable prediction module and an interactive Streamlit application.

The project serves as an applied machine learning and engineering demonstration, rather than a production banking fraud detection system.