import joblib
import pandas as pd
import numpy as np
from pathlib import Path


# Model configuration
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "fraud_detection_model.pkl"
)

FRAUD_THRESHOLD = 0.20

# Load model
model = joblib.load(MODEL_PATH)

# Expected features and their order
EXPECTED_FEATURES = list(model.feature_names_in_)


def validate_input(transaction_data):
    """
    Validate transaction data before prediction.
    """

    if not isinstance(transaction_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if transaction_data.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    missing_features = [
        feature for feature in EXPECTED_FEATURES
        if feature not in transaction_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Keep only model features and arrange them in model order
    transaction_data = transaction_data[EXPECTED_FEATURES].copy()

    # Ensure numeric values
    for column in transaction_data.columns:
        transaction_data[column] = pd.to_numeric(
            transaction_data[column],
            errors="raise"
        )

    # Check for missing values
    if transaction_data.isnull().values.any():
        raise ValueError("Input contains missing values.")

    # Check for infinite values
    if not np.isfinite(transaction_data.values).all():
        raise ValueError("Input contains infinite values.")

    return transaction_data


def predict_transactions(transaction_data, threshold=FRAUD_THRESHOLD):
    """
    Predict fraud probabilities and decisions for multiple transactions.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    transaction_data = validate_input(transaction_data)

    probabilities = model.predict_proba(transaction_data)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    results = transaction_data.copy()

    results["Fraud_Probability"] = probabilities
    results["Prediction"] = predictions

    results["Decision"] = results["Prediction"].map({
        0: "Legitimate",
        1: "Fraud Alert"
    })

    return results


def predict_transaction(transaction, threshold=FRAUD_THRESHOLD):
    """
    Predict fraud for a single transaction.
    """

    if not isinstance(transaction, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if len(transaction) != 1:
        raise ValueError(
            "Input must contain exactly one transaction."
        )

    results = predict_transactions(transaction, threshold)

    return {
        "fraud_probability": float(results["Fraud_Probability"].iloc[0]),
        "prediction": int(results["Prediction"].iloc[0]),
        "decision": results["Decision"].iloc[0]
    }