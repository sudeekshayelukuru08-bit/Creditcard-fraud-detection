import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import (
    predict_transaction,
    predict_transactions,
    EXPECTED_FEATURES
)


# Create valid sample input
def create_sample():
    return pd.DataFrame(
        [[0.0] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES
    )


# Test 1: Single transaction prediction
def test_single_transaction_prediction():

    sample = create_sample()

    result = predict_transaction(sample)

    assert "fraud_probability" in result
    assert "prediction" in result
    assert "decision" in result

    assert 0 <= result["fraud_probability"] <= 1


# Test 2: Batch prediction
def test_batch_prediction():

    sample = create_sample()

    results = predict_transactions(sample)

    assert len(results) == 1
    assert "Fraud_Probability" in results.columns
    assert "Prediction" in results.columns
    assert "Decision" in results.columns


# Test 3: Missing feature
def test_missing_feature():

    sample = create_sample()

    sample = sample.drop(columns=["V1"])

    with pytest.raises(ValueError):
        predict_transactions(sample)


# Test 4: Empty DataFrame
def test_empty_input():

    sample = pd.DataFrame(columns=EXPECTED_FEATURES)

    with pytest.raises(ValueError):
        predict_transactions(sample)


# Test 5: Invalid threshold
def test_invalid_threshold():

    sample = create_sample()

    with pytest.raises(ValueError):
        predict_transactions(sample, threshold=1.5)


# Test 6: Missing values
def test_missing_values():

    sample = create_sample()

    sample.loc[0, "V1"] = float("nan")

    with pytest.raises(ValueError):
        predict_transactions(sample)


# Test 7: Non-numeric input
def test_non_numeric_input():

    sample = create_sample().astype(object)

    sample.loc[0, "V1"] = "invalid"

    with pytest.raises((ValueError, TypeError)):
        predict_transactions(sample)
def test_infinite_values():
    sample = create_sample()
    sample.loc[0, "V1"] = float("inf")

    with pytest.raises(ValueError):
        predict_transactions(sample)


def test_reordered_columns():
    sample = create_sample()
    sample = sample[EXPECTED_FEATURES[::-1]]

    results = predict_transactions(sample)

    assert len(results) == 1
    assert "Prediction" in results.columns


def test_extra_columns():
    sample = create_sample()
    sample["Extra_Feature"] = 100

    results = predict_transactions(sample)

    assert len(results) == 1
    assert "Extra_Feature" not in results.columns


def test_invalid_input_type():
    with pytest.raises(TypeError):
        predict_transactions([[0.0] * len(EXPECTED_FEATURES)])