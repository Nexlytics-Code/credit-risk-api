import numpy as np
import pandas as pd
import pytest

from credit_risk.config import BILL_AMT, PAY_AMT, PAY_STATUS
from credit_risk.data import DataValidationError, clean, validate
from credit_risk.features import FEATURES, build_features


def _applicant(**overrides):
    row = {"limit_bal": 10_000, "education": 2}
    row |= dict(zip(PAY_STATUS, [2, 1, 0, -1, -1, -2], strict=True))
    row |= dict(zip(BILL_AMT, [5000, 4000, 3000, 2000, 1000, 0], strict=True))
    row |= dict(zip(PAY_AMT, [400, 300, 200, 100, 0, 0], strict=True))
    return pd.DataFrame([row | overrides])


def test_feature_columns_and_order():
    assert list(build_features(_applicant()).columns) == FEATURES


def test_feature_values():
    f = build_features(_applicant()).iloc[0]
    assert f["months_overdue_recent"] == 2
    assert f["max_months_overdue"] == 2
    assert f["n_months_late"] == 2
    assert f["n_months_paid_full"] == 2
    assert f["utilisation_recent"] == pytest.approx(0.5)
    assert f["balance_trend"] == pytest.approx(0.5)
    assert f["repayment_ratio_recent"] == pytest.approx(400 / 4000)


def test_zero_bills_do_not_divide_by_zero():
    zeros = dict.fromkeys(BILL_AMT, 0) | dict.fromkeys(PAY_AMT, 0)
    f = build_features(_applicant(**zeros))
    assert np.isfinite(f.to_numpy()).all()


def test_clean_maps_source_columns_and_codes():
    raw = pd.DataFrame(
        {
            "LIMIT_BAL": [1000],
            "SEX": [2],
            "EDUCATION": [6],
            "MARRIAGE": [0],
            "AGE": [30],
            "PAY_0": [1],
            "PAY_2": [0],
            "PAY_3": [0],
            "PAY_4": [0],
            "PAY_5": [0],
            "PAY_6": [0],
            **{f"BILL_AMT{i}": [100] for i in range(1, 7)},
            **{f"PAY_AMT{i}": [10] for i in range(1, 7)},
            "default payment next month": [1],
        }
    )
    df = clean(raw)
    assert df.loc[0, "pay_status_1"] == 1
    assert df.loc[0, "education"] == 4  # undocumented code -> other
    assert df.loc[0, "marriage"] == 3


def test_validate_rejects_missing_columns(applicants):
    with pytest.raises(DataValidationError):
        validate(applicants.drop(columns=["limit_bal"]))


def test_protected_attributes_not_used_as_features():
    assert not {"sex", "marriage", "age"} & set(FEATURES)
