"""Feature engineering shared by training and the API (no train/serve skew).

Repayment status codes in the source data: -2 no spending, -1 paid in full,
0 minimum paid (revolving), 1..9 = number of months payment is overdue.
"""

import numpy as np
import pandas as pd

from credit_risk.config import BILL_AMT, PAY_AMT, PAY_STATUS

# Plain-English text for each feature, used to explain decisions (reason codes).
FEATURE_DESCRIPTIONS = {
    "limit_bal": "Credit limit",
    "education": "Education level",
    "months_overdue_recent": "Months overdue on the latest statement",
    "max_months_overdue": "Worst arrears in the last 6 months",
    "n_months_late": "Number of late months in the last 6 months",
    "n_months_paid_full": "Number of months paid in full",
    "utilisation_recent": "Current balance as a share of the credit limit",
    "utilisation_avg": "Average balance as a share of the credit limit",
    "utilisation_max": "Highest balance as a share of the credit limit",
    "balance_trend": "Change in balance over 6 months (relative to limit)",
    "repayment_ratio_recent": "Latest payment as a share of the previous bill",
    "repayment_ratio_avg": "Total payments as a share of total bills",
    "payment_to_limit_avg": "Average payment as a share of the credit limit",
}
FEATURES = list(FEATURE_DESCRIPTIONS)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applicant columns in, model features out (one row per applicant)."""
    status = df[PAY_STATUS].to_numpy(dtype=float)
    bills = df[BILL_AMT].to_numpy(dtype=float)
    pays = df[PAY_AMT].to_numpy(dtype=float)
    limit = df["limit_bal"].to_numpy(dtype=float)[:, None]
    overdue = np.clip(status, 0, None)
    util = bills / limit
    total_bills = np.clip(bills.sum(axis=1), 1, None)
    # Payment in month i settles the bill from month i+1 (one month earlier).
    prev_bill = np.clip(bills[:, 1], 1, None)

    out = pd.DataFrame(index=df.index)
    out["limit_bal"] = limit[:, 0]
    out["education"] = df["education"].to_numpy(dtype=float)
    out["months_overdue_recent"] = overdue[:, 0]
    out["max_months_overdue"] = overdue.max(axis=1)
    out["n_months_late"] = (status > 0).sum(axis=1)
    out["n_months_paid_full"] = (status == -1).sum(axis=1)
    out["utilisation_recent"] = util[:, 0]
    out["utilisation_avg"] = util.mean(axis=1)
    out["utilisation_max"] = util.max(axis=1)
    out["balance_trend"] = (bills[:, 0] - bills[:, -1]) / limit[:, 0]
    out["repayment_ratio_recent"] = np.clip(pays[:, 0] / prev_bill, 0, 5)
    out["repayment_ratio_avg"] = np.clip(pays.sum(axis=1) / total_bills, 0, 5)
    out["payment_to_limit_avg"] = (pays / limit).mean(axis=1)
    return out[FEATURES]
