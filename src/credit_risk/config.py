"""Central configuration. Paths can be overridden with environment variables."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MONTHS = 6  # months of repayment history per applicant, most recent first
PAY_STATUS = [f"pay_status_{i}" for i in range(1, MONTHS + 1)]
BILL_AMT = [f"bill_amt_{i}" for i in range(1, MONTHS + 1)]
PAY_AMT = [f"pay_amt_{i}" for i in range(1, MONTHS + 1)]

# Inputs the model may use.
APPLICANT_COLUMNS = ["limit_bal", "education", *PAY_STATUS, *BILL_AMT, *PAY_AMT]
# Protected attributes: never model inputs, used only to audit fairness.
PROTECTED_COLUMNS = ["sex", "marriage", "age"]
TARGET = "default"

DATA_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DATA = DATA_DIR / "processed" / "credit.csv"
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_ROOT / "models"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
RANDOM_SEED = 42

# Business assumptions for choosing the approve/decline cut-off.
# Approving someone who defaults loses far more than declining a good customer
# (lost interest margin), so a missed default is weighted more heavily.
COST_FALSE_APPROVE = 5.0  # approve, then customer defaults
COST_FALSE_DECLINE = 1.0  # decline a customer who would have repaid
# Applicants within this PD band just below the cut-off go to manual review.
REVIEW_BAND = 0.03

# Risk grades by probability-of-default upper bound.
GRADES = [("A", 0.05), ("B", 0.10), ("C", 0.20), ("D", 0.35), ("E", 1.0)]
