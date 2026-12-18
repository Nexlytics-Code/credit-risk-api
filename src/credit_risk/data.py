"""Download, clean and validate the credit dataset; generate fake data for tests/CI.

Source: "Default of Credit Card Clients" (Yeh & Lien, 2009), UCI Machine Learning
Repository, CC BY 4.0. 30,000 credit-card customers in Taiwan, 2005.
"""

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import (
    APPLICANT_COLUMNS,
    BILL_AMT,
    DATA_URL,
    PAY_AMT,
    PAY_STATUS,
    PROCESSED_DATA,
    PROTECTED_COLUMNS,
    RAW_DIR,
    TARGET,
)

log = logging.getLogger(__name__)
REQUIRED_COLUMNS = APPLICANT_COLUMNS + PROTECTED_COLUMNS + [TARGET]

# The source file names the months PAY_0, PAY_2..PAY_6 (there is no PAY_1).
_RENAME = {
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "default payment next month": TARGET,
    **dict(zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], PAY_STATUS, strict=True)),
    **{f"BILL_AMT{i}": c for i, c in enumerate(BILL_AMT, 1)},
    **{f"PAY_AMT{i}": c for i, c in enumerate(PAY_AMT, 1)},
}


class DataValidationError(ValueError):
    """Raised when a table does not match the canonical schema."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise DataValidationError("Data contains missing values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("Target must be 0/1")
    if (df["limit_bal"] <= 0).any():
        raise DataValidationError("Credit limit must be positive")
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=_RENAME)[REQUIRED_COLUMNS].copy()
    # Undocumented codes in the source data are folded into "other".
    df["education"] = df["education"].where(df["education"].between(1, 3), 4)
    df["marriage"] = df["marriage"].where(df["marriage"].between(1, 2), 3)
    return validate(df.astype({c: "int64" for c in ["education", "marriage", "sex", "age"]}))


def download_and_prepare(raw_dir: Path = RAW_DIR, out: Path = PROCESSED_DATA) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    xls = raw_dir / "default of credit card clients.xls"
    if not xls.exists():
        log.info("Downloading %s", DATA_URL)
        with urllib.request.urlopen(DATA_URL, timeout=120) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(raw_dir)
    df = clean(pd.read_excel(xls, header=1, engine="calamine"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Wrote %d rows to %s (default rate %.1f%%)", len(df), out, 100 * df[TARGET].mean())
    return out


def load(path: Path = PROCESSED_DATA) -> pd.DataFrame:
    return validate(pd.read_csv(path))


def make_synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Fake applicants whose default risk rises with late payments and high utilisation.
    Only for exercising the pipeline in tests/CI; never report metrics from it."""
    rng = np.random.default_rng(seed)
    limit = rng.choice([20_000, 50_000, 100_000, 200_000, 400_000], size=n)
    riskiness = rng.beta(2, 5, size=n)
    status = np.clip(rng.poisson(riskiness[:, None] * 3, size=(n, 6)) - 1, -2, 8)
    util = np.clip(riskiness[:, None] + rng.normal(0, 0.15, size=(n, 6)), 0, 1.2)
    bills = (util * limit[:, None]).round()
    pays = (bills * np.clip(1 - riskiness[:, None] + rng.normal(0, 0.2, (n, 6)), 0, 1)).round()
    logit = -3 + 4 * riskiness + 0.5 * np.clip(status[:, 0], 0, None)
    df = pd.DataFrame(
        {
            "limit_bal": limit,
            "education": rng.integers(1, 5, n),
            **dict(zip(PAY_STATUS, status.T, strict=True)),
            **dict(zip(BILL_AMT, bills.T, strict=True)),
            **dict(zip(PAY_AMT, pays.T, strict=True)),
            "sex": rng.integers(1, 3, n),
            "marriage": rng.integers(1, 4, n),
            "age": rng.integers(21, 70, n),
            TARGET: (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
        }
    )
    return validate(df[REQUIRED_COLUMNS])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_and_prepare()
