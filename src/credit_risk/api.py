"""FastAPI service that scores credit applicants.

Run locally:  uvicorn credit_risk.api:app --reload
Docs:         http://localhost:8000/docs
"""

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from credit_risk import __version__
from credit_risk.config import BILL_AMT, MODEL_DIR, MONTHS, PAY_AMT, PAY_STATUS
from credit_risk.model import CreditRiskModel, grade

STATIC_DIR = Path(__file__).parent / "static"
state: dict[str, CreditRiskModel] = {}
_load_lock = threading.Lock()


def load_model() -> CreditRiskModel:
    """Load once, on startup or on first request. WSGI hosts such as cPanel/Passenger
    have no startup event, so the model must also be loadable lazily."""
    with _load_lock:
        if "model" not in state:
            state["model"] = CreditRiskModel.load(MODEL_DIR)
    return state["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    state.clear()


app = FastAPI(
    title="Credit Risk Scoring API",
    description="Probability of default, risk grade, decision and reason codes for a "
    "credit applicant, from 6 months of account history.",
    version=__version__,
    lifespan=lifespan,
)

SixMonths = Annotated[list[float], Field(min_length=MONTHS, max_length=MONTHS)]


class Applicant(BaseModel):
    limit_bal: float = Field(..., gt=0, description="Credit limit")
    education: int = Field(
        ..., ge=1, le=4, description="1 graduate, 2 university, 3 school, 4 other"
    )
    pay_status: SixMonths = Field(
        ...,
        description="Repayment status per month, most recent first: -2 no spending, "
        "-1 paid in full, 0 minimum paid, 1-9 months overdue",
    )
    bill_amounts: SixMonths = Field(..., description="Statement balance, most recent first")
    payments: SixMonths = Field(..., description="Amount paid, most recent first")

    model_config = {
        "json_schema_extra": {
            "example": {
                "limit_bal": 50000,
                "education": 2,
                "pay_status": [2, 2, 0, 0, 0, 0],
                "bill_amounts": [48000, 47000, 45000, 30000, 28000, 26000],
                "payments": [0, 1000, 1500, 1200, 1000, 1000],
            }
        }
    }


class Reason(BaseModel):
    feature: str
    description: str
    value: float
    impact: float = Field(..., description="Contribution to risk (log-odds, SHAP)")


class ScoreResponse(BaseModel):
    probability_of_default: float
    grade: str = Field(..., description="A (lowest risk) to E (highest)")
    decision: str = Field(..., description="approve, review or decline")
    reasons: list[Reason] = Field(..., description="Top factors that increased the risk")
    model_version: str


def get_model() -> CreditRiskModel:
    try:
        return load_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model not available") from exc


def to_frame(applicant: Applicant) -> pd.DataFrame:
    row = {"limit_bal": applicant.limit_bal, "education": applicant.education}
    row |= dict(zip(PAY_STATUS, applicant.pay_status, strict=True))
    row |= dict(zip(BILL_AMT, applicant.bill_amounts, strict=True))
    row |= dict(zip(PAY_AMT, applicant.payments, strict=True))
    return pd.DataFrame([row])


@app.get("/health")
def health() -> dict:
    try:
        load_model()
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info() -> dict:
    meta = get_model().metadata
    return {
        "version": meta.version,
        "trained_on": meta.trained_on,
        "threshold": meta.threshold,
        "review_band": meta.review_band,
        "metrics": meta.metrics,
        "fairness": meta.fairness,
    }


@app.post("/score", response_model=ScoreResponse)
def score(applicant: Applicant) -> ScoreResponse:
    model = get_model()
    frame = to_frame(applicant)
    pd_value = float(model.predict_pd(frame)[0])
    return ScoreResponse(
        probability_of_default=round(pd_value, 4),
        grade=grade(pd_value),
        decision=model.decision(pd_value),
        reasons=model.reason_codes(frame)[0],
        model_version=model.metadata.version,
    )


# The demo UI, served from "/". Mounted last so API routes take precedence.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
