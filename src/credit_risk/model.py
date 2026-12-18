"""The scoring model: probability of default, grade, decision and reason codes."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from credit_risk.config import GRADES
from credit_risk.features import FEATURE_DESCRIPTIONS, FEATURES, build_features

MODEL_FILE = "model.json"
META_FILE = "metadata.json"
# Ignore negligible contributions so reason codes only name factors that matter.
MIN_REASON_IMPACT = 0.01


@dataclass
class ModelMetadata:
    version: str
    feature_names: list[str]
    threshold: float  # PD at or above which an applicant is declined
    review_band: float  # PD band below the threshold that goes to manual review
    trained_on: str
    metrics: dict = field(default_factory=dict)
    fairness: dict = field(default_factory=dict)


def grade(pd_value: float) -> str:
    return next(g for g, upper in GRADES if pd_value < upper or upper == 1.0)


class CreditRiskModel:
    """Wraps a native XGBoost Booster, so inference needs no scikit-learn."""

    def __init__(self, booster: xgb.Booster, metadata: ModelMetadata):
        self.booster = booster
        self.metadata = metadata

    def _matrix(self, applicants: pd.DataFrame) -> xgb.DMatrix:
        return xgb.DMatrix(build_features(applicants), feature_names=FEATURES)

    def predict_pd(self, applicants: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._matrix(applicants))

    def decision(self, pd_value: float) -> str:
        if pd_value >= self.metadata.threshold:
            return "decline"
        if pd_value >= self.metadata.threshold - self.metadata.review_band:
            return "review"
        return "approve"

    def reason_codes(self, applicants: pd.DataFrame, top_n: int = 3) -> list[list[dict]]:
        """Features that pushed each applicant's risk up the most (SHAP values from
        XGBoost's built-in TreeSHAP). Lenders must be able to explain a decline."""
        contribs = self.booster.predict(self._matrix(applicants), pred_contribs=True)[:, :-1]
        features = build_features(applicants)
        result = []
        for row, values in zip(contribs, features.itertuples(index=False), strict=True):
            order = np.argsort(-row)[:top_n]
            result.append(
                [
                    {
                        "feature": FEATURES[i],
                        "description": FEATURE_DESCRIPTIONS[FEATURES[i]],
                        "value": round(float(values[i]), 3),
                        "impact": round(float(row[i]), 3),
                    }
                    for i in order
                    if row[i] >= MIN_REASON_IMPACT
                ]
            )
        return result

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / MODEL_FILE)
        (directory / META_FILE).write_text(json.dumps(asdict(self.metadata), indent=2))

    @classmethod
    def load(cls, directory: Path) -> "CreditRiskModel":
        meta = ModelMetadata(**json.loads((directory / META_FILE).read_text()))
        booster = xgb.Booster()
        booster.load_model(directory / MODEL_FILE)
        return cls(booster, meta)
