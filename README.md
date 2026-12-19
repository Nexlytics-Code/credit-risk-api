# Credit Risk Scoring API

![CI](https://github.com/dckennedy301/credit-risk-api/actions/workflows/ci.yml/badge.svg)

**Live demo:** [credit.dckennedy.co.za](https://credit.dckennedy.co.za) · **Interactive API docs:** `/docs`

Scores a credit applicant from 6 months of account history and returns a **probability of default (PD)**, a **risk grade (A–E)**, an **approve / review / decline decision**, and the **reason codes** behind it. Lenders need all of these: the PD for pricing and provisioning, the decision for automation, and the reasons because a declined customer must be told why.

## Results (held-out test set, 6,000 customers)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Rule: "worst arrears in 6 months" | 0.716 | 0.43 | 0.40 |
| Logistic regression (traditional scorecard) | 0.758 | 0.52 | 0.42 |
| **XGBoost (this API)** | **0.790** | **0.58** | **0.44** |

Gini and KS are the standard measures of how well a credit score separates defaulters from good payers. Probabilities are well calibrated (Brier score 0.131; see the calibration chart below).

**Business impact.** The approve/decline cut-off is chosen on a separate validation set to minimise expected cost, assuming approving a customer who defaults costs **5×** as much as declining a good customer (an assumption, set in `config.py`). At the chosen cut-off (PD 0.14):

| | Approve everyone | This model |
|---|---|---|
| Approval rate | 100% | 47% |
| Default rate among approved | 22.1% | **8.5%** |
| Expected cost per applicant | 1.11 | **0.55** (−51%) |

The cost ratio drives the approval rate: a lender with higher margins would use a lower ratio, approve more customers and accept more defaults.

### Charts

All four come from the training run behind the live model (`models/report.json`, regenerated with `make charts`). The demo page draws the same charts interactively.

| | |
|---|---|
| ![Training curve: validation AUC levels off and training keeps the best 140 trees](docs/img/training-curve.png) | ![ROC curves: XGBoost 0.79, logistic regression 0.76, rule 0.72](docs/img/roc.png) |
| ![Calibration: predicted and actual default rates line up across risk tenths](docs/img/calibration.png) | ![Expected cost by cut-off: lowest near 14%, half the cost of approving everyone](docs/img/cutoff.png) |

**Why AUC, not accuracy:** only 22% of customers default, so approving everyone is already 78% "accurate" while catching no defaulters. AUC measures how well the model ranks risky customers above safe ones, which is how credit scorecards are judged.

## Fairness

Sex, marital status and age are **excluded from the model** (South Africa's National Credit Act and Constitution prohibit unfair discrimination on these grounds). They are used only to audit outcomes on the test set:

| Group | Approval rate | Default rate if approved | AUC |
|---|---|---|---|
| Female | 48.9% | 8.2% | 0.79 |
| Male | 44.9% | 8.9% | 0.78 |
| Age < 30 | 43.8% | 7.9% | 0.79 |
| Age 30–44 | 51.4% | 8.2% | 0.79 |
| Age 45+ | 42.4% | 10.3% | 0.78 |

Approval-rate ratios are 0.92 (sex) and 0.83 (age), both above the common 0.8 "four-fifths" warning level. The model ranks risk equally well in every group (AUC 0.78–0.79). The 45+ group has the highest default rate among approved customers, which means it is not being treated more harshly; this is worth monitoring.

## Findings from the data

- **"Paid in full" customers default more than "minimum payment" customers** (16.8% vs 12.8% by latest status). This is counter-intuitive, and the model learns it, so "paid in full every month" can appear as a risk-increasing reason code. It is likely a quirk of how repayment status was recorded in the source data. In production I would raise it with the data owner before using the feature, and consider constraining the model (monotonic constraints) so a better payment record can never raise the score.
- **The base default rate is 22%**, far above typical card portfolios. The data comes from Taiwan in 2005, during a credit-card debt crisis, so absolute PDs will not transfer to another market without recalibration.
- **Recent arrears dominate**: months overdue on the latest statement is by far the strongest reason code.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Demo UI |
| GET | `/health` | Liveness and model-loaded check |
| GET | `/model-info` | Model version, cut-off, metrics, fairness audit |
| POST | `/score` | Score one applicant |

```bash
curl -X POST "$URL/score" -H 'Content-Type: application/json' -d '{
  "limit_bal": 50000, "education": 2,
  "pay_status":   [2, 2, 0, 0, 0, 0],
  "bill_amounts": [48000, 47000, 45000, 30000, 28000, 26000],
  "payments":     [0, 1000, 1500, 1200, 1000, 1000]
}'
```

```json
{
  "probability_of_default": 0.6752,
  "grade": "E",
  "decision": "decline",
  "reasons": [
    {"feature": "months_overdue_recent", "description": "Months overdue on the latest statement", "value": 2.0, "impact": 1.283},
    {"feature": "max_months_overdue", "description": "Worst arrears in the last 6 months", "value": 2.0, "impact": 0.405},
    {"feature": "repayment_ratio_avg", "description": "Total payments as a share of total bills", "value": 0.025, "impact": 0.084}
  ],
  "model_version": "20261218-092255"
}
```

Reason codes are SHAP values from XGBoost's built-in TreeSHAP: the factors that pushed this applicant's risk up the most.

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>make data] --> B[Clean + validate]
    B --> C[13 engineered features<br/>arrears, utilisation, repayment ratios]
    C --> D[Train/valid/test split<br/>baselines vs XGBoost]
    D --> E[Cost-based cut-off<br/>fairness audit · calibration]
    E --> F[MLflow tracking]
    E --> G[models/model.json + metadata.json]
    G --> H[FastAPI /score<br/>PD · grade · decision · reasons]
    H --> I[Docker image]
    I --> J[CI: lint → test → train on real data → build → smoke test]
```

Training and the API share one feature function, so features are computed identically in both. The API image contains no training libraries (no scikit-learn or MLflow).

## Run it

```bash
make install          # uv sync + pre-commit hooks
make data             # download the UCI dataset
make train            # train, evaluate, save model, log to MLflow
make serve            # http://localhost:8000/docs
make test             # 17 tests with coverage
make mlflow           # experiment tracking UI on :5000
make docker-build docker-run
make up               # run the API in Docker on this machine, see DEPLOY.md
make site             # static demo page for credit.dckennedy.co.za
```

## Production-readiness checklist

| Area | Status |
|---|---|
| Baselines, held-out test set, calibration | ✅ |
| Explainability (reason codes) | ✅ |
| Fairness audit on protected attributes | ✅ |
| Experiment tracking | MLflow ✅ |
| Tests, lint, pre-commit, CI | ✅ |
| Containerised API | ✅ |
| Monitoring (population stability index, drift) | ⬜ next |
| Monotonic constraints on payment features | ⬜ |

## Data & licence

Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H). CC BY 4.0. Column names converted to snake_case and undocumented category codes grouped as "other".
