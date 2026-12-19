"""Static chart images for the README, drawn from models/report.json.

The demo page draws the same charts interactively from the same file.

Usage:
    python -m credit_risk.charts            # writes docs/img/*.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from credit_risk.config import MODEL_DIR  # noqa: E402

# Validated palette (dataviz validator, light mode): model = indigo, comparison =
# orange, reference lines = grey. Text stays in text inks, never series colours.
MODEL = "#4f46e5"
COMPARE = "#e8590c"
CONTEXT = "#9ca3af"
TEXT = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "img"


def _style(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _label(ax, x, y, text, color=TEXT, **kw) -> None:
    ax.annotate(text, (x, y), fontsize=9, color=color, **kw)


def training_curve(r: dict, ax) -> None:
    t = r["training"]
    best = t["best_round"]
    ax.plot(t["rounds"], t["train_auc"], color=COMPARE, lw=2)
    ax.plot(t["rounds"], t["valid_auc"], color=MODEL, lw=2)
    ax.axvline(best, color=CONTEXT, lw=1.2, ls="--")
    v = t["valid_auc"][best - 1]
    ax.scatter([best], [v], s=40, color=MODEL, edgecolor="white", linewidth=2, zorder=3)
    last = t["rounds"][-1]
    _label(ax, last, t["train_auc"][-1], "  Training data", va="center")
    _label(ax, last, t["valid_auc"][-1], "  Validation data", va="center")
    _label(ax, best, v, f"Kept: tree {best}, AUC {v:.3f}  ", ha="right", va="bottom")
    ax.set_xlim(0, last * 1.28)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("AUC")
    _style(ax, "How the model learned", "Training stops when validation AUC stops improving")


def roc(r: dict, ax) -> None:
    names = {
        "xgboost": ("XGBoost", MODEL, "-"),
        "logistic_regression": ("Logistic regression", COMPARE, "-"),
        "rule": ("Worst-arrears rule", CONTEXT, "--"),
    }
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for key, (name, color, ls) in names.items():
        pts = r["roc"][key]["points"]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=color,
            lw=2,
            ls=ls,
            label=f"{name}  AUC {r['roc'][key]['auc']:.2f}",
        )
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXT)
    ax.set_xlabel("Good customers wrongly flagged (false positive rate)")
    ax.set_ylabel("Defaulters caught (true positive rate)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(
        ax,
        "Better than the baselines",
        f"ROC curves on {r['summary']['n_test']:,} unseen test customers",
    )


def calibration(r: dict, ax) -> None:
    c = r["calibration"]
    ax.plot([0, 0.8], [0, 0.8], color=CONTEXT, lw=1.2, ls="--")
    _label(ax, 0.56, 0.50, "Perfect calibration", color=MUTED, rotation=38)
    pred = [b["predicted"] for b in c]
    obs = [b["observed"] for b in c]
    ax.plot(
        pred,
        obs,
        color=MODEL,
        lw=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=2,
    )
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Actual default rate")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    _style(
        ax,
        "Probabilities you can trust",
        "Each dot is a tenth of test customers, grouped by predicted risk",
    )


def cutoff(r: dict, ax) -> None:
    c = r["cutoff"]
    th = c["thresholds"]
    ax.plot(th, c["cost_test"], color=MODEL, lw=2)
    ax.axhline(c["cost_approve_all"], color=CONTEXT, lw=1.2, ls="--")
    _label(
        ax,
        th[-1],
        c["cost_approve_all"],
        "Approve everyone",
        color=MUTED,
        ha="right",
        va="top",
        xytext=(0, -5),
        textcoords="offset points",
    )
    i = th.index(c["chosen"])
    ax.scatter(
        [c["chosen"]],
        [c["cost_test"][i]],
        s=40,
        color=MODEL,
        edgecolor="white",
        linewidth=2,
        zorder=3,
    )
    _label(
        ax,
        c["chosen"],
        c["cost_test"][i],
        f"Cut-off {c['chosen']:.0%}: approve {c['approval_rate_test'][i]:.0%} of applicants",
        va="top",
        xytext=(4, -12),
        textcoords="offset points",
    )
    ax.set_xlabel("Decline cut-off (probability of default)")
    ax.set_ylabel("Expected cost per applicant")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylim(0, None)
    _style(
        ax,
        "Choosing the cut-off",
        "A missed default costs 5, a wrongly declined good customer costs 1 (test data)",
    )


CHARTS = {
    "training-curve": training_curve,
    "roc": roc,
    "calibration": calibration,
    "cutoff": cutoff,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path(MODEL_DIR) / "report.json")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for name, draw in CHARTS.items():
        fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150)
        draw(report, ax)
        fig.tight_layout()
        fig.savefig(args.out / f"{name}.png", facecolor="white")
        plt.close(fig)
        print(f"Wrote {args.out / f'{name}.png'}")


if __name__ == "__main__":
    main()
