"""Generate 4 clean, high-resolution matplotlib figures for the Beamer presentation from real saved results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 220,
})

BLUE = "#1d4ed8"
TEAL = "#0f766e"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#475569"

sp = np.load(ROOT / "lab/split.npz")
y_dev = sp["y"][sp["dev"]]
y_hold = sp["y"][sp["hold"]]
st = np.load(ROOT / "lab/v3/preds/v4_stack_final.npz")
p_dev, p_hold = st["oof"], st["hold"]


# ------------------------------------------------------------------ Fig 1: Model family comparison (Dev OOF AUC)
def fig_models():
    items = [
        ("Spline Logistic GAM", 0.78433, SLATE),
        ("SupCon Autoencoder (GPU)", 0.78525, TEAL),
        ("VIME Masked AE (GPU)", 0.78585, TEAL),
        ("CatBoost (native cats)", 0.78785, BLUE),
        ("VIME + SupCon + Emb AE (GPU)", 0.78807, TEAL),
        ("LightGBM (BCE)", 0.79104, BLUE),
        ("Focal-Loss LightGBM", 0.79101, AMBER),
        ("XGBoost (hist)", 0.79143, BLUE),
        ("Final Stacked Ensemble", 0.79186, RED),
    ]
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=cols, height=0.64, alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.781, 0.7935)
    ax.set_xlabel("5-Fold Group CV ROC-AUC (Dev OOF, n = 86,736)")
    ax.set_title("Model Family Comparison on Development Cross-Validation", fontweight="bold", pad=10)
    for b, v in zip(bars, vals):
        ax.text(v + 0.00018, b.get_y() + b.get_height() / 2, f"{v:.5f}", va="center", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 2: ROC & PR Curves on Unseen Holdout
def fig_roc_pr():
    fpr, tpr, _ = roc_curve(y_hold, p_hold)
    prec, rec, _ = precision_recall_curve(y_hold, p_hold)
    auc = roc_auc_score(y_hold, p_hold)
    ap = average_precision_score(y_hold, p_hold)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))

    ax1.plot(fpr, tpr, color=BLUE, lw=2.2, label=f"Final Stack (AUC = {auc:.4f})")
    ax1.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.2, label="Random (0.500)")
    # Mark 75% rejected recall operating point
    idx75 = np.argmin(np.abs(tpr - 0.75))
    ax1.scatter([fpr[idx75]], [tpr[idx75]], color=RED, s=55, zorder=5,
                label=f"75% Rej Recall (FPR={fpr[idx75]:.2f})")
    ax1.set_xlabel("False Positive Rate (1 - Approved Recall)")
    ax1.set_ylabel("True Positive Rate (Rejected Recall)")
    ax1.set_title("ROC Curve (Unseen Holdout)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    ax2.plot(rec, prec, color=TEAL, lw=2.2, label=f"Final Stack (AP = {ap:.4f})")
    ax2.axhline(y_hold.mean(), linestyle="--", color="#94a3b8", lw=1.2, label=f"Base rate ({y_hold.mean():.3f})")
    idx75_pr = np.argmin(np.abs(rec - 0.75))
    ax2.scatter([rec[idx75_pr]], [prec[idx75_pr]], color=RED, s=55, zorder=5,
                label=f"75% Recall (Prec={prec[idx75_pr]:.3f})")
    ax2.set_xlabel("Rejected-Class Recall")
    ax2.set_ylabel("Rejected-Class Precision")
    ax2.set_title("Precision-Recall Curve (Unseen Holdout)", fontweight="bold")
    ax2.set_ylim(0, 0.45)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT / "roc_pr_holdout.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 3: Rejected Recall vs Approved Recall / BalAcc
def fig_recall_pareto():
    targets = np.linspace(0.40, 0.90, 26)
    order = np.argsort(-p_hold)
    ys = y_hold[order]
    cum_rec = np.cumsum(ys) / ys.sum()
    n_neg = (ys == 0).sum()
    app_recs, bal_accs, precs = [], [], []
    for t in targets:
        idx = min(int(np.searchsorted(cum_rec, t)), len(ys) - 1)
        tp = int(ys[:idx + 1].sum())
        fp = (idx + 1) - tp
        tn = n_neg - fp
        ar = tn / n_neg
        app_recs.append(ar)
        bal_accs.append(0.5 * (t + ar))
        precs.append(tp / (tp + fp))

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(targets * 100, np.array(app_recs) * 100, color=BLUE, lw=2.2, label="Approved Recall (%)")
    ax.plot(targets * 100, np.array(bal_accs) * 100, color=TEAL, lw=2.2, linestyle="--", label="Balanced Accuracy (%)")
    ax.axvline(75.0, color=RED, linestyle=":", lw=1.6, label="Target: 75% Rejected Recall")
    ax.scatter([75.0], [71.68], color=RED, s=55, zorder=5)
    ax.annotate("75% Rej Recall\n71.7% App Recall\n73.3% Bal Acc",
                xy=(75.0, 71.68), xytext=(56, 62),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
                fontsize=9, fontweight="bold", color=RED,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec=RED, lw=0.8))
    ax.set_xlabel("Rejected-Class Recall (%)")
    ax.set_ylabel("Score (%)")
    ax.set_title("Operating Frontier on Unseen Holdout (n = 21,686)", fontweight="bold")
    ax.set_xlim(40, 90)
    ax.set_ylim(50, 95)
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "recall_pareto.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 4: Dynamic Questioning Tradeoff
def fig_dynamic():
    rep = json.loads((ROOT / "lab/v3/policy/replay_v3.json").read_text())["replay"]
    mean_q = [r["mean_q"] for r in rep]
    agree = [r["agreement"] * 100 for r in rep]
    rej_rec = [r["recall"] * 100 for r in rep]
    mr = [r["max_risk"] for r in rep]

    fig, ax1 = plt.subplots(figsize=(7.4, 3.8))
    l1, = ax1.plot(mean_q, agree, "o-", color=BLUE, lw=2.2, markersize=6, label="Agreement w/ All 8 Qs (%)")
    ax1.set_xlabel("Mean Questions Asked per Applicant (Unseen Holdout, n = 21,686)")
    ax1.set_ylabel("Decision Agreement (%)", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.set_ylim(97.0, 100.3)
    ax1.axvline(5.0, color="#64748b", linestyle=":", lw=1.4)
    ax1.text(5.03, 97.2, "5-question mark", fontsize=8.5, color="#475569")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(mean_q, rej_rec, "s--", color=RED, lw=2.0, markersize=6, label="Rejected-Class Recall (%)")
    ax2.set_ylabel("Rejected-Class Recall (%)", color=RED)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax2.set_ylim(76.5, 79.5)

    # Highlight chosen default max_risk=0.06
    i_def = mr.index(0.06)
    ax1.scatter([mean_q[i_def]], [agree[i_def]], color=AMBER, s=110, zorder=6, edgecolor="black")
    ax1.annotate("Default (max_risk=0.06)\n5.41 mean Qs (median 5)\n99.4% agree | 77.8% Rej Recall",
                 xy=(mean_q[i_def], agree[i_def]), xytext=(5.08, 97.45),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                 fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec=AMBER, lw=0.95))

    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower right", fontsize=8.5, frameon=True)
    ax1.set_title("Asymmetric Dynamic Questioning: Questions vs Accuracy & Recall", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "dynamic_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 5: Clean Architecture Diagram
def fig_architecture():
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=240)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, title_c="white", sub_c="#e2e8f0", fs=9.5, sfs=7.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=sfs, color=sub_c, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c, zorder=4)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",
                                    color="#64748b", lw=1.3), zorder=2)

    # Input box
    box(0.15, 1.55, 2.05, 1.35, "Application Data\n+ 12 Public Tables", "287 Features\n(Pincode Joined)",
        fc="#0f172a", ec="#0f172a", title_c="white", sub_c="#cbd5e1", fs=9.5, sfs=8.0)

    # 6 diverse model components
    models = [
        ("XGBoost (5 seeds)", "hist, depth 5  |  w = 0.29", "#eff6ff", BLUE),
        ("Focal-Loss LightGBM (5 seeds)", "custom gamma=2, alpha=0.65  |  w = 0.19", "#fffbeb", AMBER),
        ("VIME-SupCon AE (3 seeds, GPU)", "masked AE + entity embs  |  w = 0.15", "#f0fdfa", TEAL),
        ("LightGBM BCE (5 seeds)", "15 leaves, nested EB TE  |  w = 0.14", "#eff6ff", BLUE),
        ("CatBoost (3 seeds)", "native ordered categoricals  |  w = 0.12", "#eff6ff", BLUE),
        ("Spline Logistic GAM", "cubic B-splines + one-hot  |  w = 0.11", "#f8fafc", SLATE),
    ]
    ys = np.linspace(3.75, 0.20, 6)
    mh = 0.54
    for (title, sub, fc, ec), y in zip(models, ys):
        box(2.85, y, 3.30, mh, title, sub, fc=fc, ec=ec, title_c="#0f172a", sub_c="#475569", fs=8.8, sfs=7.4)
        arrow(2.26, 2.22, 2.79, y + mh / 2)
        arrow(6.21, y + mh / 2, 6.79, 2.22)

    # Stacker box
    box(6.85, 1.55, 1.75, 1.35, "Non-Negative\nLogit Stacker", "sigmoid(sum w_i z_i)",
        fc=TEAL, ec=TEAL, title_c="white", sub_c="#ccfbf1", fs=9.3, sfs=7.8)

    # Decision box
    box(9.05, 1.55, 1.32, 1.35, "Decision\np >= 0.0519", "75%+ Rej Recall\nDynamic Policy",
        fc=AMBER, ec=AMBER, title_c="white", sub_c="#fef3c7", fs=9.2, sfs=7.6)

    arrow(8.66, 2.22, 8.99, 2.22)

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "architecture.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_models()
    fig_roc_pr()
    fig_recall_pareto()
    fig_dynamic()
    fig_architecture()
    print("Generated 5 presentation figures in presentation/figures/", flush=True)
