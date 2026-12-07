"""Strictly out-of-fold stacking of all V3 models + full Rejected-Recall Pareto evaluation.

Compares against previous best v2_stack on BOTH Dev OOF and locked 20% Holdout.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PREDS_DIR = ROOT / "lab/v3/preds"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def metrics_at_recall(y, p, target_rec):
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    rec = np.cumsum(ys) / ys.sum()
    idx = min(int(np.searchsorted(rec, target_rec)), len(ps) - 1)
    thr = float(ps[idx])
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * prec * r / max(1e-9, prec + r)
    f2 = 5 * prec * r / max(1e-9, 4 * prec + r)
    acc = (tp + tn) / len(y)
    app_rec = tn / max(1, tn + fp)
    bacc = 0.5 * (r + app_rec)
    return dict(thr=thr, rec=r, prec=prec, f1=f1, f2=f2, acc=acc, app_rec=app_rec, bacc=bacc)


def main():
    sp = np.load(ROOT / "lab/split.npz")
    y_dev = sp["y"][sp["dev"]]
    y_hold = sp["y"][sp["hold"]]
    folds = sp["dev_fold"]

    # Load all available V3 models
    files = sorted(PREDS_DIR.glob("v3_*.npz"))
    models = {}
    print("=== INDIVIDUAL V3 MODELS (DEV OOF) ===")
    print(f"{'MODEL':24s} | {'DEV AUC':8s} {'DEV AP':8s} {'DEV LL':8s} {'App@75':7s}")
    print("-" * 66)
    for fp in files:
        nm = fp.stem
        d = np.load(fp)
        oof, hold = d["oof"], d["hold"]
        models[nm] = (oof, hold)
        m75 = metrics_at_recall(y_dev, oof, 0.75)
        print(f"{nm:24s} | {roc_auc_score(y_dev, oof):.5f}  {average_precision_score(y_dev, oof):.5f}  "
              f"{log_loss(y_dev, oof):.5f}  {m75['app_rec']:.4f}")

    # Previous baseline
    v2 = np.load(ROOT / "lab/preds/v2_stack.npz")
    m75_v2 = metrics_at_recall(y_dev, v2["oof"], 0.75)
    print("-" * 66)
    print(f"{'PREV BEST (v2_stack)':24s} | {roc_auc_score(y_dev, v2['oof']):.5f}  {average_precision_score(y_dev, v2['oof']):.5f}  "
          f"{log_loss(y_dev, v2['oof']):.5f}  {m75_v2['app_rec']:.4f}")

    # Build logit matrix
    names = list(models.keys())
    Z_dev = np.column_stack([logit(models[nm][0]) for nm in names])
    Z_hold = np.column_stack([logit(models[nm][1]) for nm in names])

    # Strictly OOF Logistic Regression meta-stacker (L2 regularized, positive weights via non-negative SLSQP logloss)
    oof_stack = np.zeros(len(y_dev))
    hold_stack = np.zeros(len(y_hold))
    weights_folds = []

    def fit_nn_logit(Z, y, l2=1e-2):
        k = Z.shape[1]
        def obj(params):
            w, b = params[:k], params[k]
            z = Z @ w + b
            # numerically stable BCE
            loss = np.mean(np.logaddexp(0, z) - y * z) + l2 * np.sum(w ** 2)
            return loss
        bounds = [(0.0, None)] * k + [(None, None)]
        x0 = np.array([1.0 / k] * k + [0.0])
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
        return res.x[:k], res.x[k]

    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        w, b = fit_nn_logit(Z_dev[tr_m], y_dev[tr_m], l2=1e-5)
        weights_folds.append(w)
        oof_stack[va_m] = sig(Z_dev[va_m] @ w + b)
        hold_stack += sig(Z_hold @ w + b) / 5.0

    w_mean = np.mean(weights_folds, axis=0)
    print("\n=== V3 NON-NEGATIVE LOGIT STACK WEIGHTS (mean over 5 folds) ===")
    for nm, w in sorted(zip(names, w_mean), key=lambda kv: -kv[1]):
        print(f"  {nm:24s}: {w:.4f}")

    np.savez_compressed(PREDS_DIR / "v3_stack_final.npz", oof=oof_stack, hold=hold_stack, names=np.array(names), weights=w_mean)

    print("\n=== HEAD-TO-HEAD: PREV BEST (v2_stack) vs NEW V3 STACK ===")
    for split, y, p_old, p_new in [("DEV OOF", y_dev, v2["oof"], oof_stack), ("LOCKED HOLDOUT", y_hold, v2["hold"], hold_stack)]:
        print(f"\n--- {split} ---")
        print(f"  v2_stack : AUC={roc_auc_score(y, p_old):.5f} | AP={average_precision_score(y, p_old):.5f} | LL={log_loss(y, p_old):.5f}")
        print(f"  v3_stack : AUC={roc_auc_score(y, p_new):.5f} ({roc_auc_score(y, p_new)-roc_auc_score(y, p_old):+.5f}) | "
              f"AP={average_precision_score(y, p_new):.5f} ({average_precision_score(y, p_new)-average_precision_score(y, p_old):+.5f}) | "
              f"LL={log_loss(y, p_new):.5f} ({log_loss(y, p_new)-log_loss(y, p_old):+.5f})")
        print(f"  Rejected-Recall Pareto (v3_stack):")
        for tr in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85]:
            m = metrics_at_recall(y, p_new, tr)
            m0 = metrics_at_recall(y, p_old, tr)
            print(f"    Rec={m['rec']:.4f} | thr={m['thr']:.4f} | Prec={m['prec']:.4f} | F1={m['f1']:.4f} | F2={m['f2']:.4f} | "
                  f"Acc={m['acc']:.4f} | AppRec={m['app_rec']:.4f} ({m['app_rec']-m0['app_rec']:+.4f}) | BalAcc={m['bacc']:.4f}")


if __name__ == "__main__":
    main()
