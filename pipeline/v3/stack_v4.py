"""V4 Meta-Stacker: compares Non-Negative Logit Stack, Per-Fold Rank-Probit Stack, and Hybrid Stack
across ALL V4 + V3 + V2 diverse models (GBDTs, Focal-GBDTs, Surgical Top-AE GBDTs, VIME-AE, SupCon-AE,
Sup-AE, TabResNet, TabM-AE, DAE-MLP, Spline-LR).

Selection is strictly on 5-fold Dev OOF; Locked 20% Holdout is reported for the selected stack.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PREDS_DIR = ROOT / "lab/v3/preds"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def probit_rank_oof(oof, hold, folds):
    """Per-fold rank-probit normalization (removes fold calibration drift in NNs & Focal models)."""
    z_oof = np.zeros_like(oof)
    for f in range(5):
        m = folds == f
        r = (rankdata(oof[m]) - 0.5) / m.sum()
        z_oof[m] = norm.ppf(np.clip(r, 1e-5, 1 - 1e-5))
    r_h = (rankdata(hold) - 0.5) / len(hold)
    z_hold = norm.ppf(np.clip(r_h, 1e-5, 1 - 1e-5))
    return z_oof, z_hold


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


def fit_nn_stack(Z_dev, Z_hold, y_dev, folds, l2=1e-4):
    oof = np.zeros(len(y_dev))
    hold = np.zeros(len(Z_hold))
    ws = []
    k = Z_dev.shape[1]
    for f in range(5):
        tr, va = folds != f, folds == f
        def obj_grad(th):
            w, b = th[:k], th[k]
            z = Z_dev[tr] @ w + b
            p = sig(z)
            loss = np.mean(np.logaddexp(0, z) - y_dev[tr] * z) + l2 * np.sum(w ** 2)
            diff = (p - y_dev[tr]) / len(z)
            gw = Z_dev[tr].T @ diff + 2.0 * l2 * w
            gb = np.sum(diff)
            return loss, np.append(gw, gb)
        res = minimize(obj_grad, [1.0 / k] * k + [0.0], jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * k + [(None, None)])
        w, b = res.x[:k], res.x[k]
        ws.append(w)
        oof[va] = sig(Z_dev[va] @ w + b)
        hold += sig(Z_hold @ w + b) / 5.0
    return oof, hold, np.mean(ws, axis=0)


def main():
    sp = np.load(ROOT / "lab/split.npz")
    y_dev, y_hold, folds = sp["y"][sp["dev"]], sp["y"][sp["hold"]], sp["dev_fold"]
    v2 = np.load(ROOT / "lab/preds/v2_stack.npz")
    v3 = np.load(PREDS_DIR / "v3_stack_final.npz")

    # Collect all V4 + V3 + V2 models
    cands = []
    for fp in sorted(PREDS_DIR.glob("v*.npz")):
        if "stack" in fp.stem:
            continue
        cands.append((fp.stem, fp))
    for nm in ("v2_lgb5", "v2_cat5"):
        p = ROOT / f"lab/preds/{nm}.npz"
        if p.exists():
            cands.append((nm, p))

    print("=== ALL AVAILABLE MODELS (DEV OOF) ===")
    print(f"{'MODEL':24s} | {'DEV AUC':8s} {'DEV AP':8s} {'App@75':7s} | {'RANK-AUC':8s}")
    print("-" * 68)
    names, oofs, holds, ro, rh = [], [], [], [], []
    for nm, fp in cands:
        d = np.load(fp)
        o, h = d["oof"], d["hold"]
        z_o, z_h = probit_rank_oof(o, h, folds)
        names.append(nm); oofs.append(o); holds.append(h); ro.append(z_o); rh.append(z_h)
        m75 = metrics_at_recall(y_dev, o, 0.75)
        print(f"{nm:24s} | {roc_auc_score(y_dev, o):.5f}  {average_precision_score(y_dev, o):.5f}  "
              f"{m75['app_rec']:.4f}  | {roc_auc_score(y_dev, z_o):.5f}")

    # 1) Logit stack
    Zl_dev = np.column_stack([logit(o) for o in oofs])
    Zl_hold = np.column_stack([logit(h) for h in holds])
    o_log, h_log, w_log = fit_nn_stack(Zl_dev, Zl_hold, y_dev, folds, l2=1e-4)

    # 2) Per-fold rank-probit stack
    Zr_dev = np.column_stack(ro)
    Zr_hold = np.column_stack(rh)
    o_rk, h_rk, w_rk = fit_nn_stack(Zr_dev, Zr_hold, y_dev, folds, l2=1e-4)

    # 3) Hybrid (logit for BCE GBDTs/LR + per-fold rank-probit for Focal & Neural/AE models)
    Zh_dev, Zh_hold = [], []
    for nm, o, h, zo, zh in zip(names, oofs, holds, ro, rh):
        if any(k in nm for k in ("focal", "ae", "vime", "supcon", "dae", "tabm", "resmlp")):
            Zh_dev.append(zo); Zh_hold.append(zh)
        else:
            Zh_dev.append(logit(o)); Zh_hold.append(logit(h))
    Zh_dev = np.column_stack(Zh_dev)
    Zh_hold = np.column_stack(Zh_hold)
    o_hyb, h_hyb, w_hyb = fit_nn_stack(Zh_dev, Zh_hold, y_dev, folds, l2=1e-4)

    print("\n=== STACK COMPARISON (STRICTLY OOF DEV) ===")
    stacks = [
        ("v2_stack (old)", v2["oof"], v2["hold"], None),
        ("v3_stack (v4.0)", v3["oof"], v3["hold"], None),
        ("v4_logit_stack", o_log, h_log, w_log),
        ("v4_rank_stack", o_rk, h_rk, w_rk),
        ("v4_hybrid_stack", o_hyb, h_hyb, w_hyb),
    ]
    for nm, o, h, _ in stacks:
        m75 = metrics_at_recall(y_dev, o, 0.75)
        print(f"  {nm:20s} | DEV AUC={roc_auc_score(y_dev, o):.5f} AP={average_precision_score(y_dev, o):.5f} "
              f"LL={log_loss(y_dev, o):.5f} App@75={m75['app_rec']:.4f}")

    # Pick winner strictly on DEV AUC
    best_nm, best_o, best_h, best_w = max(stacks[2:], key=lambda x: roc_auc_score(y_dev, x[1]))
    print(f"\nSELECTED WINNER (by DEV OOF AUC): {best_nm}")
    print("Weights:", {n: round(float(w), 4) for n, w in sorted(zip(names, best_w), key=lambda kv: -kv[1]) if w > 0.005})

    np.savez_compressed(PREDS_DIR / "v4_stack_final.npz", oof=best_o, hold=best_h, names=np.array(names), weights=best_w)

    print(f"\n=== LOCKED 20% UNSEEN HOLDOUT REVEAL ({best_nm}) ===")
    for nm, o, h, _ in [stacks[0], stacks[1], (best_nm, best_o, best_h, best_w)]:
        m75 = metrics_at_recall(y_hold, h, 0.75)
        print(f"  {nm:20s} | HOLD AUC={roc_auc_score(y_hold, h):.5f} AP={average_precision_score(y_hold, h):.5f} "
              f"LL={log_loss(y_hold, h):.5f} App@75={m75['app_rec']:.4f}")

    print(f"\n--- Rejected-Recall Pareto ({best_nm}, Unseen Holdout) ---")
    for tr in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85]:
        m = metrics_at_recall(y_hold, best_h, tr)
        m3 = metrics_at_recall(y_hold, v3["hold"], tr)
        print(f"  Rec={m['rec']:.4f} | thr={m['thr']:.4f} | Prec={m['prec']:.4f} | F1={m['f1']:.4f} | F2={m['f2']:.4f} | "
              f"Acc={m['acc']:.4f} | AppRec={m['app_rec']:.4f} ({m['app_rec']-m3['app_rec']:+.4f} vs v4.0) | BalAcc={m['bacc']:.4f}")


if __name__ == "__main__":
    main()
