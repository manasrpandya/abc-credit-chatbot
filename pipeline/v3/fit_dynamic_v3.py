"""Fit & evaluate an Asymmetric Dynamic-Questioning Policy on the V3 + Autoencoder Stack at the 0.75 Rejected-Recall cut.

Prioritizes catching DECLINED loans (3x asymmetric penalty on stopping early and missing a DECLINED decision)
while keeping average questions < 5 on the locked holdout.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from creditbot import features as fx  # noqa: E402
from creditbot.policy import Policy, action_names, policy_row  # noqa: E402
from pipeline.data import dev_folds, load, locked_split  # noqa: E402
from pipeline.export import compact_trees, write_json  # noqa: E402
from pipeline.partial import FoldModels, WithFinal, drop_fields, replay, scores  # noqa: E402

qs = fx.questions


def fit_asymmetric_policy(dev_models, t_dev, y_dev, folds, p_dev_full, partial_cal, cut, fn_weight=3.0):
    """Fit a LightGBM risk estimator predicting P(flip), with fn_weight on missed-DECLINED flips."""
    rng = np.random.default_rng(42)
    full_dec = p_dev_full >= cut
    xs, ys, ws = [], [], []
    # Use dev_models.partial (already fit on dev) across random partial states
    n = len(y_dev)
    for rep in range(4):
        k = rng.integers(1, len(qs), n)
        rank = np.argsort(rng.random((n, len(qs))), axis=1).argsort(axis=1)
        known = rank < k[:, None]
        for q, before in fx.needs.items():
            known[:, qs.index(before)] |= known[:, qs.index(q)]

        p_now = dev_models.probability(t_dev, known)
        dec_now = p_now >= cut
        flip_now = (dec_now != full_dec).astype(float)
        # Asymmetric sample weight: missing a DECLINED decision (full=1, now=0) is fn_weight x worse!
        w_now = np.where((full_dec == 1) & (dec_now == 0), fn_weight, 1.0)
        xs.append(policy_row(p_now, known, "", cut))
        ys.append(flip_now)
        ws.append(w_now)

        # Also sample one next-question action per row
        for name in action_names:
            ok = Policy.allowed_mask(name, known)
            if not ok.any():
                continue
            idx = np.where(ok)[0]
            if len(idx) > 8000:
                idx = rng.choice(idx, 8000, replace=False)
            kn2 = known[idx].copy()
            for q in Policy.action_questions(name):
                kn2[:, qs.index(q)] = True
            p_next = dev_models.probability(fx.take(t_dev, idx), kn2)
            dec_next = p_next >= cut
            flip_next = (dec_next != full_dec[idx]).astype(float)
            w_next = np.where((full_dec[idx] == 1) & (dec_next == 0), fn_weight, 1.0)
            xs.append(policy_row(p_now[idx], known[idx], name, cut))
            ys.append(flip_next)
            ws.append(w_next)

    X = np.vstack(xs)
    Y = np.concatenate(ys)
    W = np.concatenate(ws)
    clf = lgb.LGBMClassifier(
        objective="binary", learning_rate=0.05, n_estimators=220, num_leaves=31,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1,
    )
    clf.fit(X, Y, sample_weight=W)
    return Policy(compact_trees(clf.booster_), cut=float(cut), max_risk=0.05, always=["age"])


def main():
    t0 = time.time()
    v3 = np.load(ROOT / "lab/v3/preds/v3_stack_final.npz")
    p_dev = v3["oof"]
    p_test = v3["hold"]

    _, t, y, groups = load()
    t = fx.blank_out(t, drop_fields())
    t["row"] = np.zeros(len(y), dtype=int)
    dev, test = locked_split(y, groups)
    t_dev, y_dev = fx.take(t, dev), y[dev]
    t_dev["row"] = np.arange(len(dev))
    t_test, y_test = fx.take(t, test), y[test]
    t_test["row"] = np.arange(len(test))

    # Choose dev-OOF threshold for 0.75 rejected-class recall
    order = np.argsort(-p_dev)
    ys_s = y_dev[order]
    idx = min(int(np.searchsorted(np.cumsum(ys_s) / ys_s.sum(), 0.75)), len(ys_s) - 1)
    cut_75 = float(p_dev[order][idx])
    print(f"V3 Dev-OOF threshold for 0.75 Rejected Recall: {cut_75:.5f}", flush=True)

    policy_now = json.loads((ROOT / "server/creditbot/model/policy.json").read_text())
    partial_cal = policy_now["partial_calibration"]
    with open(ROOT / "runs/partial_dev.pkl", "rb") as f:
        dev_models = pickle.load(f)["models"]

    on_dev = WithFinal(dev_models.look, dev_models.rates, dev_models.partial, partial_cal, p_dev)
    on_test = WithFinal(dev_models.look, dev_models.rates, dev_models.partial, partial_cal, p_test)
    folds = dev_folds(y_dev, groups[dev])

    print("Fitting Asymmetric Dynamic Policy (fn_weight=3.0)...", flush=True)
    policy = fit_asymmetric_policy(on_dev, t_dev, y_dev, folds, p_dev, partial_cal, cut_75, fn_weight=3.0)
    print(f"Policy fitted in {time.time() - t0:.1f}s", flush=True)

    full_dec = p_test >= cut_75
    full_s = scores(full_dec, y_test)
    print(f"\n=== FULL 8-QUESTION V3 STACK ON LOCKED HOLDOUT (cut={cut_75:.5f}) ===")
    print(f"  AUC={roc_auc_score(y_test, p_test):.5f} | RejRecall={full_s['recall']:.4f} | Prec={full_s['precision']:.4f} "
          f"| F1={full_s['f1']:.4f} | Acc={full_s['accuracy']:.4f}")

    print(f"\n=== ASYMMETRIC DYNAMIC QUESTIONING REPLAY ON LOCKED HOLDOUT (n={len(y_test)}) ===")
    print(f"{'max_risk':9s} | {'MeanQ':6s} {'MedQ':5s} {'<=5Q%':6s} | {'Agree':7s} | {'RejRec':7s} {'AppRec':7s} {'Acc':7s} {'Prec':7s}")
    print("-" * 82)
    results = []
    best_pol_risk = 0.08
    for mr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        dec, asked, risk = replay(on_test, policy, t_test, y_test, cut_75, mr, ["age"])
        s = scores(dec, y_test)
        app_rec = float(((dec == 0) & (y_test == 0)).sum() / (y_test == 0).sum())
        agree = float((dec == full_dec).mean())
        le5 = float((asked <= 5).mean())
        print(f"{mr:9.3f} | {asked.mean():6.2f} {np.median(asked):5.1f} {le5*100:5.1f}% | {agree:7.4f} | "
              f"{s['recall']:7.4f} {app_rec:7.4f} {s['accuracy']:7.4f} {s['precision']:7.4f}", flush=True)
        results.append({
            "max_risk": mr, "mean_q": round(float(asked.mean()), 2), "median_q": float(np.median(asked)),
            "pct_le5": round(le5, 4), "agreement": round(agree, 4), **s, "app_recall": round(app_rec, 4),
        })

    # Save policy JSON (for V3 model)
    pol_out = {**policy.to_dict(), "max_risk": best_pol_risk, "partial_calibration": partial_cal, "fn_weight": 3.0}
    out_dir = ROOT / "lab/v3/policy"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "policy_v3.json", pol_out)
    (out_dir / "replay_v3.json").write_text(json.dumps({
        "cut_75": cut_75, "full": full_s, "replay": results
    }, indent=2))
    print(f"\nSaved asymmetric V3 policy to {out_dir / 'policy_v3.json'}", flush=True)


if __name__ == "__main__":
    main()
