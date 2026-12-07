"""Train V4 GBDT Suite on pruned FeaturesV3 + RTO-level VAHAN + Surgical Top-10 Nested Dual-AE:
  1. v4_topAE_lgb_5seed   (5-seed LightGBM, BCE)
  2. v4_topAE_xgb_5seed   (5-seed XGBoost, BCE)
  3. v4_focal_lgb_5seed   (5-seed LightGBM, custom Focal Loss gamma=2.0, alpha=0.65)
  4. v4_focal_xgb_3seed   (3-seed XGBoost, custom Focal Loss gamma=2.0, alpha=0.65)

All models save DEV OOF + fold-averaged Holdout into lab/v3/preds/.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
sys.path.insert(0, str(ROOT / "lab/fe"))
sys.path.insert(0, str(ROOT / "lab/gbdt"))
sys.path.insert(0, str(ROOT / "lab/v3"))

import common  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2, PinLookup  # noqa: E402

AE_DIR = ROOT / "lab/v3/ae_v2"
EXT_DIR = ROOT / "lab/v3/ext"
PREDS_DIR = ROOT / "lab/v3/preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
THREADS = 4

TOP_AE_COLS = [
    "gdae_pc6", "gdae_pc9", "ddae_mae_lrat", "ddae_core_lrat",
    "ae16_mae_lrat", "ae16_mahal_lrat", "dvae_elbo_lrat",
    "dvae_kl_lrat", "gdae_mse", "ddae_ext_lrat",
]


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def app_rec_at_rej_rec(y, p, target=0.75):
    order = np.argsort(-p)
    ys = y[order]
    rec = np.cumsum(ys) / ys.sum()
    idx = min(int(np.searchsorted(rec, target)), len(ys) - 1)
    pred = np.zeros(len(ys), dtype=int)
    pred[: idx + 1] = 1
    return float(((pred == 0) & (ys == 0)).sum() / (ys == 0).sum())


# Exact stable analytic Focal Loss gradient & hessian for binary logits
def focal_grad_hess(y, z, gamma=2.0, alpha=0.65):
    p = sig(z)
    # Signed probability margin: pt = p if y=1 else 1-p
    pt = np.where(y > 0.5, p, 1.0 - p)
    pt = np.clip(pt, 1e-6, 1.0 - 1e-6)
    at = np.where(y > 0.5, alpha, 1.0 - alpha)
    # Standard BCE grad: (p - y). Focal factor: (1 - pt)^gamma * [1 - gamma * pt * log(pt) / (1 - pt)]
    one_m_pt = 1.0 - pt
    log_pt = np.log(pt)
    # Exact first derivative dL/dz:
    # For y=1: dL/dz = -at * (1-p)^gamma * [gamma * p * (-log p) + (1-p)]
    # For y=0: dL/dz = +at * p^gamma * [gamma * (1-p) * (-log(1-p)) + p]
    u = gamma * pt * (-log_pt) + one_m_pt
    grad = np.where(y > 0.5, -at * (one_m_pt ** (gamma - 1.0)) * pt * u / pt,
                             +at * (one_m_pt ** (gamma - 1.0)) * pt * u / pt)
    # Simplify cleanly:
    sign = np.where(y > 0.5, -1.0, 1.0)
    grad = sign * at * (one_m_pt ** (gamma - 1.0)) * (gamma * pt * (-log_pt) + one_m_pt) * one_m_pt / np.maximum(one_m_pt, 1e-6)
    # Wait: even cleaner exact formula:
    # L(z) = -at * (1 - pt)^gamma * log(pt)
    # d(pt)/dz = sign_pt * pt * (1 - pt), where sign_pt = +1 if y=1 else -1
    # dL/dz = -sign_pt * at * (1 - pt)^gamma * [ (1 - pt) - gamma * pt * log(pt) ]
    sign_pt = np.where(y > 0.5, 1.0, -1.0)
    grad = -sign_pt * at * (one_m_pt ** gamma) * (one_m_pt - gamma * pt * log_pt)
    # Positive upper-bound / Gauss-Newton hessian (numerically rock-solid for GBDT Newton steps)
    hess = at * (one_m_pt ** gamma) * pt * one_m_pt * (1.0 + gamma * (1.0 - log_pt))
    hess = np.clip(hess, 1e-5, None)
    return grad.astype(np.float64), hess.astype(np.float64)


def lgb_focal_obj(preds, train_data):
    return focal_grad_hess(train_data.get_label(), preds, gamma=2.0, alpha=0.65)


def lgb_auc_eval(preds, val_data):
    return "auc", roc_auc_score(val_data.get_label(), sig(preds)), True


def xgb_focal_obj(preds, dtrain):
    return focal_grad_hess(dtrain.get_label(), preds, gamma=2.0, alpha=0.65)


def load_all():
    df = common.read_raw()
    sp = np.load(ROOT / "lab/split.npz")
    dev, hold = sp["dev"], sp["hold"]
    y_dev, y_hold = sp["y"][dev], sp["y"][hold]
    folds = sp["dev_fold"]
    df_dev = df.iloc[dev].reset_index(drop=True)
    df_hold = df.iloc[hold].reset_index(drop=True)

    ext_dev = fv3.extra_features(df_dev)
    ext_hold = fv3.extra_features(df_hold)

    # Append RTO-to-district VAHAN if built
    vd_path = EXT_DIR / "vahan_dist.csv"
    if vd_path.exists():
        pl = PinLookup(path=vd_path)
        p_dev = fv3._clean_pins(df_dev)
        p_hold = fv3._clean_pins(df_hold)
        ext_dev = pd.concat([ext_dev, pl.get(p_dev).add_prefix("x4_vd_").astype(np.float32)], axis=1)
        ext_hold = pd.concat([ext_hold, pl.get(p_hold).add_prefix("x4_vd_").astype(np.float32)], axis=1)
        print(f"Appended RTO-level vahan_dist (+{len(pl.cols)} cols)", flush=True)

    # Load surgical top-10 orthogonal nested AE features per fold
    ae_folds = {}
    for f in range(5):
        d = np.load(AE_DIR / f"ae_v2_fold{f}.npz", allow_pickle=True)
        cols = [str(c) for c in d["cols"]]
        keep_c = [c for c in TOP_AE_COLS if c in cols]
        idx = [cols.index(c) for c in keep_c]
        ae_folds[f] = (
            pd.DataFrame(d["tr"][:, idx], columns=keep_c),
            pd.DataFrame(d["va"][:, idx], columns=keep_c),
            pd.DataFrame(d["ho"][:, idx], columns=keep_c),
        )
    print(f"Loaded surgical top-{len(keep_c)} nested AE cols: {keep_c}", flush=True)
    return df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold, ae_folds


def select_top_cols(df_dev, y_dev, folds, ext_dev, ae_folds, keep_frac=0.75):
    """Prune bottom-25% near-zero gain cols using 5-fold dev gain importance (zero holdout usage)."""
    gains = None
    cols = None
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        fv = FeaturesV2(seed=100).fit(df_dev.loc[tr_m], y_dev[tr_m])
        ae_tr, ae_va, _ = ae_folds[f]
        Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext_dev.loc[tr_m].reset_index(drop=True), ae_tr], axis=1)
        Xva = pd.concat([fv.transform(df_dev.loc[va_m]).astype(np.float32), ext_dev.loc[va_m].reset_index(drop=True), ae_va], axis=1)
        cols = list(Xtr.columns)
        m = lgb.train(
            dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=100,
                 feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                 verbose=-1, n_jobs=THREADS, seed=42 + f),
            lgb.Dataset(Xtr, y_dev[tr_m]), 600, valid_sets=[lgb.Dataset(Xva, y_dev[va_m])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        g = m.feature_importance(importance_type="gain")
        gains = g if gains is None else gains + g
    order = np.argsort(-gains)
    n_keep = int(len(cols) * keep_frac)
    kept = [cols[i] for i in order[:n_keep]]
    # Always keep surgical top AE cols
    for c in TOP_AE_COLS:
        if c in cols and c not in kept:
            kept.append(c)
    print(f"Pruned features: {len(cols)} -> {len(kept)} highest-gain cols", flush=True)
    return kept


def save_report(name, y_dev, oof, hold):
    np.savez_compressed(PREDS_DIR / f"{name}.npz", oof=oof.astype(np.float64), hold=hold.astype(np.float64))
    print(f"[SAVED] {name:24s} | DEV AUC={roc_auc_score(y_dev, oof):.5f} AP={average_precision_score(y_dev, oof):.5f} "
          f"App@75={app_rec_at_rej_rec(y_dev, oof, 0.75):.4f}", flush=True)


def main():
    t0 = time.time()
    df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold, ae_folds = load_all()
    kept_cols = select_top_cols(df_dev, y_dev, folds, ext_dev, ae_folds, keep_frac=0.72)

    lgb_params = dict(
        objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=100,
        feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=6.0,
        verbose=-1, n_jobs=THREADS,
    )
    xgb_params = dict(
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        learning_rate=0.02, max_depth=5, min_child_weight=10,
        subsample=0.85, colsample_bytree=0.22, reg_lambda=15.0, reg_alpha=8.0,
        gamma=0.3, nthread=THREADS,
    )

    oof_lgb, hold_lgb = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_xgb, hold_xgb = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_flgb, hold_flgb = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_fxgb, hold_fxgb = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for s in range(5):
        o_l, h_l = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        o_x, h_x = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        o_fl, h_fl = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        o_fx, h_fx = np.zeros(len(y_dev)), np.zeros(len(y_hold))

        for f in range(5):
            tr_m, va_m = folds != f, folds == f
            fv = FeaturesV2(seed=100 + s).fit(df_dev.loc[tr_m], y_dev[tr_m])
            ae_tr, ae_va, ae_ho = ae_folds[f]
            Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext_dev.loc[tr_m].reset_index(drop=True), ae_tr], axis=1)[kept_cols]
            Xva = pd.concat([fv.transform(df_dev.loc[va_m]).astype(np.float32), ext_dev.loc[va_m].reset_index(drop=True), ae_va], axis=1)[kept_cols]
            Xho = pd.concat([fv.transform(df_hold).astype(np.float32), ext_hold.reset_index(drop=True), ae_ho], axis=1)[kept_cols]

            # 1) Pruned Top-AE LightGBM (BCE)
            dtr = lgb.Dataset(Xtr, y_dev[tr_m])
            dva = lgb.Dataset(Xva, y_dev[va_m], reference=dtr)
            ml = lgb.train({**lgb_params, "seed": 200 + s * 10 + f}, dtr, 2000, valid_sets=[dva],
                           callbacks=[lgb.early_stopping(80, verbose=False)])
            o_l[va_m] = ml.predict(Xva, num_iteration=ml.best_iteration)
            h_l += ml.predict(Xho, num_iteration=ml.best_iteration) / 5.0

            # 2) Pruned Top-AE LightGBM (Custom Focal Loss)
            fparams = {**lgb_params, "objective": lgb_focal_obj, "metric": "None", "seed": 600 + s * 10 + f}
            mfl = lgb.train(fparams, dtr, 2000, valid_sets=[dva], feval=lgb_auc_eval,
                            callbacks=[lgb.early_stopping(80, verbose=False)])
            o_fl[va_m] = sig(mfl.predict(Xva, num_iteration=mfl.best_iteration))
            h_fl += sig(mfl.predict(Xho, num_iteration=mfl.best_iteration)) / 5.0

            # 3) Pruned Top-AE XGBoost (BCE)
            xdtr = xgb.DMatrix(Xtr, label=y_dev[tr_m])
            xdva = xgb.DMatrix(Xva, label=y_dev[va_m])
            xdho = xgb.DMatrix(Xho)
            mx = xgb.train({**xgb_params, "seed": 300 + s * 10 + f}, xdtr, 2000,
                           evals=[(xdva, "va")], early_stopping_rounds=80, verbose_eval=False)
            o_x[va_m] = mx.predict(xdva, iteration_range=(0, mx.best_iteration + 1))
            h_x += mx.predict(xdho, iteration_range=(0, mx.best_iteration + 1)) / 5.0

            # 4) Pruned Top-AE XGBoost (Custom Focal Loss, 3 seeds)
            if s < 3:
                fxp = {**xgb_params, "seed": 700 + s * 10 + f}
                fxp.pop("objective")
                mfx = xgb.train(fxp, xdtr, 2000, obj=xgb_focal_obj,
                                evals=[(xdva, "va")], early_stopping_rounds=80, verbose_eval=False)
                o_fx[va_m] = sig(mfx.predict(xdva, iteration_range=(0, mfx.best_iteration + 1)))
                h_fx += sig(mfx.predict(xdho, iteration_range=(0, mfx.best_iteration + 1))) / 5.0

        oof_lgb += o_l / 5.0; hold_lgb += h_l / 5.0
        oof_xgb += o_x / 5.0; hold_xgb += h_x / 5.0
        oof_flgb += o_fl / 5.0; hold_flgb += h_fl / 5.0
        if s < 3:
            oof_fxgb += o_fx / 3.0; hold_fxgb += h_fx / 3.0
        print(f"  Seed {s} ({time.time()-t0:.0f}s) | LGB={roc_auc_score(y_dev, o_l):.5f} | XGB={roc_auc_score(y_dev, o_x):.5f} "
              f"| Focal-LGB={roc_auc_score(y_dev, o_fl):.5f}", flush=True)

    save_report("v4_topAE_lgb_5seed", y_dev, oof_lgb, hold_lgb)
    save_report("v4_topAE_xgb_5seed", y_dev, oof_xgb, hold_xgb)
    save_report("v4_focal_lgb_5seed", y_dev, oof_flgb, hold_flgb)
    save_report("v4_focal_xgb_3seed", y_dev, oof_fxgb, hold_fxgb)


if __name__ == "__main__":
    main()
