"""Train diverse V3 models (LightGBM, XGBoost, CatBoost, Spline-LR) on 5 dev folds + fold-avg holdout.

All model selection & stacking uses DEV OOF only. Holdout is saved alongside for final reporting only.
Usage:
  .venv/bin/python -u lab/v3/train_v3_models.py lgb xgb cat lr
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
sys.path.insert(0, str(ROOT / "lab/fe"))
sys.path.insert(0, str(ROOT / "lab/gbdt"))
sys.path.insert(0, str(ROOT / "lab/v3"))

import common  # noqa: E402
import feats  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2, PinLookup  # noqa: E402

PREDS_DIR = ROOT / "lab/v3/preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
THREADS = 4


def app_rec_at_rej_rec(y, p, target=0.75):
    order = np.argsort(-p)
    ys = y[order]
    rec = np.cumsum(ys) / ys.sum()
    idx = min(int(np.searchsorted(rec, target)), len(ys) - 1)
    pred = np.zeros(len(ys), dtype=int)
    pred[: idx + 1] = 1
    tn = ((pred == 0) & (ys == 0)).sum()
    return float(tn / (ys == 0).sum())


def load_splits():
    df = common.read_raw()
    sp = np.load(ROOT / "lab/split.npz")
    dev, hold = sp["dev"], sp["hold"]
    y_dev, y_hold = sp["y"][dev], sp["y"][hold]
    folds = sp["dev_fold"]
    df_dev = df.iloc[dev].reset_index(drop=True)
    df_hold = df.iloc[hold].reset_index(drop=True)
    ext_dev = fv3.extra_features(df_dev)
    ext_hold = fv3.extra_features(df_hold)
    return df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold


def report_and_save(name, y_dev, oof, y_hold, hold):
    np.savez_compressed(PREDS_DIR / f"{name}.npz", oof=oof.astype(np.float64), hold=hold.astype(np.float64))
    print(f"[SAVED] {name:24s} | DEV  AUC={roc_auc_score(y_dev, oof):.5f} AP={average_precision_score(y_dev, oof):.5f} "
          f"LL={log_loss(y_dev, oof):.5f} App@75={app_rec_at_rej_rec(y_dev, oof, 0.75):.4f}", flush=True)


def run_lgb(df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold, seeds=5):
    t0 = time.time()
    params_base = dict(
        objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=100,
        feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
        verbose=-1, n_jobs=THREADS,
    )
    params_deep = dict(
        objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200,
        feature_fraction=0.25, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, lambda_l1=5.0,
        verbose=-1, n_jobs=THREADS,
    )
    oof_b, hold_b = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_d, hold_d = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for s in range(seeds):
        oof_s, hold_s = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        oof_sd, hold_sd = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        for f in range(5):
            tr_m, va_m = folds != f, folds == f
            fv = FeaturesV2(seed=100 + s).fit(df_dev.loc[tr_m], y_dev[tr_m])
            Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext_dev.loc[tr_m].reset_index(drop=True)], axis=1)
            Xva = pd.concat([fv.transform(df_dev.loc[va_m]).astype(np.float32), ext_dev.loc[va_m].reset_index(drop=True)], axis=1)
            Xho = pd.concat([fv.transform(df_hold).astype(np.float32), ext_hold.reset_index(drop=True)], axis=1)

            dtr = lgb.Dataset(Xtr, y_dev[tr_m])
            dva = lgb.Dataset(Xva, y_dev[va_m], reference=dtr)
            m = lgb.train({**params_base, "seed": 200 + s * 10 + f}, dtr, 2000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(80, verbose=False)])
            oof_s[va_m] = m.predict(Xva, num_iteration=m.best_iteration)
            hold_s += m.predict(Xho, num_iteration=m.best_iteration) / 5.0

            if s < 3:
                md = lgb.train({**params_deep, "seed": 500 + s * 10 + f}, dtr, 2000, valid_sets=[dva],
                               callbacks=[lgb.early_stopping(80, verbose=False)])
                oof_sd[va_m] = md.predict(Xva, num_iteration=md.best_iteration)
                hold_sd += md.predict(Xho, num_iteration=md.best_iteration) / 5.0

        oof_b += oof_s / seeds
        hold_b += hold_s / seeds
        if s < 3:
            oof_d += oof_sd / 3.0
            hold_d += hold_sd / 3.0
        print(f"  LGB seed {s} done ({time.time()-t0:.0f}s) | seed AUC={roc_auc_score(y_dev, oof_s):.5f}", flush=True)

    report_and_save("v3_lgb_5seed", y_dev, oof_b, y_hold, hold_b)
    report_and_save("v3_lgb_deep_3seed", y_dev, oof_d, y_hold, hold_d)


def run_xgb(df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold, seeds=3):
    t0 = time.time()
    params = dict(
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        learning_rate=0.02, max_depth=5, min_child_weight=10,
        subsample=0.85, colsample_bytree=0.20, reg_lambda=15.0, reg_alpha=8.0,
        gamma=0.3, nthread=THREADS,
    )
    oof, hold = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    for s in range(seeds):
        oof_s, hold_s = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        for f in range(5):
            tr_m, va_m = folds != f, folds == f
            fv = FeaturesV2(seed=100 + s).fit(df_dev.loc[tr_m], y_dev[tr_m])
            Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext_dev.loc[tr_m].reset_index(drop=True)], axis=1)
            Xva = pd.concat([fv.transform(df_dev.loc[va_m]).astype(np.float32), ext_dev.loc[va_m].reset_index(drop=True)], axis=1)
            Xho = pd.concat([fv.transform(df_hold).astype(np.float32), ext_hold.reset_index(drop=True)], axis=1)
            dtr = xgb.DMatrix(Xtr, label=y_dev[tr_m])
            dva = xgb.DMatrix(Xva, label=y_dev[va_m])
            dho = xgb.DMatrix(Xho)
            m = xgb.train({**params, "seed": 300 + s * 10 + f}, dtr, num_boost_round=2000,
                          evals=[(dva, "va")], early_stopping_rounds=80, verbose_eval=False)
            oof_s[va_m] = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
            hold_s += m.predict(dho, iteration_range=(0, m.best_iteration + 1)) / 5.0
        oof += oof_s / seeds
        hold += hold_s / seeds
        print(f"  XGB seed {s} done ({time.time()-t0:.0f}s) | seed AUC={roc_auc_score(y_dev, oof_s):.5f}", flush=True)
    report_and_save("v3_xgb_3seed", y_dev, oof, y_hold, hold)


def run_cat(df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold, seeds=5):
    t0 = time.time()
    pin_lkp = PinLookup()
    cat_cols = list(feats.CAT_COLS) + ["c11_district"]
    # Attach c11_district as categorical from lab/ext/pincode.csv
    pcsv = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})[["pincode", "c11_district"]]
    pcsv["pincode"] = pcsv["pincode"].str.zfill(6)
    dist_map = pcsv.set_index("pincode")["c11_district"].fillna("").to_dict()

    def prep_cat(raw_df, bldr, ext_part):
        t = feats.clean(raw_df)
        num_df = bldr.transform(t)
        pin_num = pin_lkp.get(t.Pincode.to_numpy()).add_prefix("xp_").astype(np.float32)
        cats = t[feats.CAT_COLS].fillna("").astype(str).reset_index(drop=True)
        cats["c11_district"] = t["Pincode"].map(dist_map).fillna("").astype(str).to_numpy()
        return pd.concat([num_df.reset_index(drop=True).astype(np.float32), pin_num, ext_part.reset_index(drop=True), cats], axis=1)

    oof, hold = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    for s in range(seeds):
        oof_s, hold_s = np.zeros(len(y_dev)), np.zeros(len(y_hold))
        for f in range(5):
            tr_m, va_m = folds != f, folds == f
            t_tr = feats.clean(df_dev.loc[tr_m])
            bldr = feats.Builder(te=False).fit(t_tr, y_dev[tr_m])
            Xtr = prep_cat(df_dev.loc[tr_m], bldr, ext_dev.loc[tr_m])
            Xva = prep_cat(df_dev.loc[va_m], bldr, ext_dev.loc[va_m])
            Xho = prep_cat(df_hold, bldr, ext_hold)
            m = CatBoostClassifier(
                iterations=1600, learning_rate=0.04, depth=6, l2_leaf_reg=10, rsm=0.4,
                eval_metric="AUC", early_stopping_rounds=100, random_seed=400 + s * 10 + f,
                thread_count=THREADS, verbose=0,
            )
            m.fit(Xtr, y_dev[tr_m], cat_features=cat_cols, eval_set=(Xva, y_dev[va_m]), use_best_model=True)
            oof_s[va_m] = m.predict_proba(Xva)[:, 1]
            hold_s += m.predict_proba(Xho)[:, 1] / 5.0
        oof += oof_s / seeds
        hold += hold_s / seeds
        print(f"  CAT seed {s} done ({time.time()-t0:.0f}s) | seed AUC={roc_auc_score(y_dev, oof_s):.5f}", flush=True)
    report_and_save("v3_cat_5seed", y_dev, oof, y_hold, hold)


def run_lr(df_dev, y_dev, folds, ext_dev, df_hold, y_hold, ext_hold):
    """Spline Logistic GAM on core numerics + top external numerics + one-hot categoricals (incl. pin prefixes & district)."""
    t0 = time.time()
    pcsv = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})[["pincode", "c11_district"]]
    pcsv["pincode"] = pcsv["pincode"].str.zfill(6)
    dist_map = pcsv.set_index("pincode")["c11_district"].fillna("").to_dict()

    def build_raw_parts(raw_df, ext_part):
        t = feats.clean(raw_df)
        cats = t[feats.CAT_COLS].fillna("").astype(str).reset_index(drop=True)
        cats["c11_district"] = t["Pincode"].map(dist_map).fillna("").astype(str).to_numpy()
        # Select clean key numerics + key v3 interactions/externals
        nums = pd.DataFrame({
            "age": t["Age"], "ltv": t["LTV"], "loan": np.log1p(np.clip(t["Loan_Amount"], 0, None)),
            "sal": np.log1p(np.clip(t["Net_salary"], 0, None)),
            "val": np.log1p(np.clip(t["Loan_Amount"] / np.maximum(t["LTV"] / 100.0, 0.01), 0, None)),
            "down": np.log1p(np.clip(t["Loan_Amount"] * (100.0 / np.maximum(t["LTV"], 1.0) - 1.0), 0, None)),
            "lti": t["Loan_Amount"] / np.maximum(t["Net_salary"] * 12.0, 1000.0),
        }).reset_index(drop=True)
        key_ext = [c for c in ["x3_ghsl_smod_smod_urban_share_15km", "x3_worldpop_pop_15km_mean",
                               "x3_nightlights_ntl23_5km", "x3_rbi_dep_raw_dep_per_capita_log",
                               "x3_rbi_cred_raw_cred_per_capita_log", "x3_vahan_state_vahan_tvs_2w_share",
                               "fe3_down_to_tax_ratio", "fe3_emi24_to_sal"] if c in ext_part.columns]
        nums = pd.concat([nums, ext_part[key_ext].reset_index(drop=True)], axis=1)
        return nums, cats

    num_dev, cat_dev = build_raw_parts(df_dev, ext_dev)
    num_hold, cat_hold = build_raw_parts(df_hold, ext_hold)
    oof, hold = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        med = num_dev.loc[tr_m].median()
        Ntr = num_dev.loc[tr_m].fillna(med).to_numpy(float)
        Nva = num_dev.loc[va_m].fillna(med).to_numpy(float)
        Nho = num_hold.fillna(med).to_numpy(float)
        spl = SplineTransformer(n_knots=8, degree=3, knots="quantile", extrapolation="constant").fit(Ntr)
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(cat_dev.loc[tr_m])
        Xtr = sparse.hstack([spl.transform(Ntr), ohe.transform(cat_dev.loc[tr_m])]).tocsr()
        Xva = sparse.hstack([spl.transform(Nva), ohe.transform(cat_dev.loc[va_m])]).tocsr()
        Xho = sparse.hstack([spl.transform(Nho), ohe.transform(cat_hold)]).tocsr()
        m = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, y_dev[tr_m])
        oof[va_m] = m.predict_proba(Xva)[:, 1]
        hold += m.predict_proba(Xho)[:, 1] / 5.0
    print(f"  Spline-LR done ({time.time()-t0:.0f}s)", flush=True)
    report_and_save("v3_spline_lr", y_dev, oof, y_hold, hold)


def main():
    which = sys.argv[1:] or ["lgb", "xgb", "lr"]
    data = load_splits()
    for w in which:
        print(f"\n=== Running {w.upper()} ===", flush=True)
        if w == "lgb":
            run_lgb(*data, seeds=5)
        elif w == "xgb":
            run_xgb(*data, seeds=3)
        elif w == "cat":
            run_cat(*data, seeds=5)
        elif w == "lr":
            run_lr(*data)


if __name__ == "__main__":
    main()
