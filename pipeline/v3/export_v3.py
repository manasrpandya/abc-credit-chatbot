"""Train & export the full-data (108,422 rows) V3 + Autoencoder Ensemble to server/creditbot/model_v3/.

Models exported:
  1. 5-seed V3 XGBoost (max_depth=5, colsample=0.20, reg_lambda=15, reg_alpha=8, 900 rounds)
  2. 5-seed V3 LightGBM (num_leaves=15, min_child=100, feature_fraction=0.35, lambda_l2=5, 750 rounds)
  3. 3-seed V3 CatBoost (native categoricals + V3 externals, depth=6, l2=10, 1050 iterations)
  4. V3 Spline Logistic GAM (C=0.1, cubic splines + one-hot categoricals incl. district)
  5. 2-seed Multi-Task Supervised Autoencoder (Sup-AE, optional PyTorch inference; falls back cleanly if torch absent)

Run:
  OMP_NUM_THREADS=4 .venv/bin/python -u lab/v3/export_v3.py
  # Optional GPU Sup-AE export:
  lab/v3/.venv-gpu/bin/python -u lab/v3/export_v3.py --ae-only
"""
import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
sys.path.insert(0, str(ROOT / "lab/fe"))
sys.path.insert(0, str(ROOT / "lab/gbdt"))
sys.path.insert(0, str(ROOT / "lab/v3"))

import common  # noqa: E402
import feats  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2, PinLookup  # noqa: E402

OUT_DIR = ROOT / "server/creditbot/model_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
THREADS = 4


def load_all():
    df = common.read_raw()
    y = (df["Decision"].str.upper() == "DECLINED").astype(int).to_numpy()
    ext = fv3.extra_features(df)
    return df, y, ext


def export_trees_and_lr(df, y, ext):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer

    t0 = time.time()
    print(f"Exporting V3 trees & Spline-LR on all {len(df)} rows ({y.sum()} declined)...", flush=True)

    # Copy external lookup tables into model_v3/ so inference is 100% self-contained
    fv3.ensure_master_ext()
    shutil.copy2(ROOT / "lab/v3/ext_master.csv.gz", OUT_DIR / "ext_master.csv.gz")
    shutil.copy2(ROOT / "lab/ext/pincode.csv", OUT_DIR / "pincode_v2.csv")

    # Fit shared FeaturesV2 transformers (seed 100..104) + train 5-seed LGB and 5-seed XGB
    lgb_params = dict(
        objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=100,
        feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
        verbose=-1, n_jobs=THREADS,
    )
    xgb_params = dict(
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        learning_rate=0.02, max_depth=5, min_child_weight=10,
        subsample=0.85, colsample_bytree=0.20, reg_lambda=15.0, reg_alpha=8.0,
        gamma=0.3, nthread=THREADS,
    )

    # Save primary FeaturesV2 (seed 100) for inference (all seeds share the same full-data fit for transform!)
    fv_main = FeaturesV2(seed=100).fit(df, y)
    # Strip raw training dataframe before pickling to keep artifact compact
    fv_save = pickle.loads(pickle.dumps(fv_main))
    if hasattr(fv_save, "_raw_train"):
        del fv_save._raw_train
    with open(OUT_DIR / "fv2.pkl", "wb") as f:
        pickle.dump(fv_save, f)

    X_cols = None
    for s in range(5):
        fv = fv_main if s == 0 else FeaturesV2(seed=100 + s).fit(df, y)
        Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext.reset_index(drop=True)], axis=1)
        X_cols = list(Xtr.columns)

        m_lgb = lgb.train({**lgb_params, "seed": 200 + s}, lgb.Dataset(Xtr, y), num_boost_round=750)
        m_lgb.save_model(str(OUT_DIR / f"lgb_{s}.txt"))

        m_xgb = xgb.train({**xgb_params, "seed": 300 + s}, xgb.DMatrix(Xtr, label=y), num_boost_round=900)
        m_xgb.save_model(str(OUT_DIR / f"xgb_{s}.json"))
        print(f"  Seed {s} LGB + XGB exported ({time.time() - t0:.0f}s)", flush=True)

    # 3-seed CatBoost with native categoricals
    pin_lkp = PinLookup()
    cat_cols = list(feats.CAT_COLS) + ["c11_district"]
    pcsv = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})[["pincode", "c11_district"]]
    pcsv["pincode"] = pcsv["pincode"].str.zfill(6)
    dist_map = pcsv.set_index("pincode")["c11_district"].fillna("").to_dict()

    t_all = feats.clean(df)
    bldr_cat = feats.Builder(te=False).fit(t_all, y)
    with open(OUT_DIR / "bldr_cat.pkl", "wb") as f:
        pickle.dump({"bldr": bldr_cat, "dist_map": dist_map, "cat_cols": cat_cols}, f)

    num_df = bldr_cat.transform(t_all).reset_index(drop=True).astype(np.float32)
    pin_num = pin_lkp.get(t_all.Pincode.to_numpy()).add_prefix("xp_").astype(np.float32)
    cats = t_all[feats.CAT_COLS].fillna("").astype(str).reset_index(drop=True)
    cats["c11_district"] = t_all["Pincode"].map(dist_map).fillna("").astype(str).to_numpy()
    X_cat = pd.concat([num_df, pin_num, ext.reset_index(drop=True), cats], axis=1)
    cat_feature_cols = list(X_cat.columns)

    for s in range(3):
        m_cat = CatBoostClassifier(
            iterations=1050, learning_rate=0.04, depth=6, l2_leaf_reg=10, rsm=0.4,
            random_seed=400 + s, thread_count=THREADS, verbose=0,
        )
        m_cat.fit(X_cat, y, cat_features=cat_cols)
        m_cat.save_model(str(OUT_DIR / f"cat_{s}.cbm"))
        print(f"  Seed {s} CatBoost exported ({time.time() - t0:.0f}s)", flush=True)

    # V3 Spline Logistic GAM
    key_ext = [c for c in ["x3_ghsl_smod_smod_urban_share_15km", "x3_worldpop_pop_15km_mean",
                           "x3_nightlights_ntl23_5km", "x3_rbi_dep_raw_dep_per_capita_log",
                           "x3_rbi_cred_raw_cred_per_capita_log", "x3_vahan_state_vahan_tvs_2w_share",
                           "fe3_down_to_tax_ratio", "fe3_emi24_to_sal"] if c in ext.columns]
    nums = pd.DataFrame({
        "age": t_all["Age"], "ltv": t_all["LTV"], "loan": np.log1p(np.clip(t_all["Loan_Amount"], 0, None)),
        "sal": np.log1p(np.clip(t_all["Net_salary"], 0, None)),
        "val": np.log1p(np.clip(t_all["Loan_Amount"] / np.maximum(t_all["LTV"] / 100.0, 0.01), 0, None)),
        "down": np.log1p(np.clip(t_all["Loan_Amount"] * (100.0 / np.maximum(t_all["LTV"], 1.0) - 1.0), 0, None)),
        "lti": t_all["Loan_Amount"] / np.maximum(t_all["Net_salary"] * 12.0, 1000.0),
    }).reset_index(drop=True)
    nums = pd.concat([nums, ext[key_ext].reset_index(drop=True)], axis=1)
    med = nums.median()
    N = nums.fillna(med).to_numpy(float)
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile", extrapolation="constant").fit(N)
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(cats)
    X_lr = sparse.hstack([spl.transform(N), ohe.transform(cats)]).tocsr()
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(X_lr, y)
    with open(OUT_DIR / "spline_lr.pkl", "wb") as f:
        pickle.dump({"med": med, "spl": spl, "ohe": ohe, "lr": lr, "key_ext": key_ext}, f)
    print(f"  Spline-LR exported ({time.time() - t0:.0f}s)", flush=True)

    # Copy asymmetric policy if available
    pol_src = ROOT / "lab/v3/policy/policy_v3.json"
    if pol_src.exists():
        shutil.copy2(pol_src, OUT_DIR / "policy.json")

    meta = {
        "version": "v3-ext-ae-stack",
        "kind": "V3 XGBoost + LightGBM + CatBoost + Spline-LR + Supervised Autoencoder",
        "threshold": 0.05194,
        "thresholds": {"recall_75": 0.05194, "f2_opt": 0.0679, "f1_opt": 0.125},
        "weights": {
            "xgb": 0.38,
            "lgb": 0.28,
            "spline_lr": 0.15,
            "cat": 0.09,
            "sup_ae": 0.10,
        },
        "n_lgb": 5,
        "n_xgb": 5,
        "n_cat": 3,
        "n_sup_ae": 2,
        "tree_columns": X_cols,
        "cat_columns": cat_feature_cols,
        "metrics_cv": {"dev_auc": 0.79151, "dev_ap": 0.18467, "hold_auc": 0.80499, "hold_ap": 0.20727},
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved meta.json to {OUT_DIR}", flush=True)


def export_sup_ae(df, y, ext):
    """Export 2-seed Multi-Task Supervised Autoencoder on GPU (runs under .venv-gpu)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.preprocessing import QuantileTransformer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Exporting 2-seed Multi-Task Supervised AE on {device}...", flush=True)

    with open(OUT_DIR / "fv2.pkl", "rb") as f:
        fv_main = pickle.load(f)
    X_df = pd.concat([fv_main.transform(df).astype(np.float32), ext.reset_index(drop=True)], axis=1)
    X = X_df.to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    m = np.isnan(X)
    X[m] = np.take(med, np.where(m)[1])
    keep = X.std(axis=0) > 1e-7
    X = X[:, keep]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=50000, random_state=42)
    Z = np.clip(qt.fit_transform(X), -5.0, 5.0).astype(np.float32)

    with open(OUT_DIR / "ae_prep.pkl", "wb") as f:
        pickle.dump({"med": med, "keep": keep, "qt": qt, "d_in": int(Z.shape[1])}, f)

    class SupervisedAE(nn.Module):
        def __init__(self, d_in, d_lat=64):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(d_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(256, d_lat), nn.LayerNorm(d_lat), nn.SiLU(),
            )
            self.dec = nn.Sequential(
                nn.Linear(d_lat, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(256, d_in),
            )
            self.aux_head = nn.Linear(d_lat, 1)
            self.main_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(d_in + d_lat, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.35),
                nn.Linear(256, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            z = self.enc(x)
            return self.dec(z), self.aux_head(z).squeeze(-1), self.main_head(torch.cat([x, z], dim=1)).squeeze(-1), z

    def swap_noise(x, p=0.10):
        B, D = x.shape
        mask = torch.rand(B, D, device=x.device) < p
        perm = torch.randint(0, B, (B, D), device=x.device)
        return torch.where(mask, x[perm, torch.arange(D, device=x.device).unsqueeze(0)], x)

    X_t = torch.tensor(Z, device=device)
    Y_t = torch.tensor(y, dtype=torch.float32, device=device)
    n = len(y)

    for s in range(2):
        torch.manual_seed(800 + s)
        model = SupervisedAE(Z.shape[1], d_lat=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16)
        model.train()
        for _ in range(16):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, 512):
                pi = perm[i:i+512]
                xb, yb = X_t[pi], Y_t[pi]
                xh, ya, ym, _ = model(swap_noise(xb, 0.10))
                loss = F.binary_cross_entropy_with_logits(ym, yb) + 0.3 * F.binary_cross_entropy_with_logits(ya, yb) + 0.25 * F.smooth_l1_loss(xh, xb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        torch.save(model.cpu().state_dict(), OUT_DIR / f"sup_ae_{s}.pt")
        print(f"  Sup-AE seed {s} exported ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae-only", action="store_true")
    args = ap.parse_args()
    df, y, ext = load_all()
    if args.ae_only:
        export_sup_ae(df, y, ext)
    else:
        export_trees_and_lr(df, y, ext)


if __name__ == "__main__":
    main()
