"""Export the two new V4.1 winning components into server/creditbot/model_v3/:
  1. 5-seed Custom Focal-Loss LightGBM (flgb_0..4.txt) -> runs on CPU (~2.5 min)
  2. 3-seed GPU VIME + SupCon + Entity-Embedding Autoencoder (vime_enc.pt, vime_cls_0..2.pt, vime_prep.pkl) -> runs on RTX 2050 (~90s)
  3. Updates server/creditbot/model_v3/meta.json with v4.1 weights & metrics.

Usage:
  OMP_NUM_THREADS=4 .venv/bin/python -u pipeline/v3/export_v41_addons.py --focal
  lab/v3/.venv-gpu/bin/python -u pipeline/v3/export_v41_addons.py --vime
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "server/creditbot/v3_deps", ROOT / "lab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402
import feats  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2  # noqa: E402

OUT_DIR = ROOT / "server/creditbot/model_v3"
CAT_COLS = ["Employment_Type", "Product_Code", "Final_Tier", "Qualifications", "Resident_Type",
            "PAST_LOANS_ACTIVE", "Make_Code", "pin2", "pin3"]


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def focal_grad_hess(y, z, gamma=2.0, alpha=0.65):
    p = sig(z)
    pt = np.clip(np.where(y > 0.5, p, 1.0 - p), 1e-6, 1.0 - 1e-6)
    at = np.where(y > 0.5, alpha, 1.0 - alpha)
    one_m_pt = 1.0 - pt
    log_pt = np.log(pt)
    sign_pt = np.where(y > 0.5, 1.0, -1.0)
    grad = -sign_pt * at * (one_m_pt ** gamma) * (one_m_pt - gamma * pt * log_pt)
    hess = np.clip(at * (one_m_pt ** gamma) * pt * one_m_pt * (1.0 + gamma * (1.0 - log_pt)), 1e-5, None)
    return grad.astype(np.float64), hess.astype(np.float64)


def lgb_focal_obj(preds, train_data):
    return focal_grad_hess(train_data.get_label(), preds, gamma=2.0, alpha=0.65)


def export_focal_lgb():
    import lightgbm as lgb
    t0 = time.time()
    df = common.read_raw()
    y = (df["Decision"].str.upper() == "DECLINED").astype(int).to_numpy()
    ext = fv3.extra_features(df)
    meta = json.loads((OUT_DIR / "meta.json").read_text())
    cols = meta["tree_columns"]

    params = dict(
        objective=lgb_focal_obj, learning_rate=0.02, num_leaves=15, min_child_samples=100,
        feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=6.0,
        verbose=-1, n_jobs=4,
    )
    print(f"Exporting 5-seed Custom Focal-Loss LightGBM on all {len(df)} rows...", flush=True)
    for s in range(5):
        fv = FeaturesV2(seed=100 + s).fit(df, y)
        Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext.reset_index(drop=True)], axis=1)[cols]
        m = lgb.train({**params, "seed": 600 + s}, lgb.Dataset(Xtr, y), num_boost_round=750)
        m.save_model(str(OUT_DIR / f"flgb_{s}.txt"))
        print(f"  Focal-LGB seed {s} exported ({time.time() - t0:.0f}s)", flush=True)


def export_vime_emb():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.preprocessing import QuantileTransformer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = common.read_raw()
    y = (df["Decision"].str.upper() == "DECLINED").astype(int).to_numpy()
    ext = fv3.extra_features(df)
    meta = json.loads((OUT_DIR / "meta.json").read_text())
    cols = meta["tree_columns"]

    with open(OUT_DIR / "fv2.pkl", "rb") as f:
        fv_main = pickle.load(f)
    X_df = pd.concat([fv_main.transform(df).astype(np.float32), ext.reset_index(drop=True)], axis=1)[cols]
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

    t_all = feats.clean(df)
    vocabs, c_arr, dims = {}, [], []
    for c in CAT_COLS:
        vc = t_all[c].fillna("").astype(str).value_counts()
        vb = {v: i + 1 for i, v in enumerate(vc[vc >= 10].index)}
        vocabs[c] = vb
        c_arr.append(t_all[c].fillna("").astype(str).map(vb).fillna(0).astype(np.int64).to_numpy())
        dims.append(len(vb) + 1)
    C = np.column_stack(c_arr)

    with open(OUT_DIR / "vime_prep.pkl", "wb") as f:
        pickle.dump({"med": med, "keep": keep, "qt": qt, "d_in": int(Z.shape[1]),
                     "cat_cols": CAT_COLS, "vocabs": vocabs, "dims": dims}, f)

    class VIMEEncoder(nn.Module):
        def __init__(self, d_in, d_h1=512, d_h2=256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, d_h1), nn.LayerNorm(d_h1), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(d_h1, d_h2), nn.LayerNorm(d_h2), nn.SiLU(),
            )
            self.mask_head = nn.Linear(d_h2, d_in)
            self.recon_head = nn.Linear(d_h2, d_in)

        def forward(self, x):
            z = self.net(x)
            return z, self.mask_head(z), self.recon_head(z)

    class HybridClassifier(nn.Module):
        def __init__(self, d_in, d_lat, cat_dims):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(n_c, min(12, max(4, (n_c + 1) // 3))) for n_c in cat_dims])
            d_cat = sum(e.embedding_dim for e in self.embs)
            d_tot = d_in + d_lat + d_cat
            self.stem = nn.Sequential(nn.Dropout(0.25), nn.Linear(d_tot, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.35))
            self.res = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.30), nn.Linear(256, 256))
            self.proj = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 32))
            self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

        def forward(self, x, z, c):
            ce = [emb(c[:, i]) for i, emb in enumerate(self.embs)]
            h = self.stem(torch.cat([x, z] + ce, dim=1))
            h = h + 0.5 * self.res(h)
            return self.head(h).squeeze(-1), F.normalize(self.proj(h), dim=1)

    def focal_bce(logits, targets, gamma=1.5, alpha=0.65):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        w = torch.where(targets > 0.5, alpha, 1.0 - alpha)
        return (w * ((1.0 - pt) ** gamma) * bce).mean()

    def supcon_loss(proj, labels, temp=0.15):
        pos_idx = torch.where(labels > 0.5)[0]
        if len(pos_idx) < 2:
            return torch.tensor(0.0, device=proj.device)
        sim = torch.matmul(proj[pos_idx], proj.T) / temp
        B = proj.shape[0]
        self_mask = torch.zeros((len(pos_idx), B), dtype=torch.bool, device=proj.device)
        self_mask[torch.arange(len(pos_idx), device=proj.device), pos_idx] = True
        sim = sim.masked_fill(self_mask, -1e4)
        pos_mask = (labels.unsqueeze(0) > 0.5) & (~self_mask)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        return -((log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp(min=1.0)).mean()

    print(f"Exporting VIME + SupCon + Entity-Emb Hybrid AE (3 seeds) on {device}...", flush=True)
    n, d = Z.shape
    torch.manual_seed(500)
    X_t = torch.tensor(Z, device=device)
    enc = VIMEEncoder(d, d_h1=512, d_h2=256).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    enc.train()
    for _ in range(25):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 1024):
            xb = X_t[perm[i:i+1024]]
            B = xb.shape[0]
            mask = (torch.rand(B, d, device=device) < 0.25).float()
            rp = torch.randint(0, B, (B, d), device=device)
            swapped = xb[rp, torch.arange(d, device=device).unsqueeze(0)]
            xc = torch.where(mask > 0.5, swapped, xb)
            _, ml, xh = enc(xc)
            loss = F.binary_cross_entropy_with_logits(ml, mask) + 2.0 * F.smooth_l1_loss(xh, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    enc.eval()
    torch.save(enc.cpu().state_dict(), OUT_DIR / "vime_enc.pt")
    enc.to(device)
    zs = []
    with torch.no_grad():
        for i in range(0, n, 4096):
            z_b, _, _ = enc(X_t[i:i+4096])
            zs.append(z_b)
    Z_lat = torch.cat(zs, dim=0)
    C_t = torch.tensor(C, device=device)
    Y_t = torch.tensor(y, dtype=torch.float32, device=device)

    for s in range(3):
        torch.manual_seed(1500 + s)
        cls = HybridClassifier(d, 256, dims).to(device)
        opt_c = torch.optim.AdamW(cls.parameters(), lr=1.2e-3, weight_decay=5e-3)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=16)
        cls.train()
        for _ in range(16):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, 512):
                pi = perm[i:i+512]
                lg, pr = cls(X_t[pi], Z_lat[pi], C_t[pi])
                loss = 0.7 * F.binary_cross_entropy_with_logits(lg, Y_t[pi]) + 0.3 * focal_bce(lg, Y_t[pi]) + 0.05 * supcon_loss(pr, Y_t[pi])
                opt_c.zero_grad(); loss.backward(); opt_c.step()
            sched_c.step()
        torch.save(cls.cpu().state_dict(), OUT_DIR / f"vime_cls_{s}.pt")
        print(f"  VIME-Emb-AE seed {s} exported ({time.time() - t0:.0f}s)", flush=True)

    # Update meta.json to v4.1
    meta["version"] = "v4.1-focal-vime-ae-stack"
    meta["kind"] = "V4.1 XGBoost + Focal-LightGBM + LightGBM + CatBoost + Spline-LR + VIME-SupCon Autoencoder"
    meta["threshold"] = 0.0519
    meta["n_flgb"] = 5
    meta["n_vime"] = 3
    meta["weights"] = {
        "xgb": 0.29,
        "flgb": 0.19,
        "vime_ae": 0.15,
        "lgb": 0.14,
        "cat": 0.12,
        "spline_lr": 0.11,
    }
    meta["metrics_cv"] = {
        "dev_auc": 0.79186, "dev_ap": 0.18525, "dev_ll": 0.17637,
        "hold_auc": 0.80491, "hold_ap": 0.20736, "hold_ll": 0.17330,
        "hold_app_at_75_rec": 0.7168,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Updated server/creditbot/model_v3/meta.json to v4.1!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--focal", action="store_true")
    ap.add_argument("--vime", action="store_true")
    args = ap.parse_args()
    if args.focal:
        export_focal_lgb()
    if args.vime:
        export_vime_emb()
