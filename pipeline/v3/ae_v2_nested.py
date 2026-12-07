"""Round-2 Strictly-Nested Multi-Scale Dual Autoencoder Suite on GPU (FeaturesV3).

Fixes the train/val distribution shift from Round 1 by computing ALL class-conditional AE features
(Approved-AE/VAE/DAE and Declined-AE/VAE/DAE) via strictly nested inner-5-fold OOF on Ztr,
and full-Ztr models for Zva and Zho (holdout).

Saves:
  - lab/v3/ae_v2/ae_v2_fold{f}.npz  (tr, va, ho, cols)  -> ready for LGB / XGB / CatBoost
  - lab/v3/preds/v3_dae_mlp.npz     (oof, hold)
  - lab/v3/preds/v3_sup_ae.npz      (oof, hold)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
sys.path.insert(0, str(ROOT / "lab/fe"))
sys.path.insert(0, str(ROOT / "lab/gbdt"))
sys.path.insert(0, str(ROOT / "lab/v3"))

import common  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2  # noqa: E402

CACHE_DIR = ROOT / "lab/v3/cache"
OUT_DIR = ROOT / "lab/v3/ae_v2"
PREDS_DIR = ROOT / "lab/v3/preds"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s=42):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def app_rec_at_rej_rec(y, p, target=0.75):
    order = np.argsort(-p)
    ys = y[order]
    rec = np.cumsum(ys) / ys.sum()
    idx = min(int(np.searchsorted(rec, target)), len(ys) - 1)
    pred = np.zeros(len(ys), dtype=int)
    pred[: idx + 1] = 1
    tn = ((pred == 0) & (ys == 0)).sum()
    return float(tn / (ys == 0).sum())


def preprocess_fold(Xtr_df, Xva_df, Xho_df, seed=42):
    """Fold-safe RankGauss fit ONLY on Xtr, applied to Xtr, Xva, Xho. Also returns block index masks."""
    cols = list(Xtr_df.columns)
    Xtr = Xtr_df.to_numpy(dtype=np.float32, copy=True)
    Xva = Xva_df.to_numpy(dtype=np.float32, copy=True)
    Xho = Xho_df.to_numpy(dtype=np.float32, copy=True)
    for A in (Xtr, Xva, Xho):
        A[~np.isfinite(A)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for A in (Xtr, Xva, Xho):
        m = np.isnan(A)
        A[m] = np.take(med, np.where(m)[1])

    keep = Xtr.std(axis=0) > 1e-7
    kept_cols = [c for c, k in zip(cols, keep) if k]
    Xtr, Xva, Xho = Xtr[:, keep], Xva[:, keep], Xho[:, keep]

    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=50000, random_state=seed)
    Ztr = np.clip(qt.fit_transform(Xtr), -5.0, 5.0).astype(np.float32)
    Zva = np.clip(qt.transform(Xva), -5.0, 5.0).astype(np.float32)
    Zho = np.clip(qt.transform(Xho), -5.0, 5.0).astype(np.float32)

    # Feature-group masks for per-block reconstruction error
    idx_te = np.array([i for i, c in enumerate(kept_cols) if c.startswith("te_") or c.startswith("gt_")], dtype=int)
    idx_ext = np.array([i for i, c in enumerate(kept_cols) if c.startswith("xp_") or c.startswith("x3_")], dtype=int)
    idx_core = np.array([i for i, c in enumerate(kept_cols)
                         if not (c.startswith("te_") or c.startswith("gt_") or c.startswith("xp_") or c.startswith("x3_"))], dtype=int)
    blocks = {"core": idx_core, "ext": idx_ext, "te": idx_te}
    return Ztr, Zva, Zho, blocks


def swap_noise(x, p=0.15):
    if p <= 0:
        return x
    B, D = x.shape
    mask = torch.rand(B, D, device=x.device) < p
    perm = torch.randint(0, B, (B, D), device=x.device)
    swapped = x[perm, torch.arange(D, device=x.device).unsqueeze(0)]
    return torch.where(mask, swapped, x)


class FastAE(nn.Module):
    def __init__(self, d_in, d_hid=128, d_lat=24, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_hid, d_lat), nn.LayerNorm(d_lat),
        )
        self.dec = nn.Sequential(
            nn.Linear(d_lat, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_hid, d_in),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class FastVAE(nn.Module):
    def __init__(self, d_in, d_hid=128, d_lat=20):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(d_hid, d_hid // 2), nn.LayerNorm(d_hid // 2), nn.SiLU(),
        )
        self.fc_mu = nn.Linear(d_hid // 2, d_lat)
        self.fc_lv = nn.Linear(d_hid // 2, d_lat)
        self.dec = nn.Sequential(
            nn.Linear(d_lat, d_hid // 2), nn.LayerNorm(d_hid // 2), nn.SiLU(),
            nn.Linear(d_hid // 2, d_hid), nn.LayerNorm(d_hid), nn.SiLU(),
            nn.Linear(d_hid, d_in),
        )

    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.fc_mu(h), self.fc_lv(h).clamp(-6.0, 4.0)
        std = torch.exp(0.5 * lv)
        z = mu + torch.randn_like(std) * std if self.training else mu
        return self.dec(z), mu, lv


class SwapDAE(nn.Module):
    def __init__(self, d_in, h1=512, h2=256):
        super().__init__()
        self.l1 = nn.Sequential(nn.Linear(d_in, h1), nn.LayerNorm(h1), nn.SiLU())
        self.l2 = nn.Sequential(nn.Linear(h1, h2), nn.LayerNorm(h2), nn.SiLU())
        self.l3 = nn.Sequential(nn.Linear(h2, h1), nn.LayerNorm(h1), nn.SiLU())
        self.out = nn.Linear(h1, d_in)

    def forward(self, x):
        a1 = self.l1(x)
        a2 = self.l2(a1)
        return self.out(self.l3(a2)), a1, a2


class DAEClassifier(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.35),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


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


def _fit_and_score_ae(X_fit, X_list, blocks, d_hid=128, d_lat=24, p_swap=0.0, epochs=18, bs=1024, wd=5e-4, seed=42):
    """Train AE on X_fit, return per-sample [mse, mae, core_mse, ext_mse, te_mse, mahal] for each array in X_list."""
    set_seed(seed)
    X_t = torch.tensor(X_fit, dtype=torch.float32, device=DEVICE)
    n = len(X_t)
    m = FastAE(X_fit.shape[1], d_hid=d_hid, d_lat=d_lat, drop=0.15 if n < 10000 else 0.1).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            xb = X_t[perm[i:i+bs]]
            xc = swap_noise(xb, p_swap) if p_swap > 0 else xb
            xh, _ = m(xc)
            loss = F.mse_loss(xh, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    m.eval()
    # Fit Mahalanobis on X_fit latents
    with torch.no_grad():
        lats = []
        for i in range(0, n, 4096):
            _, z = m(X_t[i:i+4096])
            lats.append(z.cpu().numpy())
        L_fit = np.concatenate(lats)
    mu = L_fit.mean(axis=0)
    cov = np.cov(L_fit, rowvar=False) + np.eye(L_fit.shape[1]) * 1e-2
    inv_cov = np.linalg.inv(cov)

    idx_c, idx_e, idx_t = blocks["core"], blocks["ext"], blocks["te"]
    results = []
    with torch.no_grad():
        for X_ev in X_list:
            mses, maes, cs, es, ts, mhs = [], [], [], [], [], []
            for i in range(0, len(X_ev), 4096):
                xb = torch.tensor(X_ev[i:i+4096], dtype=torch.float32, device=DEVICE)
                xh, z = m(xb)
                err = (xh - xb)
                sq = (err ** 2).cpu().numpy()
                ab = err.abs().cpu().numpy()
                mses.append(sq.mean(axis=1))
                maes.append(ab.mean(axis=1))
                cs.append(sq[:, idx_c].mean(axis=1))
                es.append(sq[:, idx_e].mean(axis=1))
                ts.append(sq[:, idx_t].mean(axis=1))
                d = z.cpu().numpy() - mu
                mhs.append(np.sqrt(np.clip(np.einsum("ij,jk,ik->i", d, inv_cov, d), 0, None)))
            results.append(np.column_stack([
                np.concatenate(mses), np.concatenate(maes), np.concatenate(cs),
                np.concatenate(es), np.concatenate(ts), np.concatenate(mhs),
            ]).astype(np.float32))
    return results


def _fit_and_score_vae(X_fit, X_list, d_hid=128, d_lat=20, beta=0.5, epochs=18, bs=1024, wd=5e-4, seed=42):
    set_seed(seed)
    X_t = torch.tensor(X_fit, dtype=torch.float32, device=DEVICE)
    n = len(X_t)
    m = FastVAE(X_fit.shape[1], d_hid=d_hid, d_lat=d_lat).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    m.train()
    for ep in range(epochs):
        b = beta * min(1.0, (ep + 1) / 6.0)
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            xb = X_t[perm[i:i+bs]]
            xh, mu, lv = m(xb)
            recon = ((xh - xb) ** 2).mean(dim=1).mean()
            kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).mean(dim=1).mean()
            loss = recon + b * kl
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    m.eval()
    results = []
    with torch.no_grad():
        for X_ev in X_list:
            rs, ks, es = [], [], []
            for i in range(0, len(X_ev), 4096):
                xb = torch.tensor(X_ev[i:i+4096], dtype=torch.float32, device=DEVICE)
                xh, mu, lv = m(xb)
                r = ((xh - xb) ** 2).mean(dim=1)
                k = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).mean(dim=1)
                rs.append(r.cpu().numpy()); ks.append(k.cpu().numpy()); es.append((r + beta * k).cpu().numpy())
            results.append(np.column_stack([np.concatenate(rs), np.concatenate(ks), np.concatenate(es)]).astype(np.float32))
    return results


def _combine_dual(app, dec, prefix, names):
    """Build [app, dec, diff, logratio] features for each metric."""
    eps = 1e-4
    feats, cols = [], []
    for j, nm in enumerate(names):
        a, d = app[:, j], dec[:, j]
        feats.extend([a, d, a - d, np.log((np.clip(a, 0, None) + eps) / (np.clip(d, 0, None) + eps))])
        cols.extend([f"{prefix}_{nm}_app", f"{prefix}_{nm}_dec", f"{prefix}_{nm}_diff", f"{prefix}_{nm}_lrat"])
    return np.column_stack(feats).astype(np.float32), cols


def fit_nested_dual_suite(Ztr, ytr, Zva, Zho, blocks, seed=42):
    """Strictly nested inner-5-fold OOF for Ztr, full-Ztr fit for Zva & Zho across 3 dual architectures:
       1) Tight Dual AE (d_lat=16)
       2) SwapNoise Dual DAE (d_lat=32, p_swap=0.15)
       3) Dual Beta-VAE (d_lat=20, beta=0.5)
    """
    ae_names = ["mse", "mae", "core", "ext", "te", "mahal"]
    vae_names = ["recon", "kl", "elbo"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_ae16_a = np.zeros((len(ytr), 6), np.float32); tr_ae16_d = np.zeros((len(ytr), 6), np.float32)
    tr_dae_a = np.zeros((len(ytr), 6), np.float32); tr_dae_d = np.zeros((len(ytr), 6), np.float32)
    tr_vae_a = np.zeros((len(ytr), 3), np.float32); tr_vae_d = np.zeros((len(ytr), 3), np.float32)

    for k, (itr, iva) in enumerate(skf.split(Ztr, ytr)):
        Z_a = Ztr[itr][ytr[itr] == 0]
        Z_d = Ztr[itr][ytr[itr] == 1]
        Z_ev = [Ztr[iva]]
        tr_ae16_a[iva] = _fit_and_score_ae(Z_a, Z_ev, blocks, d_hid=128, d_lat=16, p_swap=0.0, epochs=18, bs=1024, wd=5e-4, seed=seed+k)[0]
        tr_ae16_d[iva] = _fit_and_score_ae(Z_d, Z_ev, blocks, d_hid=96,  d_lat=16, p_swap=0.0, epochs=22, bs=256,  wd=2e-3, seed=seed+10+k)[0]
        tr_dae_a[iva]  = _fit_and_score_ae(Z_a, Z_ev, blocks, d_hid=160, d_lat=32, p_swap=0.15, epochs=18, bs=1024, wd=5e-4, seed=seed+20+k)[0]
        tr_dae_d[iva]  = _fit_and_score_ae(Z_d, Z_ev, blocks, d_hid=128, d_lat=24, p_swap=0.15, epochs=22, bs=256,  wd=2e-3, seed=seed+30+k)[0]
        tr_vae_a[iva]  = _fit_and_score_vae(Z_a, Z_ev, d_hid=128, d_lat=20, beta=0.5, epochs=18, bs=1024, wd=5e-4, seed=seed+40+k)[0]
        tr_vae_d[iva]  = _fit_and_score_vae(Z_d, Z_ev, d_hid=96,  d_lat=16, beta=0.5, epochs=22, bs=256,  wd=2e-3, seed=seed+50+k)[0]

    # Full Ztr fit -> score Zva and Zho
    Z_a_all = Ztr[ytr == 0]
    Z_d_all = Ztr[ytr == 1]
    ev_both = [Zva, Zho]
    va_ae16_a, ho_ae16_a = _fit_and_score_ae(Z_a_all, ev_both, blocks, d_hid=128, d_lat=16, p_swap=0.0, epochs=18, bs=1024, wd=5e-4, seed=seed+100)
    va_ae16_d, ho_ae16_d = _fit_and_score_ae(Z_d_all, ev_both, blocks, d_hid=96,  d_lat=16, p_swap=0.0, epochs=22, bs=256,  wd=2e-3, seed=seed+110)
    va_dae_a,  ho_dae_a  = _fit_and_score_ae(Z_a_all, ev_both, blocks, d_hid=160, d_lat=32, p_swap=0.15, epochs=18, bs=1024, wd=5e-4, seed=seed+120)
    va_dae_d,  ho_dae_d  = _fit_and_score_ae(Z_d_all, ev_both, blocks, d_hid=128, d_lat=24, p_swap=0.15, epochs=22, bs=256,  wd=2e-3, seed=seed+130)
    va_vae_a,  ho_vae_a  = _fit_and_score_vae(Z_a_all, ev_both, d_hid=128, d_lat=20, beta=0.5, epochs=18, bs=1024, wd=5e-4, seed=seed+140)
    va_vae_d,  ho_vae_d  = _fit_and_score_vae(Z_d_all, ev_both, d_hid=96,  d_lat=16, beta=0.5, epochs=22, bs=256,  wd=2e-3, seed=seed+150)

    tr_1, c1 = _combine_dual(tr_ae16_a, tr_ae16_d, "ae16", ae_names)
    va_1, _  = _combine_dual(va_ae16_a, va_ae16_d, "ae16", ae_names)
    ho_1, _  = _combine_dual(ho_ae16_a, ho_ae16_d, "ae16", ae_names)

    tr_2, c2 = _combine_dual(tr_dae_a, tr_dae_d, "ddae", ae_names)
    va_2, _  = _combine_dual(va_dae_a, va_dae_d, "ddae", ae_names)
    ho_2, _  = _combine_dual(ho_dae_a, ho_dae_d, "ddae", ae_names)

    tr_3, c3 = _combine_dual(tr_vae_a, tr_vae_d, "dvae", vae_names)
    va_3, _  = _combine_dual(va_vae_a, va_vae_d, "dvae", vae_names)
    ho_3, _  = _combine_dual(ho_vae_a, ho_vae_d, "dvae", vae_names)

    return (np.hstack([tr_1, tr_2, tr_3]),
            np.hstack([va_1, va_2, va_3]),
            np.hstack([ho_1, ho_2, ho_3]),
            c1 + c2 + c3)


def fit_global_swap_dae_and_mlp(Ztr, ytr, Zva, Zho, seed=42):
    set_seed(seed)
    X_t = torch.tensor(Ztr, dtype=torch.float32, device=DEVICE)
    n = len(X_t)
    dae = SwapDAE(Ztr.shape[1], h1=512, h2=256).to(DEVICE)
    opt = torch.optim.AdamW(dae.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    dae.train()
    for _ in range(25):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 1024):
            xb = X_t[perm[i:i+1024]]
            xh, _, _ = dae(swap_noise(xb, 0.15))
            loss = F.smooth_l1_loss(xh, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    dae.eval()
    def extract(Z):
        mses, reps, lats = [], [], []
        with torch.no_grad():
            for i in range(0, len(Z), 4096):
                xb = torch.tensor(Z[i:i+4096], dtype=torch.float32, device=DEVICE)
                xh, a1, a2 = dae(xb)
                mses.append(((xh - xb) ** 2).mean(dim=1).cpu().numpy())
                reps.append(torch.cat([a1, a2], dim=1).cpu().numpy())
                lats.append(a2.cpu().numpy())
        return np.concatenate(mses), np.concatenate(reps), np.concatenate(lats)

    tr_mse, tr_rep, tr_lat = extract(Ztr)
    va_mse, va_rep, va_lat = extract(Zva)
    ho_mse, ho_rep, ho_lat = extract(Zho)

    pca = PCA(n_components=12, random_state=seed)
    tr_f = np.column_stack([tr_mse, pca.fit_transform(tr_lat)]).astype(np.float32)
    va_f = np.column_stack([va_mse, pca.transform(va_lat)]).astype(np.float32)
    ho_f = np.column_stack([ho_mse, pca.transform(ho_lat)]).astype(np.float32)
    cols = ["gdae_mse"] + [f"gdae_pc{i}" for i in range(12)]

    # 2-seed DAE-MLP classifier on [a1, a2]
    p_va_list, p_ho_list = [], []
    for k in range(2):
        set_seed(seed + 500 + k)
        rng = np.random.default_rng(seed + 500 + k)
        idx = rng.permutation(len(ytr))
        cut = int(0.88 * len(ytr))
        itr, iva = idx[:cut], idx[cut:]
        cls = DAEClassifier(tr_rep.shape[1]).to(DEVICE)
        opt_c = torch.optim.AdamW(cls.parameters(), lr=1.5e-3, weight_decay=3e-3)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=20)
        X_itr = torch.tensor(tr_rep[itr], dtype=torch.float32, device=DEVICE)
        Y_itr = torch.tensor(ytr[itr], dtype=torch.float32, device=DEVICE)
        X_iva = torch.tensor(tr_rep[iva], dtype=torch.float32, device=DEVICE)
        best_auc, best_st = -1.0, None
        for _ in range(20):
            cls.train()
            perm = torch.randperm(len(itr), device=DEVICE)
            for i in range(0, len(itr), 512):
                p_i = perm[i:i+512]
                loss = F.binary_cross_entropy_with_logits(cls(X_itr[p_i]), Y_itr[p_i])
                opt_c.zero_grad(); loss.backward(); opt_c.step()
            sched_c.step()
            cls.eval()
            with torch.no_grad():
                auc_i = roc_auc_score(ytr[iva], torch.sigmoid(cls(X_iva)).cpu().numpy())
            if auc_i > best_auc:
                best_auc = auc_i
                best_st = {kk: vv.cpu().clone() for kk, vv in cls.state_dict().items()}
        cls.load_state_dict(best_st); cls.eval()
        def pred(R):
            out = []
            with torch.no_grad():
                for i in range(0, len(R), 4096):
                    out.append(torch.sigmoid(cls(torch.tensor(R[i:i+4096], dtype=torch.float32, device=DEVICE))).cpu().numpy())
            return np.concatenate(out)
        p_va_list.append(pred(va_rep))
        p_ho_list.append(pred(ho_rep))
    return tr_f, va_f, ho_f, cols, np.mean(p_va_list, axis=0), np.mean(p_ho_list, axis=0)


def fit_sup_ae_2seed(Ztr, ytr, Zva, Zho, seed=42):
    p_va_list, p_ho_list = [], []
    for k in range(2):
        set_seed(seed + 700 + k)
        rng = np.random.default_rng(seed + 700 + k)
        idx = rng.permutation(len(ytr))
        cut = int(0.88 * len(ytr))
        itr, iva = idx[:cut], idx[cut:]
        m = SupervisedAE(Ztr.shape[1], d_lat=64).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
        X_itr = torch.tensor(Ztr[itr], dtype=torch.float32, device=DEVICE)
        Y_itr = torch.tensor(ytr[itr], dtype=torch.float32, device=DEVICE)
        X_iva = torch.tensor(Ztr[iva], dtype=torch.float32, device=DEVICE)
        best_auc, best_st = -1.0, None
        for _ in range(22):
            m.train()
            perm = torch.randperm(len(itr), device=DEVICE)
            for i in range(0, len(itr), 512):
                p_i = perm[i:i+512]
                xb, yb = X_itr[p_i], Y_itr[p_i]
                xh, ya, ym, _ = m(swap_noise(xb, 0.10))
                loss = F.binary_cross_entropy_with_logits(ym, yb) + 0.3 * F.binary_cross_entropy_with_logits(ya, yb) + 0.25 * F.smooth_l1_loss(xh, xb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                _, _, ym, _ = m(X_iva)
                auc_i = roc_auc_score(ytr[iva], torch.sigmoid(ym).cpu().numpy())
            if auc_i > best_auc:
                best_auc = auc_i
                best_st = {kk: vv.cpu().clone() for kk, vv in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()
        def pred(Z):
            out = []
            with torch.no_grad():
                for i in range(0, len(Z), 4096):
                    _, _, ym, _ = m(torch.tensor(Z[i:i+4096], dtype=torch.float32, device=DEVICE))
                    out.append(torch.sigmoid(ym).cpu().numpy())
            return np.concatenate(out)
        p_va_list.append(pred(Zva))
        p_ho_list.append(pred(Zho))
    return np.mean(p_va_list, axis=0), np.mean(p_ho_list, axis=0)


def main():
    print(f"Running Round-2 Strictly-Nested Multi-Scale Dual AE Suite on {DEVICE}", flush=True)
    df = common.read_raw()
    sp = np.load(ROOT / "lab/split.npz")
    dev, hold = sp["dev"], sp["hold"]
    y_dev, y_hold = sp["y"][dev], sp["y"][hold]
    folds = sp["dev_fold"]
    df_dev = df.iloc[dev].reset_index(drop=True)
    df_hold = df.iloc[hold].reset_index(drop=True)
    ext_dev = fv3.extra_features(df_dev)
    ext_hold = fv3.extra_features(df_hold)

    oof_dae_mlp, hold_dae_mlp = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_sup_ae, hold_sup_ae = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for f in range(5):
        t0 = time.time()
        tr_m, va_m = folds != f, folds == f
        fv = FeaturesV2(seed=100).fit(df_dev.loc[tr_m], y_dev[tr_m])
        Xtr = pd.concat([fv.train_matrix().astype(np.float32), ext_dev.loc[tr_m].reset_index(drop=True)], axis=1)
        Xva = pd.concat([fv.transform(df_dev.loc[va_m]).astype(np.float32), ext_dev.loc[va_m].reset_index(drop=True)], axis=1)
        Xho = pd.concat([fv.transform(df_hold).astype(np.float32), ext_hold.reset_index(drop=True)], axis=1)

        Ztr, Zva, Zho, blocks = preprocess_fold(Xtr, Xva, Xho, seed=42 + f)
        ytr, yva = y_dev[tr_m], y_dev[va_m]

        # 1) Strictly-nested Multi-Scale Dual AE + Dual DAE + Dual VAE
        tr_d, va_d, ho_d, c_d = fit_nested_dual_suite(Ztr, ytr, Zva, Zho, blocks, seed=100 + f * 100)
        # 2) Global SwapNoise DAE + DAE-MLP
        tr_g, va_g, ho_g, c_g, p_dm_va, p_dm_ho = fit_global_swap_dae_and_mlp(Ztr, ytr, Zva, Zho, seed=200 + f * 100)
        oof_dae_mlp[va_m] = p_dm_va
        hold_dae_mlp += p_dm_ho / 5.0
        # 3) Multi-Task Supervised AE
        p_sa_va, p_sa_ho = fit_sup_ae_2seed(Ztr, ytr, Zva, Zho, seed=300 + f * 100)
        oof_sup_ae[va_m] = p_sa_va
        hold_sup_ae += p_sa_ho / 5.0

        tr_all = np.hstack([tr_d, tr_g]).astype(np.float32)
        va_all = np.hstack([va_d, va_g]).astype(np.float32)
        ho_all = np.hstack([ho_d, ho_g]).astype(np.float32)
        cols = c_d + c_g
        np.savez_compressed(OUT_DIR / f"ae_v2_fold{f}.npz", tr=tr_all, va=va_all, ho=ho_all, cols=np.array(cols))

        if f == 0:
            # Show top 10 univariate AUCs on Fold 0
            u_list = [(cn, roc_auc_score(yva, va_all[:, j])) for j, cn in enumerate(cols)]
            u_list.sort(key=lambda kv: -abs(kv[1] - 0.5))
            print("  Fold 0 top-10 nested AE feature univariate AUCs:", flush=True)
            for cn, u in u_list[:10]:
                print(f"    {cn:22s}: AUC={u:.4f}", flush=True)

        print(f"Fold {f} ({time.time()-t0:.1f}s) | AE cols={len(cols)} "
              f"| DAE-MLP={roc_auc_score(yva, p_dm_va):.5f} | Sup-AE={roc_auc_score(yva, p_sa_va):.5f}", flush=True)

    np.savez_compressed(PREDS_DIR / "v3_dae_mlp.npz", oof=oof_dae_mlp, hold=hold_dae_mlp)
    np.savez_compressed(PREDS_DIR / "v3_sup_ae.npz", oof=oof_sup_ae, hold=hold_sup_ae)
    print(f"\n[SAVED] v3_dae_mlp | DEV AUC={roc_auc_score(y_dev, oof_dae_mlp):.5f} AP={average_precision_score(y_dev, oof_dae_mlp):.5f} App@75={app_rec_at_rej_rec(y_dev, oof_dae_mlp):.4f}", flush=True)
    print(f"[SAVED] v3_sup_ae  | DEV AUC={roc_auc_score(y_dev, oof_sup_ae):.5f} AP={average_precision_score(y_dev, oof_sup_ae):.5f} App@75={app_rec_at_rej_rec(y_dev, oof_sup_ae):.4f}", flush=True)


if __name__ == "__main__":
    main()
