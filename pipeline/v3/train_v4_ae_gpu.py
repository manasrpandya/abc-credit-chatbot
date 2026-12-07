"""GPU V4 Autoencoder Suite:
  1. VIME-Style Masked Tabular Autoencoder (joint mask prediction + feature reconstruction) -> Focal/BCE Classifier
  2. Supervised Contrastive Autoencoder (SupCon-AE: Reconstruction + Supervised Contrastive Loss in latent space + Focal Head)

Runs on RTX 2050 GPU (~10-12 min total for 5 folds + holdout).
Saves:
  - lab/v3/preds/v4_vime_ae.npz      (oof, hold)
  - lab/v3/preds/v4_supcon_ae.npz    (oof, hold)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
sys.path.insert(0, str(ROOT / "lab/fe"))
sys.path.insert(0, str(ROOT / "lab/gbdt"))
sys.path.insert(0, str(ROOT / "lab/v3"))

import common  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2  # noqa: E402

AE_DIR = ROOT / "lab/v3/ae_v2"
PREDS_DIR = ROOT / "lab/v3/preds"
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
    return float(((pred == 0) & (ys == 0)).sum() / (ys == 0).sum())


def rankgauss(Xtr, Xva, Xho, seed=42):
    for A in (Xtr, Xva, Xho):
        A[~np.isfinite(A)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for A in (Xtr, Xva, Xho):
        m = np.isnan(A)
        A[m] = np.take(med, np.where(m)[1])
    keep = Xtr.std(axis=0) > 1e-7
    Xtr, Xva, Xho = Xtr[:, keep], Xva[:, keep], Xho[:, keep]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=50000, random_state=seed)
    return (np.clip(qt.fit_transform(Xtr), -5, 5).astype(np.float32),
            np.clip(qt.transform(Xva), -5, 5).astype(np.float32),
            np.clip(qt.transform(Xho), -5, 5).astype(np.float32))


def focal_bce_with_logits(logits, targets, gamma=1.5, alpha=0.65):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = torch.where(targets > 0.5, alpha, 1.0 - alpha)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


# ------------------------------------------------------------------ 1. VIME Masked Autoencoder

class VIMEEncoder(nn.Module):
    def __init__(self, d_in, d_h1=384, d_h2=192):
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


class VIMEClassifier(nn.Module):
    def __init__(self, d_in, d_lat):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_in + d_lat, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.35),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x, z):
        return self.head(torch.cat([x, z], dim=1)).squeeze(-1)


def fit_vime(Ztr, ytr, Zva, Zho, seed=42):
    set_seed(seed)
    X_t = torch.tensor(Ztr, device=DEVICE)
    n, d = X_t.shape
    enc = VIMEEncoder(d, d_h1=384, d_h2=192).to(DEVICE)
    opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)

    # Self-supervised pretraining: predict corruption mask + reconstruct original values
    enc.train()
    for _ in range(22):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 1024):
            xb = X_t[perm[i:i+1024]]
            B = xb.shape[0]
            mask = (torch.rand(B, d, device=DEVICE) < 0.25).float()
            rp = torch.randint(0, B, (B, d), device=DEVICE)
            swapped = xb[rp, torch.arange(d, device=DEVICE).unsqueeze(0)]
            xc = torch.where(mask > 0.5, swapped, xb)
            _, m_log, x_hat = enc(xc)
            loss = F.binary_cross_entropy_with_logits(m_log, mask) + 2.0 * F.smooth_l1_loss(x_hat, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    # Extract frozen VIME representations + train 3-seed classifier with BCE + Focal hybrid
    enc.eval()
    def get_z(Z):
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 4096):
                z, _, _ = enc(torch.tensor(Z[i:i+4096], device=DEVICE))
                out.append(z.cpu().numpy())
        return np.concatenate(out)

    z_tr, z_va, z_ho = get_z(Ztr), get_z(Zva), get_z(Zho)
    p_va_list, p_ho_list = [], []
    for k in range(3):
        set_seed(seed + 100 + k)
        rng = np.random.default_rng(seed + 100 + k)
        idx = rng.permutation(n)
        cut = int(0.88 * n)
        itr, iva = idx[:cut], idx[cut:]
        cls = VIMEClassifier(d, z_tr.shape[1]).to(DEVICE)
        opt_c = torch.optim.AdamW(cls.parameters(), lr=1.2e-3, weight_decay=4e-3)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=20)
        X_itr, Z_itr = torch.tensor(Ztr[itr], device=DEVICE), torch.tensor(z_tr[itr], device=DEVICE)
        Y_itr = torch.tensor(ytr[itr], dtype=torch.float32, device=DEVICE)
        X_iva, Z_iva = torch.tensor(Ztr[iva], device=DEVICE), torch.tensor(z_tr[iva], device=DEVICE)
        best_auc, best_st = -1.0, None
        for _ in range(20):
            cls.train()
            perm = torch.randperm(len(itr), device=DEVICE)
            for i in range(0, len(itr), 512):
                pi = perm[i:i+512]
                logits = cls(X_itr[pi], Z_itr[pi])
                loss = 0.7 * F.binary_cross_entropy_with_logits(logits, Y_itr[pi]) + 0.3 * focal_bce_with_logits(logits, Y_itr[pi], gamma=1.5, alpha=0.65)
                opt_c.zero_grad(); loss.backward(); opt_c.step()
            sched_c.step()
            cls.eval()
            with torch.no_grad():
                auc_i = roc_auc_score(ytr[iva], torch.sigmoid(cls(X_iva, Z_iva)).cpu().numpy())
            if auc_i > best_auc:
                best_auc = auc_i
                best_st = {kk: vv.cpu().clone() for kk, vv in cls.state_dict().items()}
        cls.load_state_dict(best_st); cls.eval()
        def pred(X, Z):
            out = []
            with torch.no_grad():
                for i in range(0, len(X), 4096):
                    out.append(torch.sigmoid(cls(torch.tensor(X[i:i+4096], device=DEVICE),
                                                 torch.tensor(Z[i:i+4096], device=DEVICE))).cpu().numpy())
            return np.concatenate(out)
        p_va_list.append(pred(Zva, z_va))
        p_ho_list.append(pred(Zho, z_ho))
    return np.mean(p_va_list, axis=0), np.mean(p_ho_list, axis=0)


# ------------------------------------------------------------------ 2. Supervised Contrastive AE (SupCon-AE)

class SupConAE(nn.Module):
    def __init__(self, d_in, d_lat=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(d_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(256, d_lat), nn.LayerNorm(d_lat),
        )
        self.proj = nn.Sequential(nn.Linear(d_lat, d_lat), nn.SiLU(), nn.Linear(d_lat, 32))
        self.dec = nn.Sequential(
            nn.Linear(d_lat, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, d_in),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(d_in + d_lat, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.35),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        z = self.enc(x)
        p = F.normalize(self.proj(z), dim=1)
        x_hat = self.dec(z)
        logits = self.head(torch.cat([x, z], dim=1)).squeeze(-1)
        return x_hat, p, logits


def supcon_loss(proj, labels, temp=0.15):
    """Lightweight Supervised Contrastive Loss focused on minority-class (y=1) separation."""
    pos_idx = torch.where(labels > 0.5)[0]
    if len(pos_idx) < 2:
        return torch.tensor(0.0, device=proj.device)
    # Cosine similarity of all positive anchors against full batch
    sim = torch.matmul(proj[pos_idx], proj.T) / temp  # [P, B]
    # Mask self-similarity
    B = proj.shape[0]
    self_mask = torch.zeros((len(pos_idx), B), dtype=torch.bool, device=proj.device)
    self_mask[torch.arange(len(pos_idx), device=proj.device), pos_idx] = True
    sim = sim.masked_fill(self_mask, -1e4)
    # Positives are other y=1 rows in the batch
    pos_mask = (labels.unsqueeze(0) > 0.5) & (~self_mask)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp(min=1.0)
    return -mean_log_pos.mean()


def fit_supcon_ae(Ztr, ytr, Zva, Zho, seed=42):
    n, d = Ztr.shape
    p_va_list, p_ho_list = [], []
    for k in range(3):
        set_seed(seed + 300 + k)
        rng = np.random.default_rng(seed + 300 + k)
        idx = rng.permutation(n)
        cut = int(0.88 * n)
        itr, iva = idx[:cut], idx[cut:]
        m = SupConAE(d, d_lat=64).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
        X_itr = torch.tensor(Ztr[itr], device=DEVICE)
        Y_itr = torch.tensor(ytr[itr], dtype=torch.float32, device=DEVICE)
        X_iva = torch.tensor(Ztr[iva], device=DEVICE)
        best_auc, best_st = -1.0, None
        for _ in range(22):
            m.train()
            perm = torch.randperm(len(itr), device=DEVICE)
            for i in range(0, len(itr), 512):
                pi = perm[i:i+512]
                xb, yb = X_itr[pi], Y_itr[pi]
                xc = xb + 0.05 * torch.randn_like(xb)
                xh, pr, logits = m(xc)
                l_cls = 0.7 * F.binary_cross_entropy_with_logits(logits, yb) + 0.3 * focal_bce_with_logits(logits, yb, gamma=1.5, alpha=0.65)
                l_rec = F.smooth_l1_loss(xh, xb)
                l_sc = supcon_loss(pr, yb, temp=0.15)
                loss = l_cls + 0.25 * l_rec + 0.08 * l_sc
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                _, _, logits_i = m(X_iva)
                auc_i = roc_auc_score(ytr[iva], torch.sigmoid(logits_i).cpu().numpy())
            if auc_i > best_auc:
                best_auc = auc_i
                best_st = {kk: vv.cpu().clone() for kk, vv in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()
        def pred(Z):
            out = []
            with torch.no_grad():
                for i in range(0, len(Z), 4096):
                    _, _, lg = m(torch.tensor(Z[i:i+4096], device=DEVICE))
                    out.append(torch.sigmoid(lg).cpu().numpy())
            return np.concatenate(out)
        p_va_list.append(pred(Zva))
        p_ho_list.append(pred(Zho))
    return np.mean(p_va_list, axis=0), np.mean(p_ho_list, axis=0)


def main():
    t0 = time.time()
    print(f"Running GPU V4 VIME + SupCon Autoencoder Suite on {DEVICE}", flush=True)
    df = common.read_raw()
    sp = np.load(ROOT / "lab/split.npz")
    dev, hold = sp["dev"], sp["hold"]
    y_dev, y_hold = sp["y"][dev], sp["y"][hold]
    folds = sp["dev_fold"]
    df_dev = df.iloc[dev].reset_index(drop=True)
    df_hold = df.iloc[hold].reset_index(drop=True)
    ext_dev = fv3.extra_features(df_dev)
    ext_hold = fv3.extra_features(df_hold)

    oof_vime, hold_vime = np.zeros(len(y_dev)), np.zeros(len(y_hold))
    oof_supcon, hold_supcon = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for f in range(5):
        tf = time.time()
        tr_m, va_m = folds != f, folds == f
        fv = FeaturesV2(seed=100).fit(df_dev.loc[tr_m], y_dev[tr_m])
        ae = np.load(AE_DIR / f"ae_v2_fold{f}.npz", allow_pickle=True)
        # Include top-12 orthogonal nested Dual-AE features alongside FeaturesV3
        cols = [str(c) for c in ae["cols"]]
        top_ae = [c for c in ["gdae_pc6", "gdae_pc9", "ddae_mae_lrat", "ddae_core_lrat",
                              "ae16_mae_lrat", "ae16_mahal_lrat", "dvae_elbo_lrat",
                              "dvae_kl_lrat", "gdae_mse", "ddae_ext_lrat", "ae16_core_lrat", "ddae_mae_diff"]
                  if c in cols]
        ae_idx = [cols.index(c) for c in top_ae]

        Xtr = np.hstack([fv.train_matrix().to_numpy(np.float32), ext_dev.loc[tr_m].to_numpy(np.float32), ae["tr"][:, ae_idx]])
        Xva = np.hstack([fv.transform(df_dev.loc[va_m]).to_numpy(np.float32), ext_dev.loc[va_m].to_numpy(np.float32), ae["va"][:, ae_idx]])
        Xho = np.hstack([fv.transform(df_hold).to_numpy(np.float32), ext_hold.to_numpy(np.float32), ae["ho"][:, ae_idx]])

        Ztr, Zva, Zho = rankgauss(Xtr, Xva, Xho, seed=42 + f)
        ytr, yva = y_dev[tr_m], y_dev[va_m]

        pv_va, pv_ho = fit_vime(Ztr, ytr, Zva, Zho, seed=100 + f * 50)
        oof_vime[va_m] = pv_va; hold_vime += pv_ho / 5.0

        ps_va, ps_ho = fit_supcon_ae(Ztr, ytr, Zva, Zho, seed=200 + f * 50)
        oof_supcon[va_m] = ps_va; hold_supcon += ps_ho / 5.0

        print(f"  Fold {f} ({time.time()-tf:.0f}s) | VIME-AE={roc_auc_score(yva, pv_va):.5f} | SupCon-AE={roc_auc_score(yva, ps_va):.5f}", flush=True)

    np.savez_compressed(PREDS_DIR / "v4_vime_ae.npz", oof=oof_vime, hold=hold_vime)
    np.savez_compressed(PREDS_DIR / "v4_supcon_ae.npz", oof=oof_supcon, hold=hold_supcon)
    print(f"[SAVED] v4_vime_ae   | DEV AUC={roc_auc_score(y_dev, oof_vime):.5f} AP={average_precision_score(y_dev, oof_vime):.5f} App@75={app_rec_at_rej_rec(y_dev, oof_vime):.4f}", flush=True)
    print(f"[SAVED] v4_supcon_ae | DEV AUC={roc_auc_score(y_dev, oof_supcon):.5f} AP={average_precision_score(y_dev, oof_supcon):.5f} App@75={app_rec_at_rej_rec(y_dev, oof_supcon):.4f}", flush=True)
    print(f"Total GPU V4 AE time: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
