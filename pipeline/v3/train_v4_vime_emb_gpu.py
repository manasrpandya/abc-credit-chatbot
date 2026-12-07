"""GPU VIME + SupCon + Entity-Embedding Hybrid Autoencoder (5 seeds per fold) on RTX 2050.

Combines:
  - Self-supervised VIME pretraining (SwapNoise mask prediction + SmoothL1 reconstruction)
  - Learned categorical Entity Embeddings (pin2, pin3, Make, Tier, Product, Employment, etc.)
  - Joint BCE + Focal Loss + Supervised Contrastive Loss (SupCon) fine-tuning

Saves lab/v3/preds/v4_vime_emb_ae.npz (oof, hold).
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
import feats  # noqa: E402
import features_v3 as fv3  # noqa: E402
from features_v2 import FeaturesV2  # noqa: E402

AE_DIR = ROOT / "lab/v3/ae_v2"
PREDS_DIR = ROOT / "lab/v3/preds"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CAT_COLS = ["Employment_Type", "Product_Code", "Final_Tier", "Qualifications", "Resident_Type",
            "PAST_LOANS_ACTIVE", "Make_Code", "pin2", "pin3"]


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


def encode_cats(df_tr, df_va, df_ho):
    t_tr, t_va, t_ho = feats.clean(df_tr), feats.clean(df_va), feats.clean(df_ho)
    tr_a, va_a, ho_a, dims = [], [], [], []
    for c in CAT_COLS:
        vc = t_tr[c].fillna("").astype(str).value_counts()
        vocab = {v: i + 1 for i, v in enumerate(vc[vc >= 10].index)}
        tr_a.append(t_tr[c].fillna("").astype(str).map(vocab).fillna(0).astype(np.int64).to_numpy())
        va_a.append(t_va[c].fillna("").astype(str).map(vocab).fillna(0).astype(np.int64).to_numpy())
        ho_a.append(t_ho[c].fillna("").astype(str).map(vocab).fillna(0).astype(np.int64).to_numpy())
        dims.append(len(vocab) + 1)
    return np.column_stack(tr_a), np.column_stack(va_a), np.column_stack(ho_a), dims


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


def main():
    t0 = time.time()
    print(f"Training GPU VIME + SupCon + Entity-Emb Hybrid AE (5 seeds) on {DEVICE}", flush=True)
    df = common.read_raw()
    sp = np.load(ROOT / "lab/split.npz")
    dev, hold = sp["dev"], sp["hold"]
    y_dev, y_hold = sp["y"][dev], sp["y"][hold]
    folds = sp["dev_fold"]
    df_dev = df.iloc[dev].reset_index(drop=True)
    df_hold = df.iloc[hold].reset_index(drop=True)
    ext_dev = fv3.extra_features(df_dev)
    ext_hold = fv3.extra_features(df_hold)

    oof, hold_p = np.zeros(len(y_dev)), np.zeros(len(y_hold))

    for f in range(5):
        tf = time.time()
        tr_m, va_m = folds != f, folds == f
        fv = FeaturesV2(seed=100).fit(df_dev.loc[tr_m], y_dev[tr_m])
        ae = np.load(AE_DIR / f"ae_v2_fold{f}.npz", allow_pickle=True)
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
        Ctr, Cva, Cho, dims = encode_cats(df_dev.loc[tr_m], df_dev.loc[va_m], df_hold)
        ytr, yva = y_dev[tr_m], y_dev[va_m]
        n, d = Ztr.shape

        # Pretrain VIME encoder once per fold
        set_seed(500 + f)
        X_t = torch.tensor(Ztr, device=DEVICE)
        enc = VIMEEncoder(d, d_h1=512, d_h2=256).to(DEVICE)
        opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(n, device=DEVICE)
            for i in range(0, n, 1024):
                xb = X_t[perm[i:i+1024]]
                B = xb.shape[0]
                mask = (torch.rand(B, d, device=DEVICE) < 0.25).float()
                rp = torch.randint(0, B, (B, d), device=DEVICE)
                swapped = xb[rp, torch.arange(d, device=DEVICE).unsqueeze(0)]
                xc = torch.where(mask > 0.5, swapped, xb)
                _, ml, xh = enc(xc)
                loss = F.binary_cross_entropy_with_logits(ml, mask) + 2.0 * F.smooth_l1_loss(xh, xb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

        enc.eval()
        def get_z(Z):
            out = []
            with torch.no_grad():
                for i in range(0, len(Z), 4096):
                    z, _, _ = enc(torch.tensor(Z[i:i+4096], device=DEVICE))
                    out.append(z.cpu().numpy())
            return np.concatenate(out)
        z_tr, z_va, z_ho = get_z(Ztr), get_z(Zva), get_z(Zho)

        # 5-seed hybrid classifier
        p_va_f, p_ho_f = np.zeros(len(yva)), np.zeros(len(y_hold))
        for k in range(5):
            set_seed(1000 + f * 100 + k)
            rng = np.random.default_rng(1000 + f * 100 + k)
            idx = rng.permutation(n)
            cut = int(0.88 * n)
            itr, iva = idx[:cut], idx[cut:]
            cls = HybridClassifier(d, z_tr.shape[1], dims).to(DEVICE)
            opt_c = torch.optim.AdamW(cls.parameters(), lr=1.2e-3, weight_decay=5e-3)
            sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=20)
            X_itr = torch.tensor(Ztr[itr], device=DEVICE)
            Z_itr = torch.tensor(z_tr[itr], device=DEVICE)
            C_itr = torch.tensor(Ctr[itr], device=DEVICE)
            Y_itr = torch.tensor(ytr[itr], dtype=torch.float32, device=DEVICE)
            X_iva = torch.tensor(Ztr[iva], device=DEVICE)
            Z_iva = torch.tensor(z_tr[iva], device=DEVICE)
            C_iva = torch.tensor(Ctr[iva], device=DEVICE)
            best_auc, best_st = -1.0, None
            for _ in range(20):
                cls.train()
                perm = torch.randperm(len(itr), device=DEVICE)
                for i in range(0, len(itr), 512):
                    pi = perm[i:i+512]
                    lg, pr = cls(X_itr[pi], Z_itr[pi], C_itr[pi])
                    loss = 0.7 * F.binary_cross_entropy_with_logits(lg, Y_itr[pi]) + 0.3 * focal_bce(lg, Y_itr[pi]) + 0.05 * supcon_loss(pr, Y_itr[pi])
                    opt_c.zero_grad(); loss.backward(); opt_c.step()
                sched_c.step()
                cls.eval()
                with torch.no_grad():
                    lg_i, _ = cls(X_iva, Z_iva, C_iva)
                    auc_i = roc_auc_score(ytr[iva], torch.sigmoid(lg_i).cpu().numpy())
                if auc_i > best_auc:
                    best_auc = auc_i
                    best_st = {kk: vv.cpu().clone() for kk, vv in cls.state_dict().items()}
            cls.load_state_dict(best_st); cls.eval()
            def pred(X, Z, C):
                out = []
                with torch.no_grad():
                    for i in range(0, len(X), 4096):
                        lg, _ = cls(torch.tensor(X[i:i+4096], device=DEVICE),
                                    torch.tensor(Z[i:i+4096], device=DEVICE),
                                    torch.tensor(C[i:i+4096], device=DEVICE))
                        out.append(torch.sigmoid(lg).cpu().numpy())
                return np.concatenate(out)
            p_va_f += pred(Zva, z_va, Cva) / 5.0
            p_ho_f += pred(Zho, z_ho, Cho) / 5.0

        oof[va_m] = p_va_f; hold_p += p_ho_f / 5.0
        print(f"  Fold {f} ({time.time()-tf:.0f}s) | VIME-Emb-AE={roc_auc_score(yva, p_va_f):.5f}", flush=True)

    np.savez_compressed(PREDS_DIR / "v4_vime_emb_ae.npz", oof=oof, hold=hold_p)
    print(f"[SAVED] v4_vime_emb_ae | DEV AUC={roc_auc_score(y_dev, oof):.5f} AP={average_precision_score(y_dev, oof):.5f} "
          f"App@75={app_rec_at_rej_rec(y_dev, oof):.4f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
