"""V3 + Autoencoder Ensemble Scorer (plugs directly into creditbot.scorer.Scorer).

Combines:
  - 5-seed V3 XGBoost
  - 5-seed V3 LightGBM
  - 3-seed V3 CatBoost (native categoricals)
  - V3 Spline Logistic GAM
  - 2-seed Multi-Task Supervised Autoencoder (if PyTorch is installed; gracefully re-normalized otherwise)
on un-residualized Census 2011 + NFHS-5 + 11 external public datasets + macro/tax interactions.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
default_folder = here / "model_v3"
_root = here.parents[1]

# Ensure self-contained v3_deps (and lab fallback) are importable when loading pickled feature builders
for p in (here / "v3_deps", _root / "lab/fe", _root / "lab/gbdt", _root / "lab/v3"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


class V3Model:
    kind = "V4.1 XGBoost + Focal-LightGBM + LightGBM + CatBoost + Spline-LR + VIME-SupCon Autoencoder"

    def __init__(self, folder=default_folder):
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier
        import features_v3 as fv3

        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        self.threshold = float(self.meta["threshold"])
        self.version = self.meta["version"]
        self.kind = self.meta.get("kind", self.kind)
        self.weights = self.meta["weights"]
        self.fv3 = fv3

        with open(self.folder / "fv2.pkl", "rb") as f:
            self.fv2 = pickle.load(f)
        with open(self.folder / "bldr_cat.pkl", "rb") as f:
            cinfo = pickle.load(f)
            self.bldr_cat = cinfo["bldr"]
            self.dist_map = cinfo["dist_map"]
            self.cat_cols = cinfo["cat_cols"]
        with open(self.folder / "spline_lr.pkl", "rb") as f:
            self.lr_bundle = pickle.load(f)

        self.lgbs = [lgb.Booster(model_file=str(self.folder / f"lgb_{s}.txt")) for s in range(self.meta["n_lgb"])]
        self.flgbs = [lgb.Booster(model_file=str(self.folder / f"flgb_{s}.txt"))
                      for s in range(self.meta.get("n_flgb", 0)) if (self.folder / f"flgb_{s}.txt").exists()]
        self.xgbs = []
        for s in range(self.meta["n_xgb"]):
            b = xgb.Booster()
            b.load_model(str(self.folder / f"xgb_{s}.json"))
            self.xgbs.append(b)
        self.cats = []
        for s in range(self.meta["n_cat"]):
            m = CatBoostClassifier()
            m.load_model(str(self.folder / f"cat_{s}.cbm"))
            self.cats.append(m)

        # Optional PyTorch VIME + SupCon + Entity-Emb Hybrid Autoencoder (v4.1)
        self.vime_enc = None
        self.vime_cls = []
        self.vime_prep = None
        if (self.folder / "vime_prep.pkl").exists() and (self.folder / "vime_enc.pt").exists():
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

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

                with open(self.folder / "vime_prep.pkl", "rb") as f:
                    self.vime_prep = pickle.load(f)
                enc = VIMEEncoder(self.vime_prep["d_in"], d_h1=512, d_h2=256)
                enc.load_state_dict(torch.load(self.folder / "vime_enc.pt", map_location="cpu", weights_only=True))
                enc.eval()
                self.vime_enc = enc
                for s in range(self.meta.get("n_vime", 3)):
                    pt = self.folder / f"vime_cls_{s}.pt"
                    if pt.exists():
                        cm = HybridClassifier(self.vime_prep["d_in"], 256, self.vime_prep["dims"])
                        cm.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
                        cm.eval()
                        self.vime_cls.append(cm)
            except Exception:
                self.vime_enc = None
                self.vime_cls = []

        # Fallback PyTorch Supervised Autoencoder (v4.0)
        self.sup_aes = []
        self.ae_prep = None
        if not self.vime_cls and (self.folder / "ae_prep.pkl").exists() and (self.folder / "sup_ae_0.pt").exists():
            try:
                import torch
                import torch.nn as nn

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

                with open(self.folder / "ae_prep.pkl", "rb") as f:
                    self.ae_prep = pickle.load(f)
                for s in range(self.meta.get("n_sup_ae", 2)):
                    pt = self.folder / f"sup_ae_{s}.pt"
                    if pt.exists():
                        m = SupervisedAE(self.ae_prep["d_in"], d_lat=64)
                        m.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
                        m.eval()
                        self.sup_aes.append(m)
            except Exception:
                self.sup_aes = []

    @staticmethod
    def frame(rows):
        from . import final_features as ff
        n = len(next(iter(rows.values()))) if rows else 1
        return pd.DataFrame({f: list(rows[f]) if f in rows else [""] * n for f in ff.input_fields})

    def parts(self, rows):
        import xgboost as xgb
        from scipy import sparse
        import feats
        from features_v2 import PinLookup

        raw_df = self.frame(rows)
        ext = self.fv3.extra_features(raw_df)
        X_tree = pd.concat([self.fv2.transform(raw_df).astype(np.float32), ext.reset_index(drop=True)], axis=1)
        X_tree = X_tree[self.meta["tree_columns"]]

        p_lgb = np.mean([m.predict(X_tree) for m in self.lgbs], axis=0)
        p_flgb = np.mean([sigmoid(m.predict(X_tree)) for m in self.flgbs], axis=0) if self.flgbs else None
        dmat = xgb.DMatrix(X_tree)
        p_xgb = np.mean([m.predict(dmat) for m in self.xgbs], axis=0)

        t = feats.clean(raw_df)
        pin_lkp = PinLookup()
        num_df = self.bldr_cat.transform(t).reset_index(drop=True).astype(np.float32)
        pin_num = pin_lkp.get(t.Pincode.to_numpy()).add_prefix("xp_").astype(np.float32)
        cats = t[feats.CAT_COLS].fillna("").astype(str).reset_index(drop=True)
        cats["c11_district"] = t["Pincode"].map(self.dist_map).fillna("").astype(str).to_numpy()
        X_cat = pd.concat([num_df, pin_num, ext.reset_index(drop=True), cats], axis=1)[self.meta["cat_columns"]]
        p_cat = np.mean([m.predict_proba(X_cat)[:, 1] for m in self.cats], axis=0)

        lb = self.lr_bundle
        nums = pd.DataFrame({
            "age": t["Age"], "ltv": t["LTV"], "loan": np.log1p(np.clip(t["Loan_Amount"], 0, None)),
            "sal": np.log1p(np.clip(t["Net_salary"], 0, None)),
            "val": np.log1p(np.clip(t["Loan_Amount"] / np.maximum(t["LTV"] / 100.0, 0.01), 0, None)),
            "down": np.log1p(np.clip(t["Loan_Amount"] * (100.0 / np.maximum(t["LTV"], 1.0) - 1.0), 0, None)),
            "lti": t["Loan_Amount"] / np.maximum(t["Net_salary"] * 12.0, 1000.0),
        }).reset_index(drop=True)
        nums = pd.concat([nums, ext[lb["key_ext"]].reset_index(drop=True)], axis=1)
        N = nums.fillna(lb["med"]).to_numpy(float)
        X_lr = sparse.hstack([lb["spl"].transform(N), lb["ohe"].transform(cats)]).tocsr()
        p_lr = lb["lr"].predict_proba(X_lr)[:, 1]

        w = dict(self.weights)
        p_ae = None
        p_vime = None
        if self.vime_enc is not None and self.vime_cls and self.vime_prep is not None:
            import torch
            vp = self.vime_prep
            X = X_tree.to_numpy(dtype=np.float32, copy=True)
            X[~np.isfinite(X)] = np.nan
            m = np.isnan(X)
            X[m] = np.take(vp["med"], np.where(m)[1])
            Z = np.clip(vp["qt"].transform(X[:, vp["keep"]]), -5.0, 5.0).astype(np.float32)
            c_arr = [t[c].fillna("").astype(str).map(vp["vocabs"][c]).fillna(0).astype(np.int64).to_numpy()
                     for c in vp["cat_cols"]]
            C = np.column_stack(c_arr)
            with torch.no_grad():
                xt = torch.tensor(Z)
                ct = torch.tensor(C)
                zt, _, _ = self.vime_enc(xt)
                preds = [torch.sigmoid(cm(xt, zt, ct)[0]).numpy() for cm in self.vime_cls]
                p_vime = np.mean(preds, axis=0)
        elif self.sup_aes and self.ae_prep is not None:
            import torch
            X = X_tree.to_numpy(dtype=np.float32, copy=True)
            X[~np.isfinite(X)] = np.nan
            m = np.isnan(X)
            X[m] = np.take(self.ae_prep["med"], np.where(m)[1])
            Z = np.clip(self.ae_prep["qt"].transform(X[:, self.ae_prep["keep"]]), -5.0, 5.0).astype(np.float32)
            with torch.no_grad():
                preds = []
                for ae in self.sup_aes:
                    _, _, ym, _ = ae(torch.tensor(Z))
                    preds.append(torch.sigmoid(ym).numpy())
                p_ae = np.mean(preds, axis=0)

        parts_map = {
            "xgb": p_xgb, "lgb": p_lgb, "flgb": p_flgb, "cat": p_cat,
            "spline_lr": p_lr, "vime_ae": p_vime, "sup_ae": p_ae,
        }
        w_used = {k: v for k, v in w.items() if parts_map.get(k) is not None and v > 0}
        w_sum = sum(w_used.values())
        z = sum(v * logit(parts_map[k]) for k, v in w_used.items()) / w_sum
        return {**parts_map, "p": sigmoid(z)}

    def batch_probability(self, rows):
        return self.parts(rows)["p"]


_loaded = {}


def available(folder=default_folder):
    folder = Path(folder)
    return (folder / "meta.json").exists() and (folder / "fv2.pkl").exists() and (folder / "xgb_0.json").exists()


def load(folder=default_folder):
    key = str(folder)
    if key not in _loaded:
        _loaded[key] = V3Model(folder)
    return _loaded[key]
