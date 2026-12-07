"""Recommended feature set v2 for the loan-decline classifier.

    fv = FeaturesV2().fit(train_df, y)     # raw CSV-layout frame (strings ok), y = 1 for DECLINED
    Xtr = fv.train_matrix()                # features for the training rows (label encodings nested out-of-fold)
    X = fv.transform(df)                   # features for any rows: blanks, junk, unseen categories,
                                           # missing columns and single rows are all fine

v2 = v1 (lab/gbdt/feats.Builder: numerics, implied economics, peer-relative LTV/loan, frequencies,
     hierarchical nested target encodings)
   + pincode covariates joined from lab/ext/pincode.csv (Census 2011 district, NFHS-5 district, India Post,
     bank branches, distances to towns/cities, lat/lon; public sources, no labels; see lab/ext/SOURCES.txt)
   + Final_Tier vs external urbanisation consistency
   + nested empirical-Bayes decline rate over unsupervised geo clusters (KMeans 30 > 100 > 300 cells > pincode)
Selection evidence: lab/fe/FINDINGS.txt and lab/fe/results.txt. ID and Gender are never used.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))
import feats  # noqa: E402

_bundled_pin = _here.parent / "model_v3" / "pincode_v2.csv"
PIN_CSV = _bundled_pin if _bundled_pin.exists() else (_here.parents[2] / "lab" / "ext" / "pincode.csv")
PIN_DROP = ["in_training", "dir_src", "coord_src", "nf5_src", "c11_code", "po_circle", "po_region", "po_division",
            "c11_district", "imputed_prefix_len"]


# ------------------------------------------------------------------ pincode lookup (label-free)

class PinLookup:
    """Numeric pincode covariates. Pincodes missing from the table fall back to the median of the table's
    pincodes sharing the first 5, 4 or 3 digits; blank/invalid pincodes give NaN."""

    def __init__(self, path=PIN_CSV, cols=None):
        p = pd.read_csv(path, dtype={"pincode": str})
        p["pincode"] = p.pincode.str.zfill(6)
        p = p.drop(columns=[c for c in PIN_DROP if c in p]).set_index("pincode")
        num = p.select_dtypes("number")
        if cols is not None:
            num = num[[c for c in cols if c in num]]
        self.cols = list(num.columns)
        self.tab = num.astype(np.float32)
        self.prefix = {k: self.tab.groupby(self.tab.index.str[:k]).median() for k in (5, 4, 3)}

    def get(self, pins):
        pins = pd.Series(pins, dtype=str).fillna("").to_numpy()
        out = self.tab.reindex(pins)
        miss = out.isna().all(axis=1).to_numpy() & (pd.Series(pins).str.len() == 6).to_numpy()
        for k in (5, 4, 3):
            if not miss.any():
                break
            fill = self.prefix[k].reindex([s[:k] for s in pins[miss]])
            out.iloc[np.where(miss)[0]] = fill.to_numpy()
            miss = out.isna().all(axis=1).to_numpy() & miss
        out.index = range(len(pins))
        return out


# ------------------------------------------------------------------ hierarchical empirical-Bayes TE

def _eb_strength(n, s):
    ok = n >= 5
    if ok.sum() < 5:
        return 20.0
    p = s[ok] / n[ok]
    mu = s.sum() / n.sum()
    var = np.average((p - mu) ** 2, weights=n[ok]) - mu * (1 - mu) * np.mean(1 / n[ok])
    return float(np.clip(mu * (1 - mu) / max(var, 1e-7) - 1, 1, 5000))


class EBTE:
    """Each level shrinks to its parent's posterior mean with a beta prior whose strength is fitted by method of
    moments on the training rows. Unseen / blank keys inherit the parent's value."""

    def __init__(self, levels):
        self.levels = levels

    def fit(self, K, y):
        y = np.asarray(y, float)
        self.base = float(y.mean())
        prior = np.full(len(y), self.base)
        self.tabs = []
        for lv in self.levels:
            d = pd.DataFrame({"k": K[lv].to_numpy(), "y": y, "p": prior})
            d = d[d.k != ""]
            g = d.groupby("k").agg(n=("y", "size"), s=("y", "sum"), p=("p", "mean"))
            m = _eb_strength(g.n.to_numpy(float), g.s.to_numpy(float))
            r = ((g.s + m * g.p) / (g.n + m)).to_dict()
            self.tabs.append((lv, r))
            prior = self._ap(K[lv], r, prior)
        return self

    @staticmethod
    def _ap(k, r, cur):
        v = k.map(r).to_numpy(float)
        return np.where(np.isnan(v), cur, v)

    def transform(self, K):
        cur = np.full(len(K), self.base)
        for lv, r in self.tabs:
            cur = self._ap(K[lv], r, cur)
        return cur


# ------------------------------------------------------------------ the transformer

class FeaturesV2:
    def __init__(self, seed=0, inner_folds=5, pin_cols=None, geo_te=True, tier_consist=True, pin_cov=True):
        self.seed, self.inner_folds = seed, inner_folds
        self.pin_cols, self.geo_te, self.tier_consist, self.pin_cov = pin_cols, geo_te, tier_consist, pin_cov

    # raw -> clean frame
    @staticmethod
    def _clean(df):
        if isinstance(df, dict):
            df = pd.DataFrame([df])
        df = pd.DataFrame(df).copy()
        for c in df.columns:
            df[c] = df[c].astype(str).where(df[c].notna(), "").str.strip()
        return feats.clean(df)

    def _geo_keys(self, t):
        J = self.pins.get(t.Pincode.to_numpy())
        K = pd.DataFrame(index=range(len(t)))
        for c in ("geo_cluster_30", "geo_cluster_100", "geo_cluster_300"):
            v = J[c] if c in J else pd.Series(np.nan, index=J.index)
            K[c] = v.round().astype("Int64").astype(str).replace("<NA>", "").fillna("").to_numpy()
        K["Pincode"] = t.Pincode.to_numpy()
        return K, J

    LEVELS = {"gt_gc": ["geo_cluster_30", "geo_cluster_100", "geo_cluster_300"],
              "gt_gc_pin": ["geo_cluster_30", "geo_cluster_100", "geo_cluster_300", "Pincode"]}

    def fit(self, train_df, y=None):
        if y is None:
            y = (pd.Series(train_df["Decision"]).astype(str).str.upper() == "DECLINED").astype(int).to_numpy()
        y = np.asarray(y, int)
        t = self._clean(train_df)
        self.pins = PinLookup(cols=None)
        self.bld = feats.Builder(seed=self.seed).fit(t, y)
        Xb = self.bld.train_matrix().reset_index(drop=True)
        K, J = self._geo_keys(t)
        extra = self._label_free(t, J)
        parts = [Xb, extra]
        if self.geo_te:
            oof = np.zeros((len(t), len(self.LEVELS)))
            kf = KFold(self.inner_folds, shuffle=True, random_state=1000 + self.seed)
            for a, b in kf.split(t):
                for j, lv in enumerate(self.LEVELS.values()):
                    oof[b, j] = EBTE(lv).fit(K.iloc[a], y[a]).transform(K.iloc[b])
            self.te = {n: EBTE(lv).fit(K, y) for n, lv in self.LEVELS.items()}
            parts.append(pd.DataFrame(oof, columns=list(self.LEVELS)))
        self.Xtr = pd.concat(parts, axis=1).astype(np.float32)
        self.columns = list(self.Xtr.columns)
        return self

    def _label_free(self, t, J):
        F = pd.DataFrame(index=range(len(t)))
        if self.pin_cov:
            cols = self.pin_cols or self.pins.cols
            F = pd.concat([F, J[cols].add_prefix("xp_").reset_index(drop=True)], axis=1)
        if self.tier_consist:
            rank = t.tier_rank.to_numpy(float)
            F["xc_tier_x_urban"] = rank * J["c11_urban_share"].to_numpy(float)
            F["xc_tier_x_bo"] = rank - 7 * J["po_bo_share"].to_numpy(float)
        return F

    def train_matrix(self):
        return self.Xtr

    def transform(self, df):
        t = self._clean(df)
        Xb = self.bld.transform(t).reset_index(drop=True)
        K, J = self._geo_keys(t)
        parts = [Xb, self._label_free(t, J)]
        if self.geo_te:
            parts.append(pd.DataFrame({n: e.transform(K) for n, e in self.te.items()}))
        X = pd.concat(parts, axis=1)
        return X.reindex(columns=self.columns).astype(np.float32)
