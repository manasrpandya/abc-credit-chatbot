"""FeaturesV3: Un-residualized FeaturesV2 + 11 winning external public datasets + macro/tax/affordability interactions.

Zero leakage, single-row & batch identical, handles blanks/unseen pincodes/unseen models cleanly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))
from features_v2 import FeaturesV2, PinLookup  # noqa: E402

_bundled_master = _here.parent / "model_v3" / "ext_master.csv.gz"
ROOT = _here.parents[2]
EXT_DIR = ROOT / "lab/v3/ext"
MASTER_PATH = _bundled_master if _bundled_master.exists() else (ROOT / "lab/v3/ext_master.csv.gz")

POS_11 = [
    "rbi_dep_raw", "secc_raw", "vahan_state", "state",
    "nightlights", "worldpop", "ghsl_smod", "elevation",
    "rbi_cred_raw", "dealers", "dbt_raw",
]


def ensure_master_ext():
    if MASTER_PATH.exists():
        return MASTER_PATH
    base = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})[["pincode"]]
    base["pincode"] = base["pincode"].str.zfill(6)
    parts = [base]
    for nm in POS_11:
        df = pd.read_csv(EXT_DIR / f"{nm}.csv", dtype={"pincode": str})
        df["pincode"] = df["pincode"].str.zfill(6)
        cols = [c for c in df.columns if c != "pincode"]
        df = df.set_index("pincode")[cols].reindex(base["pincode"]).reset_index(drop=True)
        df = df.add_prefix(f"x3_{nm}_").astype(np.float32)
        parts.append(df)
    master = pd.concat(parts, axis=1)
    master.to_csv(MASTER_PATH, index=False, compression="gzip", float_format="%.6g")
    print(f"Built {MASTER_PATH}: {master.shape}", flush=True)
    return MASTER_PATH


_MASTER_LOOKUP = None


def get_master_lookup():
    global _MASTER_LOOKUP
    if _MASTER_LOOKUP is None:
        ensure_master_ext()
        _MASTER_LOOKUP = PinLookup(path=MASTER_PATH)
    return _MASTER_LOOKUP


def _clean_pins(df):
    if "Pincode" not in df.columns:
        return pd.Series([""] * len(df))
    s = df["Pincode"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return s.where(s.str.fullmatch(r"\d{1,6}"), "").str.zfill(6).where(s.str.fullmatch(r"\d{1,6}"), "")


def build_interactions(raw_df, ext_df):
    out = pd.DataFrame(index=range(len(raw_df)))
    def num(col):
        if col not in raw_df.columns:
            return np.full(len(raw_df), np.nan, dtype=float)
        return pd.to_numeric(raw_df[col].astype(str).str.replace(",", "", regex=False), errors="coerce").to_numpy(float)

    loan = num("Loan_Amount")
    ltv = num("LTV")
    sal = num("Net_salary")
    age = num("Age")
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(ltv > 0, loan / (ltv / 100.0), np.nan)
    down = val - loan

    # 1) State road-tax economics
    if "x3_state_tax_60k" in ext_df:
        tax_rate = np.where(val < 60000, ext_df["x3_state_tax_60k"].to_numpy(float),
                   np.where(val < 100000, ext_df["x3_state_tax_90k"].to_numpy(float),
                            ext_df["x3_state_tax_130k"].to_numpy(float)))
        tax_flat = ext_df["x3_state_tax_flat"].fillna(0).to_numpy(float)
        tax_rs = val * (tax_rate / 100.0) + tax_flat
        exshow = val / (1.0 + np.nan_to_num(tax_rate, nan=8.0) / 100.0)
        out["fe3_road_tax_rs"] = tax_rs
        out["fe3_down_minus_tax"] = down - tax_rs
        out["fe3_down_to_tax_ratio"] = down / np.maximum(tax_rs, 500.0)
        out["fe3_loan_to_exshow"] = loan / np.maximum(exshow, 1.0)
        out["fe3_down_covers_tax"] = (down >= tax_rs).astype(float)

    # 2) Applicant vs local macro / banking / urbanization / dealer network
    if "x3_rbi_dep_raw_dep_per_capita_log" in ext_df:
        dep = ext_df["x3_rbi_dep_raw_dep_per_capita_log"].to_numpy(float)
        out["fe3_sal_vs_dep_pc"] = np.log1p(np.clip(sal, 0, None)) - dep
        out["fe3_loan_vs_dep_pc"] = np.log1p(np.clip(loan, 0, None)) - dep
    if "x3_rbi_cred_raw_cred_per_capita_log" in ext_df:
        out["fe3_sal_vs_cred_pc"] = np.log1p(np.clip(sal, 0, None)) - ext_df["x3_rbi_cred_raw_cred_per_capita_log"].to_numpy(float)
    if "x3_nightlights_ntl23_5km" in ext_df:
        ntl = np.log1p(np.clip(ext_df["x3_nightlights_ntl23_5km"].to_numpy(float), 0, None))
        out["fe3_ltv_x_ntl"] = ltv * ntl
        out["fe3_sal_vs_ntl"] = np.log1p(np.clip(sal, 0, None)) / (1.0 + ntl)
    if "x3_ghsl_smod_smod_urban_share_15km" in ext_df:
        smod = ext_df["x3_ghsl_smod_smod_urban_share_15km"].to_numpy(float)
        out["fe3_ltv_x_smod"] = ltv * smod
        out["fe3_down_x_smod"] = np.log1p(np.clip(down, 0, None)) * smod
    if "x3_dealers_tvs_dist1_log" in ext_df:
        out["fe3_ltv_x_tvs_dist"] = ltv * ext_df["x3_dealers_tvs_dist1_log"].to_numpy(float)
    if "x3_vahan_state_vahan_tvs_2w_share" in ext_df:
        out["fe3_ltv_x_tvs_share"] = ltv * ext_df["x3_vahan_state_vahan_tvs_2w_share"].to_numpy(float)
    if "x3_worldpop_pop_15km_mean" in ext_df:
        out["fe3_ltv_x_pop"] = ltv * ext_df["x3_worldpop_pop_15km_mean"].to_numpy(float)

    # 3) Non-linear affordability / risk ratios
    emi24 = 0.0499 * loan
    out["fe3_emi24_to_sal"] = emi24 / np.maximum(sal, 1000.0)
    out["fe3_disposable_after_emi"] = np.log1p(np.clip(sal - emi24, 0, None))
    out["fe3_down_to_sal_months"] = down / np.maximum(sal, 1000.0)
    out["fe3_ltv_sq"] = (ltv - 75.0) ** 2
    out["fe3_ltv_over_85"] = np.clip(ltv - 85.0, 0, None)
    out["fe3_age_x_ltv"] = age * ltv
    out["fe3_age_young_high_ltv"] = ((age < 25) & (ltv > 85)).astype(float)
    return out.astype(np.float32)


def extra_features(raw_df):
    raw_df = raw_df.reset_index(drop=True)
    pins = _clean_pins(raw_df)
    ext = get_master_lookup().get(pins).astype(np.float32)
    inter = build_interactions(raw_df, ext)
    return pd.concat([ext, inter], axis=1)


class FeaturesV3:
    def __init__(self, seed=42):
        self.fv2 = FeaturesV2(seed=seed)

    def fit(self, raw_train_df, y):
        self._raw_train = raw_train_df.reset_index(drop=True)
        self.fv2.fit(self._raw_train, y)
        return self

    def train_matrix(self):
        X2 = self.fv2.train_matrix().reset_index(drop=True).astype(np.float32)
        X3 = extra_features(self._raw_train)
        return pd.concat([X2, X3], axis=1)

    def transform(self, raw_df):
        if isinstance(raw_df, dict):
            raw_df = pd.DataFrame([raw_df])
        raw_df = raw_df.reset_index(drop=True)
        X2 = self.fv2.transform(raw_df).reset_index(drop=True).astype(np.float32)
        X3 = extra_features(raw_df)
        return pd.concat([X2, X3], axis=1)


if __name__ == "__main__":
    ensure_master_ext()
