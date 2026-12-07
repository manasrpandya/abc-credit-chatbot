"""Map VAHAN RTO-level registrations (maker + vehicle class) to district -> pincode features (lab/v3/ext/vahan_dist.csv)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IDP = ROOT / "lab/ext2/cache/idp"
EXT1 = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})[["pincode", "c11_district"]]
LGD_MAP = pd.read_csv(ROOT / "lab/ext2/cache/lgd_map.csv", dtype={"pincode": str})[["pincode", "lgd"]]
DLGD = pd.read_csv(IDP / "district_lgd.csv")


def norm_name(s):
    s = re.sub(r"[^a-z0-9 ]+", " ", str(s).lower())
    for tok in ("rto", "dto", "arto", "rla", "sta", "dt", "dist", "district", "office", "sub", "regional",
                "transport", "east", "west", "north", "south", "central", "rural", "urban", "city", "zone"):
        s = re.sub(rf"\b{tok}\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build():
    # Build (state_code, norm_district_name) -> district_code lookup
    DLGD["nd"] = DLGD["district_name"].map(norm_name)
    d_lkp = DLGD.dropna(subset=["nd"]).drop_duplicates(["state_code", "nd"]).set_index(["state_code", "nd"])["district_code"].to_dict()
    # Also first-word fallback per state
    DLGD["w1"] = DLGD["nd"].str.split().str[0]
    w1_lkp = DLGD.dropna(subset=["w1"]).drop_duplicates(["state_code", "w1"]).set_index(["state_code", "w1"])["district_code"].to_dict()

    def map_rto(df):
        nr = df["rto"].map(norm_name)
        w1 = nr.str.split().str[0]
        sc = df["state_code"]
        dc = [d_lkp.get((s, n)) or w1_lkp.get((s, w)) for s, n, w in zip(sc, nr, w1)]
        return pd.Series(dc, index=df.index)

    # 1) Maker registrations (2022-2024)
    M = pd.read_csv(IDP / "registrations-by-maker.csv",
                    usecols=["date", "state_code", "rto", "registration_type", "registrations"])
    M = M[M["date"].str[:4].isin(["2022", "2023", "2024"])].copy()
    M["lgd"] = map_rto(M)
    matched_m = M["lgd"].notna().mean()
    M = M.dropna(subset=["lgd"])
    M["lgd"] = M["lgd"].astype(int)
    M["yr"] = M["date"].str[:4]
    M["mk"] = M["registration_type"].fillna("").str.upper()

    tot = M.groupby("lgd")["registrations"].sum()
    y24 = M[M["yr"] == "2024"].groupby("lgd")["registrations"].sum()
    y22 = M[M["yr"] == "2022"].groupby("lgd")["registrations"].sum()
    f = pd.DataFrame(index=tot.index)
    f["vd_tot_log"] = np.log1p(tot)
    f["vd_growth_22_24"] = np.log1p(y24.reindex(tot.index).fillna(0)) - np.log1p(y22.reindex(tot.index).fillna(0))
    for tag, pat in [("tvs", "TVS MOTOR"), ("hero", "HERO MOTOCORP"), ("honda", "HONDA MOTORCYCLE"), ("bajaj", "BAJAJ AUTO")]:
        sub = M[M["mk"].str.contains(pat, regex=False)].groupby("lgd")["registrations"].sum()
        f[f"vd_share_{tag}"] = sub.reindex(tot.index).fillna(0) / (tot + 1)
    top4 = sum(f[f"vd_share_{t}"] for t in ("tvs", "hero", "honda", "bajaj"))
    f["vd_tvs_2w_share"] = f["vd_share_tvs"] / (top4 + 1e-6)

    # 2) Vehicle class (2022-2024)
    V = pd.read_csv(IDP / "registrations-by-vehicle-class.csv",
                    usecols=["date", "state_code", "rto", "vehicle_class", "registration_type", "registrations"])
    V = V[V["date"].str[:4].isin(["2022", "2023", "2024"])].copy()
    V["lgd"] = map_rto(V)
    V = V.dropna(subset=["lgd"])
    V["lgd"] = V["lgd"].astype(int)
    vtot = V.groupby("lgd")["registrations"].sum()
    rt = V.groupby(["lgd", "registration_type"])["registrations"].sum().unstack(fill_value=0)
    cols_2w = [c for c in rt.columns if any(k in c.lower() for k in ("two wheeler", "moped", "motor cycle", "scooter"))]
    cols_moped = [c for c in rt.columns if "moped" in c.lower()]
    cols_car = [c for c in rt.columns if "motor car" in c.lower()]
    s2w = rt[cols_2w].sum(axis=1) if cols_2w else 0
    f["vd_2w_share"] = (s2w / (vtot + 1)).reindex(f.index)
    f["vd_moped_of_2w"] = ((rt[cols_moped].sum(axis=1) if cols_moped else 0) / (s2w + 1)).reindex(f.index)
    f["vd_car_share"] = ((rt[cols_car].sum(axis=1) if cols_car else 0) / (vtot + 1)).reindex(f.index)

    pins = EXT1[["pincode"]].merge(LGD_MAP, on="pincode", how="left")
    out = f.reindex(pins["lgd"].to_numpy()).reset_index(drop=True).assign(pincode=pins["pincode"].to_numpy())
    out = out[["pincode"] + list(f.columns)]
    out.to_csv(ROOT / "lab/v3/ext/vahan_dist.csv", index=False, float_format="%.6g")
    cov = out.drop(columns="pincode").notna().any(axis=1).mean()
    print(f"[OK] vahan_dist: {len(f.columns)} cols | RTO match={matched_m:.3f} | pincode coverage={cov:.4f}", flush=True)


if __name__ == "__main__":
    build()
