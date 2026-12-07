"""Build all un-residualized external pincode tables into lab/v3/ext/.

Zero fairness residualization, zero loan-label usage. Pure public data lookups keyed by 6-digit pincode.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
EXT2 = ROOT / "lab/ext2"
IDP = EXT2 / "cache/idp"
OUT = ROOT / "lab/v3/ext"
OUT.mkdir(parents=True, exist_ok=True)

EXT1 = pd.read_csv(ROOT / "lab/ext/pincode.csv", dtype={"pincode": str})
PINS = EXT1[["pincode", "lat", "lon", "c11_code"]].copy()
LGD = pd.read_csv(EXT2 / "cache/lgd_map.csv", dtype={"pincode": str})[["pincode", "lgd"]]
LPOP = pd.read_csv(EXT2 / "cache/lgd_pop.csv")
DLGD = pd.read_csv(IDP / "district_lgd.csv")

# Map pincode -> state_code via LGD
LGD_STATE = DLGD[["district_code", "state_code"]].drop_duplicates("district_code").set_index("district_code")["state_code"]
PINS = PINS.merge(LGD, on="pincode", how="left")
PINS["state_code"] = PINS["lgd"].map(LGD_STATE)


def save(name, df):
    out = PINS[["pincode"]].merge(df, on="pincode", how="left")
    out.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    feats = [c for c in out.columns if c != "pincode"]
    cov = out[feats].notna().any(axis=1).mean()
    print(f"  [OK] {name:16s}: {len(feats):2d} cols | pincode coverage {cov:.4f}", flush=True)


def by_lgd(dist):
    return dist.reindex(PINS.lgd.to_numpy()).reset_index(drop=True).assign(pincode=PINS.pincode.to_numpy())


def by_state(st):
    return st.reindex(PINS.state_code.to_numpy()).reset_index(drop=True).assign(pincode=PINS.pincode.to_numpy())


def build_secc_raw():
    S = pd.read_csv(IDP / "secc.csv")
    S = S[S.category == "All"].merge(DLGD[["district_code", "census_2011_district_code"]], on="district_code")
    hh = S.tot_hh.astype(float).replace(0, np.nan)
    kuccha = S.filter(regex="^kuccha_").sum(axis=1)
    pucca = S.filter(regex="^pucca_").sum(axis=1)
    cols = {
        "inc_lt5k": S.mon_inc_lt_5k / hh,
        "inc_5k10k": S.mon_inc_5k_10k / hh,
        "inc_gt10k": S.mon_inc_gt_10k / hh,
        "landless_manual": S.landless_hh_manual_labor / hh,
        "no_literate_adult": S.no_literate_adult_25_plus / hh,
        "one_room_kucha": S.one_room_kucha_walls_and_roof / hh,
        "no_deprivation": S.no_deprivation / hh,
        "own_motor_vehicle": S.own_motor_vehicle / hh,
        "own_mech_agri": S.own_mech_agri / hh,
        "kcc_50k": S.kcc_credit_limit_50k / hh,
        "govt_employee": S.govt_employee_member / hh,
        "non_agri_ent": S.non_agri_ent / hh,
        "earning_gt10k": S.member_earning_gt_10k / hh,
        "income_tax": S.paying_income_tax / hh,
        "fridge": S.own_refrigerator / hh,
        "landline": S.own_landline_phone / hh,
        "irrigated": S.hh_irr5_acre_mul_season / hh,
        "owned_house": S.owned_hh / hh,
        "rented_house": S.rented_hh / hh,
        "kuccha_house": kuccha / hh,
        "pucca_house": pucca / hh,
        "src_cultivation": S.cultivation / hh,
        "src_casual_labour": S.casual_labor / hh,
        "src_govt_job": S.govt_jobs / hh,
        "src_private_job": S.private_sector_jobs / hh,
        "src_own_enterprise": S.non_agri_own_enterprise / hh,
        "salaried": (S.govt_jobs + S.public_sector_jobs + S.private_sector_jobs) / hh,
        "rural_hh_log": np.log1p(hh),
    }
    for extra in ["hh_considered_deprivation", "sc_st_hh", "female_head_no_adult_16_59"]:
        if extra in S.columns:
            cols[extra] = S[extra] / hh
    f = pd.DataFrame(cols)
    f.index = S.census_2011_district_code.to_numpy()
    f = f[~f.index.duplicated()]
    df = f.reindex(PINS.c11_code.to_numpy()).reset_index(drop=True).assign(pincode=PINS.pincode.to_numpy())
    save("secc_raw", df)


def build_rbi_dep_raw():
    D = pd.read_csv(IDP / "populationgroup-wise-deposits.csv")
    g = D.groupby(["district_code", "year", "population_group"])[["no_of_offices", "no_of_accounts", "deposit_amount"]].sum()
    tot = g.groupby(level=[0, 1]).sum()
    t22 = tot.xs(2022, level=1)
    t20 = tot.xs(2020, level=1)
    rur = g.xs("Rural", level=2).xs(2022, level=1).reindex(t22.index).fillna(0)
    pop = LPOP.set_index("lgd").lgd_pop.reindex(t22.index)
    f = pd.DataFrame(index=t22.index)
    f["dep_per_capita_log"] = np.log((t22.deposit_amount + 1) / pop)
    f["dep_accounts_per_capita"] = t22.no_of_accounts / pop
    f["dep_offices_per_100k"] = 1e5 * t22.no_of_offices / pop
    f["dep_per_account_log"] = np.log((t22.deposit_amount + 1) / (t22.no_of_accounts + 1))
    f["dep_rural_share"] = rur.deposit_amount / t22.deposit_amount
    f["dep_rural_office_share"] = rur.no_of_offices / t22.no_of_offices
    f["dep_growth_2y"] = np.log((t22.deposit_amount + 1) / (t20.deposit_amount.reindex(t22.index) + 1))
    B = pd.read_csv(IDP / "bankgroup-wise-deposits.csv")
    b = B[B.year == B.year.max()].groupby(["district_code", "bank_group"]).deposits.sum().unstack(fill_value=0)
    tb = b.sum(axis=1)
    f["dep_private_share"] = (b.get("Private Sector Banks", 0) / tb).reindex(f.index)
    f["dep_rrb_share"] = (b.get("Regional Rural Banks", 0) / tb).reindex(f.index)
    f = f.replace([np.inf, -np.inf], np.nan)
    save("rbi_dep_raw", by_lgd(f))


def build_rbi_cred_raw():
    use = ["year", "district_code", "population_group", "occupation_group", "no_of_accounts", "amount_outstanding"]
    C = pd.read_csv(IDP / "credit-by-scheduled-commercial-banks.csv", usecols=use)
    yr = C.year.max()
    C_cur = C[C.year == yr]
    tot = C_cur.groupby("district_code")[["no_of_accounts", "amount_outstanding"]].sum()
    occ = C_cur.groupby(["district_code", "occupation_group"]).amount_outstanding.sum().unstack(fill_value=0)
    # 2-year credit growth if available
    yrs = sorted(C.year.unique())
    prev_yr = yrs[-3] if len(yrs) >= 3 else yrs[0]
    tot_prev = C[C.year == prev_yr].groupby("district_code")["amount_outstanding"].sum()
    D = pd.read_csv(IDP / "populationgroup-wise-deposits.csv")
    dep = D[D.year == D.year.max()].groupby("district_code").deposit_amount.sum()
    pop = LPOP.set_index("lgd").lgd_pop.reindex(tot.index)
    f = pd.DataFrame(index=tot.index)
    f["cred_per_capita_log"] = np.log((tot.amount_outstanding + 1) / pop)
    f["cred_accounts_per_capita"] = tot.no_of_accounts / pop
    f["cd_ratio"] = (tot.amount_outstanding / dep.reindex(tot.index)).clip(0, 5)
    f["cred_per_account_log"] = np.log((tot.amount_outstanding + 1) / (tot.no_of_accounts + 1))
    f["cred_growth"] = np.log((tot.amount_outstanding + 1) / (tot_prev.reindex(tot.index) + 1))
    occ_tot = occ.sum(axis=1).replace(0, np.nan)
    for o in occ.columns:
        key = "".join(ch for ch in str(o).lower() if ch.isalnum())[:14]
        f[f"cred_share_{key}"] = occ[o] / occ_tot
    f = f.replace([np.inf, -np.inf], np.nan)
    save("rbi_cred_raw", by_lgd(f))


def build_dbt_raw():
    T = pd.read_csv(IDP / "district-wise-fund-transfers.csv")
    T = T[T.fy.isin(["2021-22", "2022-23", "2023-24"])]
    g = T.groupby("district_code")[["total_dbt_transfer_inr", "no_of_dbt_transactions"]].sum(min_count=1)
    pop = LPOP.set_index("lgd").lgd_pop.reindex(g.index)
    f = pd.DataFrame(index=g.index)
    f["dbt_inr_per_capita_log"] = np.log1p(g.total_dbt_transfer_inr / 3 / pop)
    f["dbt_tx_per_capita"] = g.no_of_dbt_transactions / 3 / pop
    f["dbt_inr_per_tx_log"] = np.log1p(g.total_dbt_transfer_inr / g.no_of_dbt_transactions)
    f = f.replace([np.inf, -np.inf], np.nan)
    save("dbt_raw", by_lgd(f))


def build_rainfall():
    R = pd.read_csv(IDP / "cdsp-rainfall.csv", usecols=["district_code", "average_rainfall", "standard_deviation", "highest_rainfall"])
    g = R.groupby("district_code").agg(
        rain_mean=("average_rainfall", "mean"),
        rain_max=("average_rainfall", "max"),
        rain_std=("standard_deviation", "mean"),
        rain_peak=("highest_rainfall", "max"),
    )
    g["rain_cv"] = g["rain_std"] / (g["rain_mean"] + 1.0)
    g["rain_seasonality"] = g["rain_max"] / (g["rain_mean"] + 1.0)
    g["rain_mean_log"] = np.log1p(g["rain_mean"])
    save("rainfall", by_lgd(g))


def build_mgnrega():
    use = ["year", "district_code", "reg_hh", "emp_demand_hh", "emp_avail_hh",
           "emp_avail_central_persondays", "fam_completed_100_days"]
    chunks = []
    for ch in pd.read_csv(IDP / "employment-generated.csv", usecols=use, chunksize=250_000):
        ch = ch[ch["year"].isin(["2021-2022", "2022-2023", "2023-2024"])]
        if len(ch):
            chunks.append(ch.groupby("district_code")[use[2:]].sum())
    if not chunks:
        print("  [SKIP] mgnrega: no recent years", flush=True)
        return
    g = pd.concat(chunks).groupby(level=0).sum()
    pop = LPOP.set_index("lgd").lgd_pop.reindex(g.index)
    f = pd.DataFrame(index=g.index)
    f["mgnrega_reghh_per_cap"] = g["reg_hh"] / pop
    f["mgnrega_demand_rate"] = g["emp_demand_hh"] / (g["reg_hh"] + 1)
    f["mgnrega_avail_ratio"] = g["emp_avail_hh"] / (g["emp_demand_hh"] + 1)
    f["mgnrega_pdays_per_cap"] = np.log1p(g["emp_avail_central_persondays"] / pop)
    f["mgnrega_100d_share"] = g["fam_completed_100_days"] / (g["emp_avail_hh"] + 1)
    f = f.replace([np.inf, -np.inf], np.nan)
    save("mgnrega", by_lgd(f))


def build_vahan():
    # 1) Vehicle class at state level (2W share, moped/scooter/motorcycle mix, transport share)
    V = pd.read_csv(IDP / "registrations-by-vehicle-class.csv",
                    usecols=["date", "state_code", "vehicle_class", "registration_type", "registrations"])
    V["yr"] = V["date"].str[:4]
    V = V[V["yr"].isin(["2022", "2023", "2024"])]
    tot = V.groupby("state_code")["registrations"].sum()
    rt = V.groupby(["state_code", "registration_type"])["registrations"].sum().unstack(fill_value=0)
    vc = V.groupby(["state_code", "vehicle_class"])["registrations"].sum().unstack(fill_value=0)
    f = pd.DataFrame(index=tot.index)
    f["vahan_tot_log"] = np.log1p(tot)
    f["vahan_transport_share"] = vc.get("Transport", 0) / (tot + 1)
    cols_2w = [c for c in rt.columns if any(k in c.lower() for k in ("two wheeler", "moped", "motor cycle", "scooter"))]
    cols_moped = [c for c in rt.columns if "moped" in c.lower()]
    cols_car = [c for c in rt.columns if "motor car" in c.lower()]
    sum_2w = rt[cols_2w].sum(axis=1) if cols_2w else 0
    f["vahan_2w_share"] = sum_2w / (tot + 1)
    f["vahan_moped_share_of_2w"] = (rt[cols_moped].sum(axis=1) if cols_moped else 0) / (sum_2w + 1)
    f["vahan_car_share"] = (rt[cols_car].sum(axis=1) if cols_car else 0) / (tot + 1)

    # 2) Maker shares at state level (TVS, Hero, Honda, Bajaj, Royal Enfield, Suzuki)
    M = pd.read_csv(IDP / "registrations-by-maker.csv",
                    usecols=["date", "state_code", "registration_type", "registrations"])
    M["yr"] = M["date"].str[:4]
    M = M[M["yr"].isin(["2022", "2023", "2024"])]
    mtot = M.groupby("state_code")["registrations"].sum()
    M["mk"] = M["registration_type"].fillna("").str.upper()
    for tag, pat in [("tvs", "TVS MOTOR"), ("hero", "HERO MOTOCORP"), ("honda", "HONDA MOTORCYCLE"),
                     ("bajaj", "BAJAJ AUTO"), ("suzuki", "SUZUKI MOTORCYCLE")]:
        sub = M[M["mk"].str.contains(pat, regex=False)].groupby("state_code")["registrations"].sum()
        f[f"vahan_share_{tag}"] = sub.reindex(f.index).fillna(0) / (mtot.reindex(f.index) + 1)
    # TVS share among top 5 2W OEMs
    top5 = sum(f[f"vahan_share_{t}"] for t in ("tvs", "hero", "honda", "bajaj", "suzuki"))
    f["vahan_tvs_2w_share"] = f["vahan_share_tvs"] / (top5 + 1e-6)
    save("vahan_state", by_state(f))


def build_dealers():
    # Combine OSM moto dealers + parsed TVS store pages (lat/lon)
    osm_pts = []
    p_osm = EXT2 / "cache/osm/moto.json"
    if p_osm.exists():
        j = json.load(open(p_osm))
        for el in j.get("elements", []):
            lat = el.get("lat") or (el.get("center") or {}).get("lat")
            lon = el.get("lon") or (el.get("center") or {}).get("lon")
            if lat and lon:
                osm_pts.append((float(lat), float(lon)))
    tvs_pts = []
    pages_dir = EXT2 / "cache/tvs/pages"
    if pages_dir.exists():
        lat_re = re.compile(r'"latitude"\s*:\s*"?([0-9.+-]+)"?')
        lon_re = re.compile(r'"longitude"\s*:\s*"?([0-9.+-]+)"?')
        for fp in pages_dir.glob("*.html"):
            try:
                txt = fp.read_text(errors="ignore")
                mlat = lat_re.search(txt)
                mlon = lon_re.search(txt)
                if mlat and mlon:
                    la, lo = float(mlat.group(1)), float(mlon.group(1))
                    if 6 <= la <= 38 and 67 <= lo <= 98:
                        tvs_pts.append((la, lo))
            except Exception:
                pass
    print(f"  Dealer points: OSM moto={len(osm_pts)}, TVS pages={len(tvs_pts)}", flush=True)

    def to_xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]) * 6371.0

    ok = PINS.lat.notna() & PINS.lon.notna()
    qxyz = to_xyz(PINS.loc[ok, "lat"].to_numpy(), PINS.loc[ok, "lon"].to_numpy())
    out = pd.DataFrame({"pincode": PINS.pincode})
    for tag, pts in [("osm_moto", osm_pts), ("tvs", tvs_pts)]:
        if len(pts) < 50:
            continue
        arr = np.array(pts)
        tree = cKDTree(to_xyz(arr[:, 0], arr[:, 1]))
        d1, _ = tree.query(qxyz, k=1)
        d3, _ = tree.query(qxyz, k=3)
        c10 = tree.query_ball_point(qxyz, r=10.0, return_length=True)
        c25 = tree.query_ball_point(qxyz, r=25.0, return_length=True)
        c50 = tree.query_ball_point(qxyz, r=50.0, return_length=True)
        for col, vals in [(f"{tag}_dist1_log", np.log1p(d1)),
                          (f"{tag}_dist3_log", np.log1p(d3[:, 2])),
                          (f"{tag}_cnt10_log", np.log1p(c10)),
                          (f"{tag}_cnt25_log", np.log1p(c25)),
                          (f"{tag}_cnt50_log", np.log1p(c50))]:
            s = np.full(len(PINS), np.nan)
            s[ok.to_numpy()] = vals
            out[col] = s
    save("dealers", out)


def build_elevation_clean():
    pts = pd.read_csv(EXT2 / "cache/elev/points.csv", dtype={"pincode": str})
    pts["elev"] = np.nan
    for f in sorted((EXT2 / "cache/elev").glob("*_*.json")):
        j = json.load(open(f))
        vals = [np.nan if r.get("elevation") is None else float(r["elevation"]) for r in j["res"]]
        pts.loc[j["idx"], "elev"] = vals
    c = pts[(pts.dy == 0) & (pts.dx == 0)].set_index("pincode").elev
    d = pd.DataFrame({"pincode": PINS.pincode})
    d["elev_m"] = c.reindex(PINS.pincode).to_numpy(dtype=float)
    off = pts[~((pts.dy == 0) & (pts.dx == 0))]
    if off.elev.notna().any():
        g = off.groupby("pincode").elev
        rel = (g.max() - g.min()).reindex(PINS.pincode).to_numpy(dtype=float)
        d["relief_3km"] = np.fmax(rel, np.abs(g.max().reindex(PINS.pincode).to_numpy(dtype=float) - d["elev_m"]))
        d["elev_log"] = np.log1p(np.clip(d["elev_m"], 0, None))
    save("elevation", d)


if __name__ == "__main__":
    print("Building un-residualized external tables in lab/v3/ext/...", flush=True)
    build_secc_raw()
    build_rbi_dep_raw()
    build_rbi_cred_raw()
    build_dbt_raw()
    build_rainfall()
    build_mgnrega()
    build_vahan()
    build_dealers()
    build_elevation_clean()
    # Also copy already-unresidualized rasters + state.csv
    for nm in ["worldpop", "nightlights", "roads", "state"]:
        src = EXT2 / f"{nm}.csv"
        if src.exists():
            df = pd.read_csv(src, dtype={"pincode": str})
            save(nm, df)
    print("DONE.", flush=True)
