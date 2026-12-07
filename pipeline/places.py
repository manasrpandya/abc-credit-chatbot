"""Makes server/creditbot/data/pincodes.csv.gz, the pincode table the localhost model reads.

    python -m pipeline.places path/to/pincode.csv

The input is the full joined pincode table (directory, GeoNames, Census 2011 and more, see the
readme for the sources). Only the columns the model uses are kept, rounded to 5 significant
figures, which keeps the file small.

Some census columns describe who lives in a district rather than how it lives: the sex ratio
and the shares of Scheduled Castes and of Scheduled Tribes. They stand for protected groups, so
they are not features. Female literacy is dropped too: it is measured for one sex only, and
next to overall literacy it gives the gap between women and men.

The three protected columns are also taken out of the other census columns: each one is
regressed on them across all pincodes, unweighted (linear plus a cubic spline of each), and only
what is left over is kept, plus the column's mean so the numbers stay readable. This uses no
loan data, so the shipped table is already in its final form and serving does nothing extra.

The location columns (coordinates, post offices, distances to towns) are left as they are.
Taking the protected columns out of the coordinates too made things worse: a coordinate minus
a fitted share, next to the other location columns, gives the share back. Where a pincode is
can still hint at who lives around it, as the pincode digits always could; pipeline/fairness.py
measures what reaches the decisions.

The protected columns go to a small separate file per district (pipeline/district_groups.csv.gz),
which only pipeline/fairness.py reads, to check the model afterwards.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from . import root

out_file = root / "server" / "creditbot" / "data" / "pincodes.csv.gz"
groups_file = root / "pipeline" / "district_groups.csv.gz"

location = ["lat", "lon", "po_n_offices", "po_n_bo", "po_n_so", "po_has_ho", "po_bo_share", "po_nondelivery_share",
            "po_urbanname_share", "po_n_districts", "gn_n_places", "nb_pins_5km", "nb_pins_10km", "nb_pins_25km",
            "nb_offices_5km", "nb_offices_10km", "nb_offices_25km", "nb_dist_5th_pin_km", "dist_ho_km",
            "dist_city_1m_km", "dist_city_300k_km", "dist_city_100k_km", "dist_town_15k_km",
            "dist_state_capital_km", "towns_25km_n", "towns_25km_log_pop", "urban_gravity_100km"]
cells = ["geo_cluster_30", "geo_cluster_100", "geo_cluster_300"]
# who lives there: never a feature, only used to clean the other columns and to audit the model
protected = ["c11_sex_ratio", "c11_sc_share", "c11_st_share"]
dropped = protected + ["c11_female_literacy"]


def census_columns(table):
    return [c for c in table.columns
            if c.startswith("c11_") and c not in ("c11_code", "c11_district") and c not in dropped]


def protected_basis(z):
    """Design matrix of the protected columns: each one linear and as a cubic spline."""
    z = (z - z.mean()) / z.std()
    spline = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False).fit_transform(z)
    return np.column_stack([np.ones(len(z)), z.to_numpy(), spline])


def without_protected(table, columns):
    """Each column minus what the protected columns explain about it (least squares over the
    pincodes that have it), plus its mean."""
    basis = protected_basis(table[protected].astype(float))
    out = table.copy()
    for c in columns:
        v = pd.to_numeric(table[c], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(v)
        coef, *_ = np.linalg.lstsq(basis[ok], v[ok], rcond=None)
        out[c] = np.where(ok, v - basis @ coef + v[ok].mean(), np.nan)
    return out


def rounded(v):
    # 5 significant figures, about 100 m for lat and lon
    v = pd.to_numeric(v, errors="coerce").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        digits = 4 - np.floor(np.log10(np.abs(v)))
    digits = np.where(np.isfinite(digits), digits, 0).astype(int)
    return [round(x, d) if np.isfinite(x) else np.nan for x, d in zip(v, digits)]


def compact(table):
    """The columns the model needs, cleaned of the protected ones, with the census district
    code as district_code."""
    table = table.copy()
    table["pincode"] = table["pincode"].astype(str).str.zfill(6)
    numbers = location + census_columns(table)
    clean = without_protected(table, census_columns(table))
    out = clean[["pincode"] + numbers + cells].copy()
    out["district_code"] = pd.to_numeric(table["c11_code"], errors="coerce")
    for c in numbers:
        out[c] = rounded(out[c])
    return out.sort_values("pincode")


def district_groups(table):
    """One row per census district with its protected columns, for the fairness check only."""
    d = table.assign(district_code=pd.to_numeric(table["c11_code"], errors="coerce")).dropna(subset=["district_code"])
    d = d.groupby("district_code")[protected].first().reset_index()
    d["district_code"] = d["district_code"].astype(int)
    return d


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    table = pd.read_csv(sys.argv[1], dtype={"pincode": str})
    out = compact(table)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_file, index=False, compression={"method": "gzip", "mtime": 0})
    district_groups(table).to_csv(groups_file, index=False, compression={"method": "gzip", "mtime": 0})
    print(out_file, len(out), "pincodes,", out.shape[1] - 1, "columns,",
          round(out_file.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
