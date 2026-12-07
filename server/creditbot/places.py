"""Public facts about each pincode, used by the localhost model.

One row per 6 digit pincode (all of India, not only the ones in the training file):
  lat, lon and distances to towns and cities  GeoNames (CC BY 4.0) and the India Post directory
  post office counts and branch office share  India Post pincode directory (data.gov.in)
  c11_*  the district's Census 2011 figures   Census of India 2011, districts placed with the
                                               DataMeet 2011 boundaries (CC BY 2.5 India)
  geo_cluster_*  cells of 30, 100 and 300 nearby pincodes (k-means on lat/lon)
  district_code  the Census 2011 district code
Nothing in it comes from the loan data or its decisions. pipeline/places.py makes the file.

The district's sex ratio, Scheduled Caste and Scheduled Tribe shares and female literacy are not
in it, since they describe protected groups, and the other c11_* columns have had whatever those
explain taken out (see pipeline/places.py). So the numbers here are already the model's inputs.

A pincode that isn't in the table gets the typical values of the pincodes sharing its first
5, 4 or 3 digits. A blank or broken pincode gets blanks, which the models handle.
"""
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
table_file = here / "data" / "pincodes.csv.gz"
# ids rather than amounts: a fallback takes the most common one, not the median
id_columns = ["geo_cluster_30", "geo_cluster_100", "geo_cluster_300", "district_code"]


class Places:
    def __init__(self, path=table_file):
        tab = pd.read_csv(path, dtype={"pincode": str})
        tab["pincode"] = tab["pincode"].str.zfill(6)
        self.table = tab.set_index("pincode").astype(float)
        self.columns = list(self.table.columns)
        numbers = [c for c in self.columns if c not in id_columns]
        ids = [c for c in self.columns if c in id_columns]
        self.by_prefix = {}
        for k in (5, 4, 3):
            g = self.table.groupby(self.table.index.str[:k])
            typical = g[numbers].median()
            for c in ids:
                typical[c] = most_common(self.table.index.str[:k], self.table[c])
            self.by_prefix[k] = typical[self.columns]

    def lookup(self, pincodes):
        """Pincodes (clean 6 digit strings or blanks) -> frame of numbers, one row each."""
        pins = pd.Series(pincodes, dtype=object).fillna("").astype(str).to_numpy()
        out = self.table.reindex(pins)
        missing = out.isna().all(axis=1).to_numpy() & (pd.Series(pins).str.len() == 6).to_numpy()
        for k in (5, 4, 3):
            if not missing.any():
                break
            rows = np.where(missing)[0]
            out.iloc[rows] = self.by_prefix[k].reindex([p[:k] for p in pins[rows]]).to_numpy()
            missing &= out.isna().all(axis=1).to_numpy()
        return out.reset_index(drop=True)


def most_common(keys, values):
    d = pd.DataFrame({"k": keys, "v": values.to_numpy()}).dropna()
    n = d.groupby(["k", "v"]).size().reset_index(name="n")
    # ties go to the smaller id, so the answer never depends on row order
    n = n.sort_values(["n", "v"], ascending=[False, True]).drop_duplicates("k")
    return n.set_index("k")["v"]


_loaded = {}


def load(path=None):
    key = str(path or table_file)
    if key not in _loaded:
        _loaded[key] = Places(key)
    return _loaded[key]
