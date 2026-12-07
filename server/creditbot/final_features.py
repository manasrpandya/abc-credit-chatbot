"""Features for the localhost model: a LightGBM and CatBoost blend, stacked with a spline
logistic regression. pipeline/train_final.py fits it and final_model.py serves it.

This side uses pandas, unlike features.py, because only the localhost version and the training
need it. Everything is fitted on training rows and saved as plain json, so nothing here pickles.

Each pincode also brings public facts about its area from places.py: where it is, how built up
it is, and its district's Census 2011 figures, with the columns about protected groups removed.
They hold no loan data, so they're looked up, not fitted.

Gender and ID are never read.
"""
import gzip
import json

import numpy as np
import pandas as pd

from . import places

text_fields = ["Qualifications", "Employment_Type", "Pincode", "Product_Code", "Resident_Type",
               "Final_Tier", "Make_Code", "Model_Description", "Model_Variant", "PAST_LOANS_ACTIVE"]
number_fields = ["Age", "Loan_Amount", "LTV", "Net_salary"]
input_fields = text_fields + number_fields

# raw categories catboost encodes itself
catboost_cats = ["Qualifications", "Employment_Type", "Resident_Type", "Final_Tier", "Product_Code",
                 "Make_Code", "Model_Variant", "Model_Description", "PAST_LOANS_ACTIVE",
                 "pin2", "pin3", "pin4", "Pincode", "district", "cell30", "cell100", "cell300"]
# the area cells and the census district, as text keys
area_keys = {"cell30": "geo_cluster_30", "cell100": "geo_cluster_100", "cell300": "geo_cluster_300",
             "district": "district_code"}
coded_fields = ["Qualifications", "Employment_Type", "Resident_Type", "Product_Code", "Make_Code",
                "Model_Variant", "Model_Description", "PAST_LOANS_ACTIVE"]
count_keys = ["Pincode", "pin3", "pin4", "pin5", "Model_Description", "Model_Variant", "pin_model", "pin_prod"]


def _text(s):
    s = s.fillna("").astype(str)
    s = s.str.replace("â€“", "-", regex=False).str.replace("–", "-", regex=False).str.replace("—", "-", regex=False)
    return s.str.replace(r"\s+", " ", regex=True).str.strip().str.upper()


def _number(s):
    # "1,20,000", "₹ 85000" and " 32 " all read as numbers, anything else is missing
    s = s.fillna("").astype(str).str.replace(r"[,\s₹]", "", regex=True)
    return pd.to_numeric(s, errors="coerce").astype(float)


def clean(raw):
    """Any frame in the training layout -> tidy frame. Missing columns count as blank."""
    raw = raw.reset_index(drop=True)
    n = len(raw)
    t = pd.DataFrame(index=range(n))
    for f in text_fields:
        t[f] = _text(raw[f]) if f in raw else ""
    for f in number_fields:
        t[f] = _number(raw[f]) if f in raw else np.nan
    t["Model_Variant"] = t["Model_Variant"].str.replace(r"(\d+)\s*CC", r"\1 CC", regex=True)

    pin = t["Pincode"].str.replace(r"\.0$", "", regex=True)
    t["Pincode"] = pin.where(pin.str.fullmatch(r"\d{6}"), "")
    for k in (2, 3, 4, 5):
        t[f"pin{k}"] = t["Pincode"].str[:k]
    t["pin_num"] = pd.to_numeric(t["Pincode"], errors="coerce").astype(float)

    t["ltv_raw"] = t["LTV"]
    t.loc[~(t["LTV"] > 0) | (t["LTV"] > 150), "LTV"] = np.nan
    t["sal_raw"] = t["Net_salary"]
    t.loc[~(t["Net_salary"] >= 1000), "Net_salary"] = np.nan
    t.loc[(t["Age"] < 15) | (t["Age"] > 100), "Age"] = np.nan
    t.loc[~(t["Loan_Amount"] > 0), "Loan_Amount"] = np.nan

    md = t["Model_Description"]
    t["md_disc"] = md.str.contains("DISC").astype(float)
    t["md_drum"] = md.str.contains("DRUM").astype(float)
    t["md_edition"] = md.str.contains("EDITION|SPECIAL|SE |SMARTXONNECT|SXC|CONNECT", regex=True).astype(float)
    t["md_cc"] = pd.to_numeric(md.str.extract(r"(\d{3})")[0], errors="coerce").astype(float)
    return t


def combo(t, cols):
    """Joined key of several columns, blank if any of them is blank."""
    out = t[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + "|" + t[c].astype(str)
    return out.where(~(t[cols] == "").any(axis=1), "")


def _mode_map(keys, values):
    d = pd.DataFrame({"k": keys, "v": values})
    d = d[(d.k != "") & (d.v != "")]
    if not len(d):
        return {}
    return d.groupby("k").v.agg(lambda s: s.value_counts().index[0]).to_dict()


def _as_dict(series):
    return {str(k): float(v) for k, v in series.items() if pd.notna(v)}


def _map(keys, table):
    return keys.map(table).astype(float)


def _ltv_band(ltv):
    band = pd.cut(ltv, [0, 70, 80, 85, 90, 200], labels=False)
    return band.astype("Int64").astype(str).replace("<NA>", "").fillna("")


class Encoding:
    """Smoothed decline rate of a key, backing off level by level: each level is shrunk toward
    the rate of the level before it, and a key nobody has seen gets the parent's rate."""

    def __init__(self, name, levels, m=20.0):
        self.name, self.levels, self.m = name, levels, m
        self.base, self.tables = 0.0, []

    def fit(self, keys, y):
        y = np.asarray(y, dtype=float)
        self.base = float(y.mean())
        self.tables = []
        prior = pd.Series(np.full(len(y), self.base), index=keys.index)
        for level in self.levels:
            k = keys[level]
            d = pd.DataFrame({"k": k, "y": y, "p": prior})[k != ""]
            g = d.groupby("k").agg(n=("y", "size"), s=("y", "sum"), p=("p", "sum"))
            rate = (g.s + self.m * g.p / g.n) / (g.n + self.m)
            table = rate.to_dict()
            self.tables.append(table)
            prior = _map(k, table).fillna(prior)
        return self

    def transform(self, keys):
        cur = pd.Series(np.full(len(keys), self.base), index=keys.index)
        for level, table in zip(self.levels, self.tables):
            cur = _map(keys[level], table).fillna(cur)
        return cur.to_numpy()

    def to_dict(self):
        return {"name": self.name, "levels": self.levels, "m": self.m, "base": self.base,
                "tables": [{str(k): float(v) for k, v in t.items()} for t in self.tables]}

    @classmethod
    def from_dict(cls, d):
        e = cls(d["name"], d["levels"], d["m"])
        e.base, e.tables = d["base"], d["tables"]
        return e


def encodings(m=20.0):
    pins = ["pin2", "pin3", "pin4", "pin5", "Pincode"]
    out = [Encoding("te_" + p.lower(), pins[:i + 1], m) for i, p in enumerate(pins)]
    vehicle = ["Make_Code", "Model_Variant", "Model_Description"]
    out += [Encoding("te_" + n, vehicle[:i + 1], m) for i, n in enumerate(["make", "variant", "model"])]
    for f in ["Employment_Type", "Qualifications", "Final_Tier", "Product_Code", "Resident_Type", "PAST_LOANS_ACTIVE"]:
        out.append(Encoding("te_" + f.lower(), [f], m))
    pairs = [("pin3_prod", "pin3"), ("pin_prod", "Pincode"), ("prod_emp", "Product_Code"),
             ("tier_prod", "Final_Tier"), ("pin3_ltvb", "pin3"), ("model_ltvb", "Model_Description"),
             ("pin3_model", "pin3")]
    out += [Encoding("te_" + name, [parent, "k_" + name], m) for name, parent in pairs]
    # nearby pincodes grouped into cells of growing detail, an alternative to the pincode digits
    cells = ["cell30", "cell100", "cell300"]
    out += [Encoding("te_cells", cells, m), Encoding("te_cells_pin", cells + ["Pincode"], m)]
    return out


def encoding_keys(t):
    k = t.copy()
    k["ltvb"] = _ltv_band(t.LTV)
    k["k_pin3_prod"] = combo(t, ["pin3", "Product_Code"])
    k["k_pin_prod"] = combo(t, ["Pincode", "Product_Code"])
    k["k_prod_emp"] = combo(t, ["Product_Code", "Employment_Type"])
    k["k_tier_prod"] = combo(t, ["Final_Tier", "Product_Code"])
    k["k_pin3_ltvb"] = combo(k, ["pin3", "ltvb"])
    k["k_model_ltvb"] = combo(k, ["Model_Description", "ltvb"])
    k["k_pin3_model"] = combo(t, ["pin3", "Model_Description"])
    return k


class TreeFeatures:
    """Features for the LightGBM and CatBoost parts.

    fit(t, y) learns label-free lookups (medians, counts, codes) and the decline rate encodings.
    The encodings for the training rows themselves are out of fold (inner folds, drawn with
    seed), so no training row sees its own label. Other rows get encodings fitted on all of them.
    """

    def __init__(self, m=20.0, inner_folds=5):
        self.m, self.inner_folds = m, inner_folds

    # label-free part
    def repair(self, t):
        """Fill make, variant, product from the model, and tier from the pincode. Also adds the
        pincode's area facts (pl_*) and its area keys."""
        t = t.copy()
        if "pl_lat" not in t:
            area = places.load().lookup(t["Pincode"]).set_axis(t.index)
            keys = pd.DataFrame({key: area[c].round().astype("Int64").astype(str).replace("<NA>", "").fillna("")
                                 for key, c in area_keys.items()})
            t = pd.concat([t, area.add_prefix("pl_"), keys], axis=1)
        for f in ("Make_Code", "Model_Variant", "Product_Code"):
            miss = t[f] == ""
            if miss.any():
                t.loc[miss, f] = t.loc[miss, "Model_Description"].map(self.maps[f]).fillna("")
        miss = t["Final_Tier"] == ""
        if miss.any():
            guess = t.loc[miss, "Pincode"].map(self.maps["pin_tier"])
            t.loc[miss, "Final_Tier"] = guess.fillna(t.loc[miss, "pin3"].map(self.maps["pin3_tier"])).fillna("")
        t["tier_rank"] = pd.to_numeric(t["Final_Tier"].str[:2], errors="coerce").astype(float)
        return t

    @staticmethod
    def _pairs(t):
        return {"pin_model": combo(t, ["Pincode", "Model_Description"]),
                "pin_prod": combo(t, ["Pincode", "Product_Code"])}

    def fit_lookups(self, t):
        self.maps = {f: _mode_map(t.Model_Description, t[f]) for f in ("Make_Code", "Model_Variant", "Product_Code")}
        self.maps["pin_tier"] = _mode_map(t.Pincode, t.Final_Tier)
        self.maps["pin3_tier"] = _mode_map(t.pin3, t.Final_Tier)
        t = self.repair(t)
        t = t.assign(value=t.Loan_Amount / (t.LTV / 100), tier_prod=combo(t, ["Final_Tier", "Product_Code"]))
        by_model = t.groupby("Model_Description")
        self.look = {
            "model_price": _as_dict(by_model.value.median()),
            "model_price_q25": _as_dict(by_model.value.quantile(0.25)),
            "model_ltv": _as_dict(by_model.LTV.median()),
            "model_loan": _as_dict(by_model.Loan_Amount.median()),
            "variant_price": _as_dict(t.groupby("Model_Variant").value.median()),
            "pin3_ltv": _as_dict(t.groupby("pin3").LTV.median()),
            "pin3_income": _as_dict(t.groupby("pin3").Net_salary.median()),
            "tier_prod_ltv": _as_dict(t.groupby("tier_prod").LTV.median()),
        }
        self.rows = len(t)
        pairs = self._pairs(t)
        self.counts = {k: {str(a): int(b) for a, b in (t[k] if k in t else pairs[k]).value_counts().items()}
                       for k in count_keys}
        known = t[t.Pincode != ""]
        g = known.assign(ltv0=known.LTV.fillna(0), has=known.LTV.notna().astype(float)).groupby("Pincode")
        self.pin_ltv = {"sum": _as_dict(g.ltv0.sum()), "n": _as_dict(g.has.sum())}
        self.codes = {c: {v: i for i, v in enumerate(sorted(set(t[c]) - {""}))} for c in coded_fields}
        return self

    def base(self, t):
        """Numeric features without labels, and the repaired frame."""
        t = self.repair(t)
        L = self.look
        md = t.Model_Description
        value = t.Loan_Amount / (t.LTV / 100)
        x = pd.DataFrame(index=t.index)
        x["age"] = t.Age
        x["loan"] = t.Loan_Amount
        x["ltv"] = t.LTV
        x["income"] = t.Net_salary
        x["value"] = value
        x["down"] = value - t.Loan_Amount
        x["loan_to_income"] = t.Loan_Amount / t.Net_salary
        # a rough monthly payment: 24 months, about 24% on top
        x["emi_to_income"] = (t.Loan_Amount * 1.24 / 24) / t.Net_salary
        x["down_to_income"] = x["down"] / t.Net_salary
        x["income_placeholder"] = ((t.sal_raw > 0) & (t.sal_raw < 1000)).astype(float)
        x["income_zero"] = (t.sal_raw == 0).astype(float)
        x["income_round5k"] = np.where(t.Net_salary.isna(), np.nan, (t.Net_salary % 5000 == 0).astype(float))
        x["income_round1k"] = np.where(t.Net_salary.isna(), np.nan, (t.Net_salary % 1000 == 0).astype(float))
        x["ltv_zero"] = (t.ltv_raw <= 0).astype(float)
        x["ltv_frac"] = np.round((t.LTV * 100) % 100)
        x["ltv_int"] = (np.abs(t.LTV - np.round(t.LTV)) < 1e-9).astype(float)
        x["loan_mod1000"] = t.Loan_Amount % 1000
        x["loan_round"] = (t.Loan_Amount % 500 == 0).astype(float)
        x["age_over60"] = (t.Age > 60).astype(float)
        x["tier_rank"] = t.tier_rank
        # the same application compared with others for this vehicle and area
        x["price_vs_model"] = value / _map(md, L["model_price"])
        x["price_vs_q25"] = value / _map(md, L["model_price_q25"])
        x["price_vs_variant"] = value / _map(t.Model_Variant, L["variant_price"])
        x["model_price"] = _map(md, L["model_price"])
        x["ltv_vs_model"] = t.LTV - _map(md, L["model_ltv"])
        x["loan_vs_model"] = t.Loan_Amount / _map(md, L["model_loan"])
        x["ltv_vs_pin3"] = t.LTV - _map(t.pin3, L["pin3_ltv"])
        x["income_vs_pin3"] = t.Net_salary / _map(t.pin3, L["pin3_income"])
        x["ltv_vs_tierprod"] = t.LTV - _map(combo(t, ["Final_Tier", "Product_Code"]), L["tier_prod_ltv"])
        pairs = self._pairs(t)
        for k in count_keys:
            key = t[k] if k in t else pairs[k]
            x["freq_" + k.lower()] = _map(key, self.counts[k]).fillna(0.0) / self.rows
        n = _map(t.Pincode, self.pin_ltv["n"])
        x["ltv_vs_pin"] = t.LTV - _map(t.Pincode, self.pin_ltv["sum"]) / n.where(n > 0)
        x["pin_num"] = t.pin_num
        for k in ("md_disc", "md_drum", "md_edition", "md_cc"):
            x[k] = t[k]
        for c, table in self.codes.items():
            x["code_" + c.lower()] = _map(t[c], table)
        # the area around the pincode, and whether the stated tier fits it
        area = t[[c for c in t.columns if c.startswith("pl_") and c != "pl_district_code"]]
        fit = pd.DataFrame({"tier_x_urban": t.tier_rank * t.pl_c11_urban_share,
                            "tier_vs_branch_share": t.tier_rank - 7 * t.pl_po_bo_share})
        return pd.concat([x, area, fit], axis=1).astype(float), t

    # label part
    def fit(self, t, y, seed=0):
        t = t.reset_index(drop=True)
        y = np.asarray(y)
        self.fit_lookups(t)
        keys = encoding_keys(self.repair(t))
        self.encodings = encodings(self.m)
        out_of_fold = np.zeros((len(t), len(self.encodings)))
        fold = np.random.default_rng(seed).permutation(len(t)) % self.inner_folds
        for k in range(self.inner_folds):
            fit_rows, enc_rows = fold != k, fold == k
            for j, e in enumerate(self.encodings):
                e.fit(keys[fit_rows], y[fit_rows])
                out_of_fold[enc_rows, j] = e.transform(keys[enc_rows])
        for e in self.encodings:
            e.fit(keys, y)
        self.train_rates = pd.DataFrame(out_of_fold, columns=[e.name for e in self.encodings])
        return self

    def rates(self, fixed):
        keys = encoding_keys(fixed)
        return pd.DataFrame({e.name: e.transform(keys) for e in self.encodings}, index=fixed.index)

    def matrices(self, t, train=False):
        """(lightgbm matrix, catboost frame, repaired rows). train=True only for the rows this
        was fitted on, which then get their out of fold encodings."""
        x, fixed = self.base(t)
        rates = self.train_rates.set_axis(x.index) if train else self.rates(fixed)
        return pd.concat([x, rates], axis=1), self._catboost(x, fixed), fixed

    def catboost_matrix(self, t):
        """(catboost frame, repaired rows). Needs only the lookups, not the encodings."""
        x, fixed = self.base(t)
        return self._catboost(x, fixed), fixed

    @staticmethod
    def _catboost(x, fixed):
        numbers = x[[c for c in x.columns if not c.startswith("code_")]]
        return pd.concat([numbers, fixed[catboost_cats].replace("", "NA").astype(str)], axis=1)

    def to_dict(self):
        return {"m": self.m, "inner_folds": self.inner_folds, "maps": self.maps, "look": self.look,
                "rows": self.rows, "counts": self.counts, "pin_ltv": self.pin_ltv, "codes": self.codes,
                "encodings": [e.to_dict() for e in self.encodings]}

    @classmethod
    def from_dict(cls, d):
        f = cls(d["m"], d["inner_folds"])
        f.maps, f.look, f.rows, f.counts = d["maps"], d["look"], d["rows"], d["counts"]
        f.pin_ltv, f.codes = d["pin_ltv"], d["codes"]
        f.encodings = [Encoding.from_dict(e) for e in d["encodings"]]
        return f


# the spline logistic regression
spline_columns = ["age", "log_loan", "ltv", "log_sal", "log_loan_to_sal", "log_price", "pin_num",
                  "logcnt_pin6", "logcnt_pin4", "logcnt_model"]
flag_columns = ["age_na", "sal_placeholder", "ltv_round", "loan_round1000", "past_loans"]
category_columns = {"qual": "Qualifications", "emp": "Employment_Type", "prod": "Product_Code",
                    "res": "Resident_Type", "tier": "Final_Tier", "make": "Make_Code",
                    "model": "Model_Description", "variant": "Model_Variant",
                    "pin2": "pin2", "pin3": "pin3", "pin4": "pin4", "pin6": "Pincode",
                    "cell300": "cell300", "district": "district"}
# levels seen fewer times than this in training are pooled as RARE, so are unseen ones
min_count = {"pin3": 20, "pin4": 20, "pin6": 15, "model": 10, "cell300": 20, "district": 20}


class LinearFeatures:
    """Inputs of the spline logistic regression: numbers with blanks filled by training medians,
    flags, and categories with rare levels pooled. Fitted without labels.

    Of the area facts only the cell and the census district go in, as categories. The census
    numbers themselves made this model slightly worse in cross validation (the trees use them)."""

    def fit(self, t, fixed):
        raw = self._raw(t, fixed)
        self.counts = {c: {str(a): int(b) for a, b in fixed[f].value_counts().items()}
                       for c, f in (("pin6", "Pincode"), ("pin4", "pin4"), ("model", "Model_Description"))}
        self.medians = {c: float(raw[c].median()) for c in ("age", "log_loan", "ltv", "log_sal", "pin_num")}
        self.levels = {}
        for c, f in category_columns.items():
            s = fixed[f].replace("", "NA")
            vc = s.value_counts()
            self.levels[c] = sorted(vc.index[vc >= min_count.get(c, 5)])
        return self

    @staticmethod
    def _raw(t, fixed):
        r = pd.DataFrame(index=t.index)
        r["age"] = t.Age
        r["log_loan"] = np.log(t.Loan_Amount)
        r["ltv"] = t.ltv_raw
        sal = t.sal_raw.fillna(0)
        r["sal"] = sal
        r["log_sal"] = np.log(sal.where(sal >= 1000))
        r["pin_num"] = t.pin_num / 1e5
        return r

    def transform(self, t, fixed):
        r = self._raw(t, fixed)
        out = pd.DataFrame(index=t.index)
        out["age_na"] = r.age.isna().astype(float)
        out["ltv_round"] = (np.abs(r.ltv - np.round(r.ltv)) < 1e-9).astype(float)
        out["loan_round1000"] = (t.Loan_Amount % 1000 == 0).astype(float)
        for c in ("age", "log_loan", "ltv", "log_sal", "pin_num"):
            r[c] = r[c].fillna(self.medians[c])
        out["age"] = r.age
        out["log_loan"] = r.log_loan
        out["ltv"] = r.ltv
        out["sal_placeholder"] = (r.sal < 1000).astype(float)
        out["log_sal"] = r.log_sal
        out["log_loan_to_sal"] = r.log_loan - r.log_sal
        # implied on-road price, the loan itself when the ltv is unusable
        loan = np.exp(r.log_loan)
        ltv = r.ltv.where(r.ltv > 1)
        out["log_price"] = np.log((loan / (ltv / 100)).fillna(loan))
        out["pin_num"] = r.pin_num
        out["past_loans"] = (fixed.PAST_LOANS_ACTIVE == "PAST_LOANS_ACTIVE").astype(float)
        for c, f in (("pin6", "Pincode"), ("pin4", "pin4"), ("model", "Model_Description")):
            out["logcnt_" + c] = np.log1p(_map(fixed[f], self.counts[c]).fillna(0.0))
        for c, f in category_columns.items():
            s = fixed[f].replace("", "NA")
            out["c_" + c] = s.where(s.isin(self.levels[c]), "RARE")
        return out

    def to_dict(self):
        return {"counts": self.counts, "medians": self.medians, "levels": self.levels}

    @classmethod
    def from_dict(cls, d):
        f = cls()
        f.counts, f.medians, f.levels = d["counts"], d["medians"], d["levels"]
        return f


def write_json_gz(path, obj):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))


def read_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
