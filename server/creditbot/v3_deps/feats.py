"""Feature building for the GBDT lab.

clean(df)                  raw string frame -> tidy frame (works on any csv in the training layout,
                           missing columns / blanks / junk become NaN or "")
Builder(cfg).fit(tr, ytr)  learns label-free lookups and label-based target encodings on training rows
  .train_matrix()          features for the training rows (target encodings computed out-of-fold inside)
  .transform(te)           features for any other rows (encodings fit on all training rows)

Nothing here uses ID or Gender.
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

TEXT = ["Qualifications", "Employment_Type", "Pincode", "Product_Code", "Resident_Type",
        "Final_Tier", "Make_Code", "Model_Description", "Model_Variant", "PAST_LOANS_ACTIVE"]
NUM = ["Age", "Loan_Amount", "LTV", "Net_salary"]


def _fix_text(s):
    s = s.fillna("").astype(str)
    s = s.str.replace("â€“", "-", regex=False).str.replace("–", "-", regex=False).str.replace("—", "-", regex=False)
    return s.str.replace(r"\s+", " ", regex=True).str.strip().str.upper()


def clean(raw):
    raw = raw.copy()
    out = pd.DataFrame(index=range(len(raw)))
    raw = raw.reset_index(drop=True)
    for f in TEXT:
        out[f] = _fix_text(raw[f]) if f in raw else ""
    for f in NUM:
        if f in raw:
            out[f] = pd.to_numeric(raw[f].astype(str).str.replace(",", "").str.strip(), errors="coerce")
        else:
            out[f] = np.nan
    out["Model_Variant"] = out["Model_Variant"].str.replace(r"(\d+)\s*CC", r"\1 CC", regex=True)
    pin = out["Pincode"].str.replace(r"\.0$", "", regex=True)
    good = pin.str.fullmatch(r"\d{6}")
    out["Pincode"] = pin.where(good, "")
    for k in (2, 3, 4, 5):
        out[f"pin{k}"] = out["Pincode"].str[:k]
    out["pin_num"] = pd.to_numeric(out["Pincode"], errors="coerce")
    out["ltv_raw"] = out["LTV"]
    out.loc[~(out["LTV"] > 0), "LTV"] = np.nan
    out.loc[out["LTV"] > 150, "LTV"] = np.nan
    out["sal_raw"] = out["Net_salary"]
    out.loc[(out["Net_salary"] < 1000) | ~np.isfinite(out["Net_salary"]), "Net_salary"] = np.nan
    out.loc[(out["Age"] < 15) | (out["Age"] > 100), "Age"] = np.nan
    out.loc[~(out["Loan_Amount"] > 0), "Loan_Amount"] = np.nan
    # first two digits of tier is its rank
    out["tier_rank"] = pd.to_numeric(out["Final_Tier"].str[:2], errors="coerce")
    # model description tokens
    md = out["Model_Description"]
    out["md_disc"] = md.str.contains("DISC").astype(float)
    out["md_drum"] = md.str.contains("DRUM").astype(float)
    out["md_edition"] = md.str.contains("EDITION|SPECIAL|SE |SMARTXONNECT|SXC|CONNECT", regex=True).astype(float)
    cc = md.str.extract(r"(\d{3})")[0]
    out["md_cc"] = pd.to_numeric(cc, errors="coerce")
    return out


def _mode_map(keys, vals):
    d = pd.DataFrame({"k": keys, "v": vals})
    d = d[(d.k != "") & (d.v != "")]
    if not len(d):
        return {}
    return d.groupby("k").v.agg(lambda s: s.value_counts().index[0]).to_dict()


def repair(t, maps):
    t = t.copy()
    for f, key in (("Make_Code", "Model_Description"), ("Model_Variant", "Model_Description"),
                   ("Product_Code", "Model_Description")):
        miss = t[f] == ""
        if miss.any():
            t.loc[miss, f] = t.loc[miss, key].map(maps[f]).fillna("")
    miss = t["Final_Tier"] == ""
    if miss.any():
        guess = t.loc[miss, "Pincode"].map(maps["pin_tier"])
        guess = guess.fillna(t.loc[miss, "pin3"].map(maps["pin3_tier"])).fillna("")
        t.loc[miss, "Final_Tier"] = guess
        t["tier_rank"] = pd.to_numeric(t["Final_Tier"].str[:2], errors="coerce")
    return t


# ---------- target encoding ----------

def _te_table(keys, y, prior, m):
    """prior: array of prior rates per row (parent level), returns dict key->rate."""
    d = pd.DataFrame({"k": keys, "y": y, "p": prior})
    g = d.groupby("k").agg(n=("y", "size"), s=("y", "sum"), p=("p", "mean"))
    g = g[g.index != ""]
    return ((g.s + m * g.p) / (g.n + m)).to_dict(), g.n.to_dict()


class TE:
    """Hierarchical smoothed target encoding on integer-coded keys (-1 = blank/unseen).
    levels: key columns from coarse to fine; each level shrinks to its parent level's encoding."""

    def __init__(self, levels, m=20.0, name=None):
        self.levels, self.m = levels, m
        self.name = name or "te_" + levels[-1]

    def fit(self, keys, y):
        y = np.asarray(y, float)
        self.base = float(np.mean(y))
        self.tables = []
        prior = np.full(len(y), self.base)
        for lv in self.levels:
            c = keys[lv]
            ok = c >= 0
            K = int(c.max()) + 1 if ok.any() else 0
            n = np.bincount(c[ok], minlength=K).astype(float)
            sy = np.bincount(c[ok], weights=y[ok], minlength=K)
            sp = np.bincount(c[ok], weights=prior[ok], minlength=K)
            with np.errstate(invalid="ignore", divide="ignore"):
                rate = (sy + self.m * sp / np.maximum(n, 1)) / (n + self.m)
            rate[n == 0] = np.nan
            self.tables.append(rate)
            prior = self._apply(c, rate, prior)
        return self

    @staticmethod
    def _apply(c, rate, cur):
        v = np.full(len(c), np.nan)
        ok = (c >= 0) & (c < len(rate))
        v[ok] = rate[c[ok]]
        return np.where(np.isnan(v), cur, v)

    def transform(self, keys):
        cur = np.full(len(keys[self.levels[0]]), self.base)
        for lv, tab in zip(self.levels, self.tables):
            cur = self._apply(keys[lv], tab, cur)
        return cur


class NbrTE:
    """Decline rate of pincodes numerically within +-d of this one (own pincode excluded)."""

    def __init__(self, d, m=20.0):
        self.d, self.m, self.name = d, m, f"nbr_{d}"

    def fit(self, keys, y):
        pn = keys["pin_num"]
        ok = ~np.isnan(pn)
        g = pd.DataFrame({"p": pn[ok], "y": y[ok]}).groupby("p").y.agg(["sum", "size"])
        self.p = g.index.to_numpy()
        self.cs = np.concatenate([[0], np.cumsum(g["sum"].to_numpy())])
        self.cn = np.concatenate([[0], np.cumsum(g["size"].to_numpy())])
        self.own = g
        self.base = float(np.mean(y))
        return self

    def transform(self, keys):
        pn = keys["pin_num"]
        out = np.full(len(pn), np.nan)
        ok = ~np.isnan(pn)
        q = pn[ok]
        lo = np.searchsorted(self.p, q - self.d, "left")
        hi = np.searchsorted(self.p, q + self.d, "right")
        S = self.cs[hi] - self.cs[lo]
        N = self.cn[hi] - self.cn[lo]
        i = np.searchsorted(self.p, q)
        i2 = np.minimum(i, len(self.p) - 1)
        self_hit = self.p[i2] == q
        S = S - np.where(self_hit, self.cs[i2 + 1] - self.cs[i2], 0)
        N = N - np.where(self_hit, self.cn[i2 + 1] - self.cn[i2], 0)
        out[ok] = (S + self.m * self.base) / (N + self.m)
        return out


def combo(t, cols):
    out = t[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + "|" + t[c].astype(str)
    blank = (t[cols] == "").any(axis=1)
    return out.where(~blank, "")


DEFAULT = dict(
    te_m=20.0, inner_folds=5, te=True, te_pin_levels=(2, 3, 4, 5, 6), te_combos=True,
    nbr=(), extra_combos=False, dealer=False, loo=False, counts=True, lookups=True, codes=True, pin_num=True, tokens=True, seed=0,
)


class Builder:
    def __init__(self, **cfg):
        self.cfg = {**DEFAULT, **cfg}

    # label-free lookups
    def _fit_lookups(self, t):
        maps = {f: _mode_map(t.Model_Description, t[f]) for f in ("Make_Code", "Model_Variant", "Product_Code")}
        maps["pin_tier"] = _mode_map(t.Pincode, t.Final_Tier)
        maps["pin3_tier"] = _mode_map(t.pin3, t.Final_Tier)
        self.maps = maps
        t = repair(t, maps)
        value = t.Loan_Amount / (t.LTV / 100)
        t = t.assign(value=value)
        L = {}
        L["model_price"] = t.groupby("Model_Description").value.median().to_dict()
        L["model_price_q25"] = t.groupby("Model_Description").value.quantile(0.25).to_dict()
        L["model_ltv"] = t.groupby("Model_Description").LTV.median().to_dict()
        L["model_loan"] = t.groupby("Model_Description").Loan_Amount.median().to_dict()
        L["variant_price"] = t.groupby("Model_Variant").value.median().to_dict()
        L["pin3_ltv"] = t.groupby("pin3").LTV.median().to_dict()
        L["pin3_income"] = t.groupby("pin3").Net_salary.median().to_dict()
        L["tierprod_ltv"] = t.assign(k=combo(t, ["Final_Tier", "Product_Code"])).groupby("k").LTV.median().to_dict()
        L["price_all"] = float(np.nanmedian(value))
        self.L = L
        self.n = len(t)
        self.cnt = {}
        for k in ["Pincode", "pin3", "pin4", "pin5", "Model_Description", "Model_Variant"]:
            self.cnt[k] = t[k].value_counts().to_dict()
        for k, key in self._pair_keys(t).items():
            self.cnt[k] = key.value_counts().to_dict()
        tp = t[t.Pincode != ""]
        g = tp.assign(l2=tp.LTV ** 2, ln=tp.LTV.notna().astype(float), an=tp.Age.notna().astype(float),
                      la=tp.Loan_Amount.fillna(0), lv=tp.LTV.fillna(0), ag=tp.Age.fillna(0),
                      l2f=(tp.LTV ** 2).fillna(0)).groupby("Pincode")
        self.pin_agg = pd.DataFrame({"n": g.size(), "lsum": g.lv.sum(), "l2": g.l2f.sum(), "ln": g.ln.sum(),
                                     "asum": g.ag.sum(), "an": g.an.sum(), "losum": g.la.sum()})
        self.codes = {c: {v: i for i, v in enumerate(sorted(set(t[c]) - {""}))}
                      for c in ["Qualifications", "Employment_Type", "Resident_Type", "Product_Code",
                                "Make_Code", "Model_Variant", "Model_Description", "PAST_LOANS_ACTIVE"]}

    @staticmethod
    def _pair_keys(t):
        sal = t.sal_raw.fillna(-1).round().astype(int).astype(str)
        ag = t.Age.fillna(-1).round().astype(int).astype(str)
        return {"pin_model": combo(t, ["Pincode", "Model_Description"]),
                "pin_prod": combo(t, ["Pincode", "Product_Code"]),
                "pin_sal": combo(t.assign(s_=sal), ["Pincode", "s_"]),
                "pin_age": combo(t.assign(a_=ag), ["Pincode", "a_"])}

    def _base(self, t, train=False):
        t = repair(t, self.maps)
        c = self.cfg
        so = 1.0 if (train and c["loo"]) else 0.0
        pairs = self._pair_keys(t)
        X = pd.DataFrame(index=t.index)
        X["age"] = t.Age
        X["loan"] = t.Loan_Amount
        X["ltv"] = t.LTV
        X["income"] = t.Net_salary
        value = t.Loan_Amount / (t.LTV / 100)
        X["value"] = value
        X["down"] = value - t.Loan_Amount
        X["loan_to_income"] = t.Loan_Amount / t.Net_salary
        # emi proxy: 24 months at ~ 24% flat-ish
        X["emi_to_income"] = (t.Loan_Amount * 1.24 / 24) / t.Net_salary
        X["down_to_income"] = X["down"] / t.Net_salary
        X["income_placeholder"] = ((t.sal_raw > 0) & (t.sal_raw < 1000)).astype(float)
        X["income_zero"] = (t.sal_raw == 0).astype(float)
        X["income_round5k"] = np.where(t.Net_salary.isna(), np.nan, (t.Net_salary % 5000 == 0).astype(float))
        X["income_round1k"] = np.where(t.Net_salary.isna(), np.nan, (t.Net_salary % 1000 == 0).astype(float))
        X["ltv_zero"] = (t.ltv_raw <= 0).astype(float)
        X["ltv_frac"] = np.round((t.LTV * 100) % 100)
        X["ltv_int"] = (np.abs(t.LTV - np.round(t.LTV)) < 1e-9).astype(float)
        X["loan_mod1000"] = t.Loan_Amount % 1000
        X["loan_round"] = (t.Loan_Amount % 500 == 0).astype(float)
        X["age_over60"] = (t.Age > 60).astype(float)
        X["tier_rank"] = t.tier_rank
        if c["lookups"]:
            L = self.L
            md = t.Model_Description
            X["price_vs_model"] = value / md.map(L["model_price"])
            X["price_vs_q25"] = value / md.map(L["model_price_q25"])
            X["price_vs_variant"] = value / t.Model_Variant.map(L["variant_price"])
            X["model_price"] = md.map(L["model_price"])
            X["ltv_vs_model"] = t.LTV - md.map(L["model_ltv"])
            X["loan_vs_model"] = t.Loan_Amount / md.map(L["model_loan"])
            X["ltv_vs_pin3"] = t.LTV - t.pin3.map(L["pin3_ltv"])
            X["income_vs_pin3"] = t.Net_salary / t.pin3.map(L["pin3_income"])
            X["ltv_vs_tierprod"] = t.LTV - combo(t, ["Final_Tier", "Product_Code"]).map(L["tierprod_ltv"])
        if c["counts"]:
            for k in ["Pincode", "pin3", "pin4", "pin5", "Model_Description", "Model_Variant", "pin_model", "pin_prod"]:
                key = t[k] if k in t else pairs[k]
                X["freq_" + k] = (key.map(self.cnt[k]).fillna(0.0).astype(float) - so) / self.n
        # pincode level stats, leave-one-out on training rows so train and new rows look alike
        A = self.pin_agg.reindex(t.Pincode.where(t.Pincode != "", "__none__"))
        A.index = t.index
        ltv0 = t.LTV.fillna(0)
        has_l = t.LTV.notna().astype(float)
        ln = A.ln - so * has_l
        with np.errstate(invalid="ignore", divide="ignore"):
            pin_ltv_mean = (A.lsum - so * ltv0) / ln.where(ln > 0)
            X["ltv_vs_pin"] = t.LTV - pin_ltv_mean
            if c["dealer"]:
                pn = A.n - so
                pn = pn.where(pn > 0)
                X["pin_n"] = pn
                X["pin_same_sal_share"] = (pairs["pin_sal"].map(self.cnt["pin_sal"]).astype(float) - so) / pn
                X["pin_same_age_share"] = (pairs["pin_age"].map(self.cnt["pin_age"]).astype(float) - so) / pn
                X["pin_same_model_share"] = (pairs["pin_model"].map(self.cnt["pin_model"]).astype(float) - so) / pn
                l2 = A.l2 - so * ltv0 ** 2
                var = l2 / ln.where(ln > 1) - pin_ltv_mean ** 2
                X["pin_ltv_std"] = np.sqrt(np.clip(var, 0, None))
                an = A.an - so * t.Age.notna()
                X["pin_age_mean"] = (A.asum - so * t.Age.fillna(0)) / an.where(an > 0)
                X["pin_loan_mean"] = (A.losum - so * t.Loan_Amount.fillna(0)) / pn
                X["loan_vs_pin"] = t.Loan_Amount / X["pin_loan_mean"]
        if c["pin_num"]:
            X["pin_num"] = t.pin_num
        if c["tokens"]:
            for k in ("md_disc", "md_drum", "md_edition", "md_cc"):
                X[k] = t[k]
        if c["codes"]:
            for k, d in self.codes.items():
                X["code_" + k] = t[k].map(d).astype(float)
        return X, t

    def _te_specs(self):
        c = self.cfg
        pins = ["pin%d" % k if k < 6 else "Pincode" for k in c["te_pin_levels"]]
        specs = [TE(pins[:i + 1], c["te_m"], name="te_" + pins[i]) for i in range(len(pins))]
        specs += [TE(["Make_Code", "Model_Variant", "Model_Description"][:i + 1], c["te_m"],
                     name="te_" + ["make", "variant", "model"][i]) for i in range(3)]
        for f in ["Employment_Type", "Qualifications", "Final_Tier", "Product_Code", "Resident_Type",
                  "PAST_LOANS_ACTIVE"]:
            specs.append(TE([f], c["te_m"], name="te_" + f))
        if c["te_combos"]:
            specs.append(TE(["pin3", "k_pin3_prod"], c["te_m"], name="te_pin3_prod"))
            specs.append(TE(["Pincode", "k_pin_prod"], c["te_m"], name="te_pin_prod"))
            specs.append(TE(["Product_Code", "k_prod_emp"], c["te_m"], name="te_prod_emp"))
            specs.append(TE(["Final_Tier", "k_tier_prod"], c["te_m"], name="te_tier_prod"))
            specs.append(TE(["pin3", "k_pin3_ltvb"], c["te_m"], name="te_pin3_ltvb"))
            specs.append(TE(["Model_Description", "k_model_ltvb"], c["te_m"], name="te_model_ltvb"))
            specs.append(TE(["pin3", "k_pin3_model"], c["te_m"], name="te_pin3_model"))
        if c["extra_combos"]:
            specs.append(TE(["Employment_Type", "k_emp_loans"], c["te_m"], name="te_emp_loans"))
            specs.append(TE(["pin3", "k_pin3_emp"], c["te_m"], name="te_pin3_emp"))
            specs.append(TE(["Final_Tier", "k_tier_ltvb"], c["te_m"], name="te_tier_ltvb"))
            specs.append(TE(["Pincode", "k_pin_ltvb"], c["te_m"], name="te_pin_ltvb"))
            specs.append(TE(["Qualifications", "k_qual_age"], c["te_m"], name="te_qual_age"))
        for d in c["nbr"]:
            specs.append(NbrTE(d, c["te_m"]))
        return specs

    @staticmethod
    def _keys(t):
        k = t.copy()
        ltvb = pd.cut(t.LTV, [0, 70, 80, 85, 90, 200], labels=False).astype("Int64").astype(str).replace("<NA>", "").fillna("")
        k["ltvb"] = ltvb
        k["k_pin3_prod"] = combo(t, ["pin3", "Product_Code"])
        k["k_pin_prod"] = combo(t, ["Pincode", "Product_Code"])
        k["k_prod_emp"] = combo(t, ["Product_Code", "Employment_Type"])
        k["k_tier_prod"] = combo(t, ["Final_Tier", "Product_Code"])
        k["k_pin3_ltvb"] = combo(k, ["pin3", "ltvb"])
        k["k_model_ltvb"] = combo(k, ["Model_Description", "ltvb"])
        k["k_pin3_model"] = combo(t, ["pin3", "Model_Description"])
        k["k_emp_loans"] = combo(t, ["Employment_Type", "PAST_LOANS_ACTIVE"])
        k["k_pin3_emp"] = combo(t, ["pin3", "Employment_Type"])
        k["k_tier_ltvb"] = combo(k, ["Final_Tier", "ltvb"])
        k["k_pin_ltvb"] = combo(k, ["Pincode", "ltvb"])
        k["ageb"] = pd.cut(t.Age, [0, 21, 25, 30, 40, 50, 60, 200], labels=False).astype("Int64").astype(str).replace("<NA>", "").fillna("")
        k["k_qual_age"] = combo(k, ["Qualifications", "ageb"])
        return k

    def fit(self, tr, ytr):
        self._fit_lookups(tr)
        self.Xtr, ttr = self._base(tr, train=True)
        if self.cfg["te"]:
            kdf = self._keys(ttr)
            specs = self._te_specs()
            need = sorted({lv for s in specs if isinstance(s, TE) for lv in s.levels})
            self.vocab = {c: pd.Index(sorted(set(kdf[c].fillna("").astype(str)) - {""})) for c in need}
            keys = self._codes(kdf)
            oof = np.zeros((len(tr), len(specs)))
            kf = KFold(self.cfg["inner_folds"], shuffle=True, random_state=self.cfg["seed"])
            for a, b in kf.split(tr):
                ka = {c: v[a] for c, v in keys.items()}
                kb = {c: v[b] for c, v in keys.items()}
                for j, s in enumerate(specs):
                    oof[b, j] = s.fit(ka, ytr[a]).transform(kb)
            self.specs = [s.fit(keys, ytr) for s in specs]
            for j, s in enumerate(self.specs):
                self.Xtr[s.name] = oof[:, j]
        return self

    def _codes(self, kdf):
        out = {c: v.get_indexer(kdf[c].fillna("").astype(str)) for c, v in self.vocab.items()}
        out["pin_num"] = kdf["pin_num"].to_numpy(dtype=float)
        return out

    def train_matrix(self):
        return self.Xtr

    def transform(self, te):
        X, t = self._base(te)
        if self.cfg["te"]:
            keys = self._codes(self._keys(t))
            for s in self.specs:
                X[s.name] = s.transform(keys)
        return X

    def cat_frame(self, t, cats=None):
        """Raw categoricals for CatBoost (strings, blanks -> 'NA')."""
        t = repair(t, self.maps)
        cats = cats or CAT_COLS
        return t[cats].replace("", "NA").astype(str)


CAT_COLS = ["Qualifications", "Employment_Type", "Resident_Type", "Final_Tier", "Product_Code",
            "Make_Code", "Model_Variant", "Model_Description", "PAST_LOANS_ACTIVE",
            "pin2", "pin3", "pin4", "Pincode"]
