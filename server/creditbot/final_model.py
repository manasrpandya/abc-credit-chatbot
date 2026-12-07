"""The localhost model: P(DECLINED) from a stack of two models.

1. trees: the mean of 5 LightGBM models and the mean of 5 CatBoost models, averaged 50/50 on
   the logit scale
2. linear: a logistic regression on splines of the numbers and one-hot categories

Both parts also use public facts about the applicant's pincode area (places.py, a small table
shipped in data/). A small logistic regression on the two logits gives the final probability.
Trained by pipeline/train_final.py, saved in model_local/. It plugs into Scorer as the full model, since
anything with batch_probability(rows) and a threshold works there (see scorer.py).

LightGBM is walked with our own tree code (trees.py), so serving needs catboost, pandas and
scipy but not lightgbm, which wants openmp installed separately on a mac.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import final_features as ff
from . import trees as tr

here = Path(__file__).resolve().parent
default_folder = here / "model_local"


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


class SplineLogistic:
    """Logistic regression over cubic b-splines (flat outside the training range), one-hot
    categories and standardised flags, saved as plain numbers by pipeline/train_final.py."""

    def __init__(self, d):
        from scipy.interpolate import BSpline
        k = d["degree"]
        self.splines = []
        for s in d["splines"]:
            knots = np.asarray(s["knots"], dtype=float)
            basis = BSpline(knots, np.eye(len(knots) - k - 1), k, extrapolate=False)
            self.splines.append((s["column"], basis, knots[k], knots[-k - 1], np.asarray(s["coef"])))
        self.categories = d["categories"]
        self.flags = d["flags"]
        self.intercept = d["intercept"]

    def raw(self, x):
        z = np.full(len(x), self.intercept)
        for column, basis, low, high, coef in self.splines:
            z += basis(np.clip(x[column].to_numpy(dtype=float), low, high)) @ coef
        for column, coef in self.categories.items():
            # a level the model never saw adds nothing
            z += x[column].map(coef).fillna(0.0).to_numpy(dtype=float)
        f = self.flags
        values = (x[f["columns"]].to_numpy(dtype=float) - np.asarray(f["mean"])) / np.asarray(f["scale"])
        return z + values @ np.asarray(f["coef"])


class FinalModel:
    kind = "LightGBM, CatBoost and spline logistic, stacked"

    def __init__(self, folder=default_folder):
        from catboost import CatBoostClassifier
        folder = Path(folder)
        with open(folder / "meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.threshold = self.meta["threshold"]
        self.version = self.meta["version"]
        self.tree_features = ff.TreeFeatures.from_dict(ff.read_json_gz(folder / "tree_features.json.gz"))
        linear = ff.read_json_gz(folder / "linear.json.gz")
        self.linear_features = ff.LinearFeatures.from_dict(linear["features"])
        self.linear = SplineLogistic(linear["model"])
        self.lightgbm = [tr.Forest(tr.load_trees(folder / name)) for name in self.meta["lightgbm_files"]]
        self.catboost = []
        for name in self.meta["catboost_files"]:
            m = CatBoostClassifier()
            m.load_model(str(folder / name))
            self.catboost.append(m)

    @staticmethod
    def frame(rows):
        """rows: dict of file column -> list of raw values, as in the csv. Other keys are ignored."""
        n = len(next(iter(rows.values()))) if rows else 1
        return pd.DataFrame({f: list(rows[f]) if f in rows else [""] * n for f in ff.input_fields})

    def parts(self, rows):
        """Each part's probability and the final one, useful for checking."""
        t = ff.clean(self.frame(rows))
        lgb_x, cat_x, fixed = self.tree_features.matrices(t)
        x = lgb_x[self.meta["lightgbm_columns"]].to_numpy(dtype=float)
        p_lgb = np.mean([sigmoid(forest.raw_scores(x)) for forest in self.lightgbm], axis=0)
        frame = cat_x[self.meta["catboost_columns"]]
        p_cat = np.mean([m.predict_proba(frame)[:, 1] for m in self.catboost], axis=0)
        p_trees = sigmoid((logit(p_lgb) + logit(p_cat)) / 2)
        p_linear = sigmoid(self.linear.raw(self.linear_features.transform(t, fixed)))
        s = self.meta["stack"]
        z = s["intercept"] + s["trees"] * logit(p_trees) + s["linear"] * logit(p_linear)
        return {"lightgbm": p_lgb, "catboost": p_cat, "trees": p_trees, "linear": p_linear, "p": sigmoid(z)}

    def batch_probability(self, rows):
        return self.parts(rows)["p"]


_loaded = {}


def available(folder=default_folder):
    folder = Path(folder)
    return (folder / "meta.json").exists() and (folder / "tree_features.json.gz").exists()


def load(folder=default_folder):
    key = str(folder)
    if key not in _loaded:
        _loaded[key] = FinalModel(folder)
    return _loaded[key]
