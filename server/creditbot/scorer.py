"""Turns a filled application into a probability, a decision and its reasons."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import features as fx
from . import trees as tr

here = Path(__file__).resolve().parent

# which answer each model feature really comes from, used to group shap values
feature_group = {
    "age": "age", "age_over_policy": "age",
    "ltv": "financing", "ltv_vs_model": "financing", "ltv_vs_area": "financing",
    "down_payment": "financing", "loan_amount": "financing", "loan_vs_model": "financing",
    "vehicle_value": "price", "price_vs_model": "price", "price_share_area": "location",
    "monthly_income": "income", "loan_to_income": "income", "income_vs_area": "income",
    "zero_income": "income", "income_placeholder": "income", "income_round_5k": "income",
    "area_size": "location", "tier_rank": "location", "rate_final_tier": "location",
    "rate_pin2": "location", "rate_pin3": "location", "code_final_tier": "location",
    "rate_model": "vehicle", "rate_make": "vehicle", "rate_variant": "vehicle",
    "rate_product_code": "vehicle", "code_product_code": "vehicle", "code_make_code": "vehicle",
    "code_model_variant": "vehicle",
    "code_employment_type": "employment", "rate_employment_type": "employment",
    "code_past_loans_active": "active_loans",
    "code_qualifications": "education", "rate_qualifications": "education",
    "code_resident_type": "residence", "rate_resident_type": "residence",
    "code_gender": "gender", "rate_gender": "gender", "ltv_was_zero": "financing",
}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plugin(spec):
    """"package.module:name" -> that object. See Scorer.full_model."""
    import importlib
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name or "model")


class Scorer:
    """P(DECLINED) for applications with any set of answers.

    Every answer known: the full model. That's the exported lightgbm on the hosted site, and on
    localhost the stacked model in final_model.py. Some answers missing: the partial model,
    fitted with answers hidden at random, see pipeline/partial.py.

    Another full model can be plugged in without touching the rest: any object with
    batch_probability(rows) -> numpy array and a threshold, named in the CREDITBOT_FULL_MODEL
    environment variable as "package.module:name". rows is a dict of file column -> list of raw
    values, blanks allowed, the same as the csv layout.
    """

    def __init__(self, folder=None, full_model=None, policy_folder=None):
        folder = folder or here / "model"
        self.trees = tr.load_trees(folder / "trees.json")
        self.forest = tr.Forest(self.trees)
        self.look = _read(folder / "lookups.json")
        self.rates = _read(folder / "rates.json")
        self.meta = _read(folder / "meta.json")
        self.partial_trees = self.partial = self.policy = None
        if (folder / "partial_trees.json").exists() and (folder / "policy.json").exists():
            from .policy import Policy
            self.partial_trees = tr.load_trees(folder / "partial_trees.json")
            self.partial = tr.Forest(self.partial_trees)
            policy = _read(folder / "policy.json")
            self.partial_cal = policy["partial_calibration"]
            # a full model can come with its own policy, fitted against its decisions
            if policy_folder is not None and (policy_folder / "policy.json").exists():
                policy = {**policy, **_read(policy_folder / "policy.json")}
            self.policy = Policy.from_dict(policy)
        self.full_model = full_model
        self.threshold = full_model.threshold if full_model else self.meta["threshold"]
        # partial answers are decided at the cut-off the policy was fitted with
        self.partial_threshold = self.policy.cut if self.policy else self.threshold
        self.cal = self.meta["calibration"]
        self.version = getattr(full_model, "version", self.meta["version"])
        self.kind = getattr(full_model, "kind", "plugged in") if full_model else self.meta["kind"]
        self.width = len(self.meta["feature_names"])

    def prepare(self, rows):
        t = fx.blank_out(fx.tidy(rows), self.meta["dropped_fields"])
        return t, fx.score_matrix(t, self.look, self.rates)

    def _calibrate(self, raw, cal=None):
        cal = cal or self.cal
        return 1 / (1 + np.exp(-(cal["a"] * raw + cal["b"])))

    def batch_scores(self, rows):
        """(probabilities, cut-off used for each row, which rows had every answer)."""
        t, x = self.prepare(rows)
        complete = fx.known_questions(t).all(axis=1)
        if self.partial is None:
            complete[:] = True
        p = np.zeros(len(x))
        cut = np.where(complete, self.threshold, self.partial_threshold)
        if complete.any():
            idx = np.where(complete)[0]
            if self.full_model is not None:
                p[idx] = self.full_model.batch_probability({k: [v[i] for i in idx] for k, v in rows.items()})
            else:
                p[idx] = self._calibrate(self.forest.raw_scores(x[idx]))
        if not complete.all():
            idx = np.where(~complete)[0]
            p[idx] = self._calibrate(self.partial.raw_scores(x[idx]), self.partial_cal)
        return p, cut, complete

    def batch_probability(self, rows):
        return self.batch_scores(rows)[0]

    @staticmethod
    def _one(application):
        # an application with no answers at all is still one row
        return {k: [v] for k, v in application.items()} or {"Model_Description": [""]}

    def probability(self, application):
        return float(self.batch_probability(self._one(application))[0])

    def known(self, application):
        """Which questions this application answers, as the model sees it."""
        return fx.known_questions(fx.tidy(self._one(application)))[0]

    def explain(self, application):
        """Shap values grouped by the answer they came from, largest pull first. Uses the partial
        model's trees when answers are missing, and leaves out answers nobody gave."""
        t, x = self.prepare(self._one(application))
        known = dict(zip(fx.questions, fx.known_questions(t)[0]))
        complete = all(known.values()) or self.partial is None
        phi = tr.contributions(self.trees if complete else self.partial_trees, x[0].tolist(), self.width)
        given = {"age": known["age"], "financing": known["down_payment"], "price": known["on_road_price"],
                 "income": known["income"], "location": known["pincode"], "vehicle": known["vehicle"],
                 "employment": known["employment"], "active_loans": known["active_loans"]}
        groups = {}
        for name, value in zip(self.meta["feature_names"], phi):
            g = feature_group.get(name)
            if g and given.get(g, True):
                groups[g] = groups.get(g, 0.0) + value
        ranked = sorted(groups.items(), key=lambda kv: -abs(kv[1]))
        return [{"factor": g, "effect": round(v, 4)} for g, v in ranked if abs(v) >= 0.005]

    def what_if_down_payment(self, application, price):
        """Smallest extra down payment that would flip a decline, by re-scoring the model.
        All the steps are scored in one go."""
        if price <= 0 or application.get("Loan_Amount") in (None, ""):
            return None
        loan = float(application["Loan_Amount"])
        steps = np.arange(math.floor(float(application["LTV"])) - 1, 20.0, -1.0)
        if not len(steps):
            return None
        new_loans = np.round(price * steps / 100)
        rows = {k: [v] * len(steps) for k, v in application.items()}
        rows["Loan_Amount"] = new_loans.tolist()
        rows["LTV"] = np.round(steps, 2).tolist()
        p, cut, _ = self.batch_scores(rows)
        ok = np.where(p < cut)[0]
        if not len(ok):
            return None
        i = ok[0]
        return {"extra_down_payment": int(round((loan - new_loans[i]) / 500.0) * 500),
                "new_loan": int(new_loans[i]), "new_ltv": round(float(steps[i]), 1)}

    def slider_probability(self, application, price, down):
        """(probability, cut-off) with another down payment, for the what-if slider.

        The stacked localhost model isn't forced to be monotone, so its score can tick up a
        little when the down payment rises. The slider shouldn't show that: going up from the
        applicant's own down payment it keeps the lowest score seen on the way, and going down the
        highest, checked on whole ltv points. At their own down payment it's exactly the real
        decision. The hosted lightgbm is monotone already, so there this changes next to nothing."""
        rows = {k: [v] for k, v in application.items()}
        if price <= 0 or application.get("Loan_Amount") in (None, ""):
            p, cut, _ = self.batch_scores({**rows, "Loan_Amount": [price - down],
                                           "LTV": [round((price - down) / price * 100, 2)]})
            return float(p[0]), float(cut[0])
        own = float(application["LTV"])
        target = (price - down) / price * 100
        # whole ltv points between the two, so a further position always covers a nearer one
        if target < own:
            between = np.arange(math.ceil(target), own, 1.0)
        else:
            between = np.arange(math.floor(own) + 1, math.floor(target) + 1, 1.0)
        ltvs = np.append([own], between)
        n = len(ltvs)
        rows = {k: v * n for k, v in rows.items()}
        rows["LTV"] = np.round(ltvs, 2).tolist()
        rows["Loan_Amount"] = np.round(price * ltvs / 100).tolist()
        p, cut, _ = self.batch_scores(rows)
        return float(p.min() if target < own else p.max()), float(cut[-1])

    def decide(self, application):
        start = time.perf_counter()
        p, cut, complete = self.batch_scores(self._one(application))
        p, cut = float(p[0]), float(cut[0])
        decision = "declined" if p >= cut else "approved"
        ms = (time.perf_counter() - start) * 1000
        return {"probability": round(p, 5), "threshold": cut, "decision": decision,
                "scoring_ms": round(ms, 2), "model_version": self.version,
                "model_kind": self.kind if complete[0] else "lightgbm, partial answers",
                "all_answers": bool(complete[0])}


_cache = {}


def load_scorer(kind="hosted"):
    """"hosted": the exported lightgbm. "local": the V3 + Autoencoder stack in model_v3/ (if
    present), else model_local/, else the hosted model."""
    if kind not in _cache:
        spec = os.environ.get("CREDITBOT_FULL_MODEL")
        full, policy_folder = (_plugin(spec) if spec else None), None
        if kind in ("local", "v3") and not spec:
            from . import v3_model
            if v3_model.available():
                full, policy_folder = v3_model.load(), v3_model.default_folder
            elif kind == "local":
                from . import final_model
                if final_model.available():
                    full, policy_folder = final_model.load(), final_model.default_folder
                else:
                    print("model_local/ is missing, so using the hosted model. See pipeline/train_final.py.")
        _cache[kind] = Scorer(full_model=full, policy_folder=policy_folder)
    return _cache[kind]
