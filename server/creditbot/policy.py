"""Which question to ask next, and when to stop asking.

Works with any scorer that gives a probability of decline for a partly filled application. A
small tree model (fitted in pipeline/partial.py) estimates how likely the decision on the answers
so far is to differ from the decision we'd reach with every answer: right now, and after each
question we could ask next. We ask the question that cuts that risk the most per question, and
stop once the risk is below max_risk.
"""
import json
import math

import numpy as np

from . import features as fx
from . import trees as tr

questions = fx.questions
# the price and the down payment say little apart, so they're also weighed as a pair
pairs = {"price_and_down_payment": ["on_road_price", "down_payment"]}
action_names = questions + list(pairs)

default_max_risk = 0.01
# asked whatever the model thinks: under 18s can't apply
always_ask = ["age"]


def policy_row(p, known, action, cut):
    """Inputs of the policy model: distance from the cut-off on the logit scale, which answers
    the model knows, and the question being weighed (none for the risk right now)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)) - math.log(cut / (1 - cut))
    chosen = np.zeros((len(z), len(action_names)))
    if action:
        chosen[:, action_names.index(action)] = 1.0
    return np.column_stack([z, np.asarray(known, dtype=float), chosen])


class Policy:
    def __init__(self, trees, cut, max_risk=default_max_risk, always=None, fixed_order=None):
        self.trees = trees
        self.forest = tr.Forest(trees)
        self.cut = cut
        self.max_risk = max_risk
        self.always = list(always_ask if always is None else always)
        self.fixed_order = fixed_order

    @classmethod
    def from_dict(cls, d):
        return cls(d["trees"], d["cut"], d.get("max_risk", default_max_risk), d.get("always_ask"),
                   d.get("fixed_order"))

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return {"trees": self.trees, "cut": self.cut, "max_risk": self.max_risk,
                "always_ask": self.always, "fixed_order": self.fixed_order}

    @staticmethod
    def action_questions(name):
        return pairs.get(name, [name] if name else [])

    @staticmethod
    def allowed_mask(name, asked):
        """Rows where this question (or pair) can be asked: not answered yet, and whatever it
        needs is already answered or comes with it."""
        asked = np.asarray(asked, dtype=bool)
        group = Policy.action_questions(name)
        ok = np.ones(len(asked), dtype=bool)
        for q in group:
            ok &= ~asked[:, questions.index(q)]
            before = fx.needs.get(q)
            if before and before not in group:
                ok &= asked[:, questions.index(before)]
        return ok

    def risk(self, p, known, action=""):
        return 1 / (1 + np.exp(-self.forest.raw_scores(policy_row(p, known, action, self.cut))))

    def plan_many(self, p, known, asked=None, max_risk=None, required=None):
        """For each row the risk now and the next question, "" once it's time to decide.
        known: answers the scorer has. asked: questions already answered in the chat, usually
        the same, but a vehicle outside our list is answered without the model knowing it."""
        known = np.asarray(known, dtype=bool)
        asked = known if asked is None else np.asarray(asked, dtype=bool)
        max_risk = self.max_risk if max_risk is None else max_risk
        required = self.always if required is None else required
        n = len(known)
        now = self.risk(p, known)
        now[asked.all(axis=1)] = 0.0

        best = np.full(n, -np.inf)
        pick = np.full(n, "", dtype=object)
        if self.fixed_order:
            for q in reversed(self.fixed_order):
                ok = self.allowed_mask(q, asked)
                pick[ok] = q
                best[ok] = 0.0
        else:
            for name in action_names:
                ok = self.allowed_mask(name, asked)
                if not ok.any():
                    continue
                group = self.action_questions(name)
                gain = np.full(n, -np.inf)
                gain[ok] = (now[ok] - self.risk(p[ok], known[ok], name)) / len(group)
                better = gain > best
                best[better] = gain[better]
                pick[better] = group[0]

        missing = np.full(n, "", dtype=object)
        for q in reversed(required):
            missing[~asked[:, questions.index(q)]] = q
        settled = now < max_risk
        nxt = np.where(settled, missing, pick)
        stuck = best == -np.inf  # nothing left that can be asked
        nxt[stuck] = missing[stuck]
        return {"risk": now, "next": nxt}

    def plan(self, p, known, asked=None, max_risk=None):
        """One application: (next question or None, risk that the decision would still change)."""
        out = self.plan_many(np.array([p]), np.array([known]), None if asked is None else np.array([asked]),
                             max_risk=max_risk)
        return out["next"][0] or None, float(out["risk"][0])
