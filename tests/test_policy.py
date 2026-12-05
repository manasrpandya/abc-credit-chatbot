"""Scoring with answers missing, and the question policy. Needs the exported model."""
from pathlib import Path

import numpy as np
import pytest

from creditbot import features as fx, scorer
from creditbot.policy import Policy, action_names

folder = Path(scorer.__file__).parent / "model"
pytestmark = pytest.mark.skipif(not (folder / "policy.json").exists(), reason="run python -m pipeline.partial first")


@pytest.fixture(scope="module")
def s():
    return scorer.Scorer()


def a_vehicle(s):
    return sorted(s.look["model_price"])[0]


def full_application(s):
    return {"Model_Description": a_vehicle(s), "Loan_Amount": 80000, "LTV": 80.0, "Pincode": "560002",
            "Age": 30, "Employment_Type": "SAL", "Net_salary": 35000, "PAST_LOANS_ACTIVE": "NO_PAST_LOANS"}


def test_any_set_of_answers_gets_a_probability(s):
    full = full_application(s)
    cases = [{}, {"Model_Description": full["Model_Description"]}, {"Price": 100000}, {"Age": 30},
             {"Price": 100000, "Loan_Amount": 80000, "LTV": 80.0}, {"Pincode": "560002", "Employment_Type": "STU"}]
    for case in cases:
        p = s.probability(case)
        assert 0 < p < 1
        assert not s.known(case).all()


def test_nothing_known_is_close_to_the_base_rate(s):
    assert 0.02 < s.probability({}) < 0.10


def test_complete_application_uses_the_full_model(s):
    app = full_application(s)
    assert s.known(app).all()
    t, x = s.prepare({k: [v] for k, v in app.items()})
    from creditbot import trees as tr
    expected = s._calibrate(np.array([tr.raw_score(s.trees, x[0].tolist())]))[0]
    assert abs(s.probability(app) - expected) < 1e-9
    assert s.decide(app)["all_answers"]


def test_partial_reasons_leave_out_what_nobody_said(s):
    ranked = s.explain({"Model_Description": a_vehicle(s), "Age": 30})
    assert {r["factor"] for r in ranked} <= {"vehicle", "age"}


def test_down_payment_is_never_asked_before_the_price(s):
    for name in action_names:
        ok = Policy.allowed_mask(name, np.zeros((1, len(fx.questions)), bool))
        if "down_payment" in Policy.action_questions(name) and "on_road_price" not in Policy.action_questions(name):
            assert not ok[0]
    known = np.zeros((50, len(fx.questions)), bool)
    p = np.linspace(0.01, 0.5, 50)
    plan = s.policy.plan_many(p, known)
    assert "down_payment" not in set(plan["next"])


def test_stops_only_when_everything_is_asked_or_settled(s):
    everything = np.ones((3, len(fx.questions)), bool)
    plan = s.policy.plan_many(np.array([0.01, 0.2, 0.9]), everything)
    assert list(plan["next"]) == ["", "", ""] and (plan["risk"] == 0).all()
    nothing = np.zeros((1, len(fx.questions)), bool)
    assert s.policy.plan_many(np.array([0.11]), nothing)["next"][0] != ""


def test_age_is_always_asked(s):
    # very low risk on everything but the age: the age still gets asked, for the 18+ rule
    known = np.ones((1, len(fx.questions)), bool)
    known[0, fx.questions.index("age")] = False
    plan = s.policy.plan_many(np.array([0.001]), known, max_risk=0.5)
    assert plan["next"][0] == "age"
    plan = s.policy.plan_many(np.array([0.001]), known, max_risk=0.5, required=[])
    assert plan["next"][0] == ""


def test_tighter_setting_never_asks_fewer(s):
    rng = np.random.default_rng(1)
    known = rng.random((200, len(fx.questions))) < 0.4
    known[:, fx.questions.index("down_payment")] &= known[:, fx.questions.index("on_road_price")]
    p = rng.uniform(0.01, 0.4, 200)
    loose = s.policy.plan_many(p, known, max_risk=0.05)["next"] == ""
    tight = s.policy.plan_many(p, known, max_risk=0.005)["next"] == ""
    assert not (tight & ~loose).any()


def test_hide_blanks_only_the_unknown_answers():
    rows = {"Model_Description": ["X"], "Loan_Amount": ["80000"], "LTV": ["80"], "Pincode": ["560002"],
            "Age": ["30"], "Employment_Type": ["SAL"], "Net_salary": ["35000"], "PAST_LOANS_ACTIVE": ["NO_PAST_LOANS"]}
    t = fx.tidy(rows)
    known = np.ones((1, len(fx.questions)), bool)
    known[0, fx.questions.index("down_payment")] = False
    known[0, fx.questions.index("pincode")] = False
    h = fx.hide(t, known)
    assert np.isnan(h["Loan_Amount"][0]) and np.isnan(h["LTV"][0]) and h["Price"][0] == pytest.approx(100000)
    assert h["Pincode"][0] == "" and h["Final_Tier"][0] == "" and h["Age"][0] == 30
    assert list(fx.known_questions(h)[0]) == list(known[0])
