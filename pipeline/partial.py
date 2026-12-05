"""Scoring with only some answers known, and choosing the next question.

1. partial model: lightgbm fit on copies of the rows with random answers hidden, so it gives a
   calibrated probability for any set of known answers
2. policy model: how likely the decision on the known answers is to differ from the decision
   with every answer, right now and after each possible next question
3. replay on the locked rows: ask one question at a time, answers come from the row, stop once
   the decision is settled. Compared with asking everything.

Run: python -m pipeline.partial          (about 25 minutes on 2 threads)
     python -m pipeline.partial --replay (only the replay, reuses runs/partial_dev.pkl)

With the localhost model (pipeline/train_final.py) deciding once every answer is known:
     python -m pipeline.partial --final            replay the current policy against it
     python -m pipeline.partial --final --refit    also fit a policy on its decisions
     python -m pipeline.partial --save-final 0.01  put that policy next to the model
"""
import argparse
import json
import pickle
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from . import root
from .data import dev_folds, load, locked_split
from .export import compact_trees, write_json
from .settings import lgb_params, policy_drop, questions as search_questions
from .train import (apply_platt, at_threshold, direction, final_drop_questions, fit_platt,
                    model_dir, results_dir)
from creditbot import features as fx
from creditbot.policy import Policy, action_names, policy_row

threads = 2
copies = 4               # hidden-answer copies of each training row, on top of the full one
states_per_row = 4       # random starting points per row when fitting the policy model
runs = root / "runs"
qs = fx.questions
no_income_needed = ("STU", "NONEARNMEM")


def random_known(n, rng):
    """Each row knows a random number of answers, from none to all, picked at random."""
    k = rng.integers(0, len(qs) + 1, n)
    rank = np.argsort(rng.random((n, len(qs))), axis=1).argsort(axis=1)
    known = rank < k[:, None]
    return with_needs(known)


def with_needs(known):
    known = known.copy()
    for q, before in fx.needs.items():
        known[:, qs.index(before)] |= known[:, qs.index(q)]
    return known


def drop_fields():
    out = list(policy_drop)
    for q in final_drop_questions:
        out += search_questions[q]
    return out


def matrix(t, known, look, rates):
    return fx.score_matrix(fx.hide(t, known), look, rates)


def train_matrix(t, y, look, rng, n_copies):
    """Stacked copies with answers hidden. Rate features come from other folds, split by the
    original row, so no copy of a row ever sees its own label."""
    fold = rng.integers(0, 5, len(y))
    fold_rates = [fx.fit_rates(fx.take(t, fold != k), y[fold != k], look) for k in range(5)]
    xs, knowns = [], []
    for c in range(n_copies + 1):
        known = np.ones((len(y), len(qs)), bool) if c == 0 else random_known(len(y), rng)
        hidden = fx.hide(t, known)
        x = np.zeros((len(y), len(fx.feature_names)))
        x[:, :len(fx.base_names)] = fx.base_matrix(hidden, look)[0]
        for k in range(5):
            rows = np.where(fold == k)[0]
            x[rows, len(fx.base_names):] = fx.rate_matrix(fx.take(hidden, rows), fold_rates[k], look)
        xs.append(x)
        knowns.append(known)
    return np.vstack(xs), np.tile(y, n_copies + 1), np.vstack(knowns)


def fit_trees(x, y, trees):
    params = {**lgb_params, "n_jobs": threads, "n_estimators": trees,
              "monotone_constraints": [direction(n) for n in fx.feature_names],
              "monotone_constraints_method": "advanced"}
    return lgb.LGBMClassifier(**params).fit(x, y)


class FoldModels:
    """Full and partial model fitted on some rows, scoring others like the live scorer does:
    the full model when every answer is known, the partial one otherwise."""

    def __init__(self, t, y, look, cal, partial_cal, full_trees, partial_trees, rng):
        self.look = look
        self.rates = fx.fit_rates(t, y, look)
        self.full = fit_trees(fx.train_matrix(t, y, look), y, full_trees)
        x, ya, _ = train_matrix(t, y, look, rng, copies)
        self.partial = fit_trees(x, ya, partial_trees)
        self.cal, self.partial_cal = cal, partial_cal

    def raw(self, t, known):
        x = matrix(t, known, self.look, self.rates)
        out = self.partial.predict_proba(x, raw_score=True)
        full = known.all(axis=1)
        if full.any():
            out[full] = self.full.predict_proba(x[full], raw_score=True)
        return out, full

    def probability(self, t, known):
        raw, full = self.raw(t, known)
        p = apply_platt(raw, self.partial_cal)
        p[full] = apply_platt(raw[full], self.cal)
        return p


def oof_partial_raw(t, y, look, folds, trees, rng):
    """Out of fold raw scores of the partial model, for its calibration."""
    raws, ys = [], []
    for tr, va in folds:
        x, ya, _ = train_matrix(fx.take(t, tr), y[tr], look, rng, copies)
        m = fit_trees(x, ya, trees)
        known = random_known(len(va), rng)
        xv = matrix(fx.take(t, va), known, look, fx.fit_rates(fx.take(t, tr), y[tr], look))
        raws.append(m.predict_proba(xv, raw_score=True))
        ys.append(y[va])
    return np.concatenate(raws), np.concatenate(ys)


def answer_free(t, known):
    """Students and people not earning aren't asked their income, the chat fills in zero."""
    known = known.copy()
    skip = np.isin(t["Employment_Type"], no_income_needed)
    known[:, qs.index("income")] |= known[:, qs.index("employment")] & skip
    return known


def policy_samples(models, t, cut, rng):
    """Rows of (policy features, decision on known answers differs from the full decision)."""
    n = len(t["Age"])
    everything = np.ones((n, len(qs)), bool)
    full_decline = models.probability(t, everything) >= cut
    feats, labels = [], []
    for _ in range(states_per_row):
        known = answer_free(t, random_known(n, rng))
        full = np.where(known.all(axis=1))[0]
        known[full, rng.integers(0, len(qs), len(full))] = False
        known[:, qs.index("down_payment")] &= known[:, qs.index("on_road_price")]
        p_now = models.probability(t, known)
        for name in [""] + action_names:
            after = known.copy()
            for q in Policy.action_questions(name):
                after[:, qs.index(q)] = True
            after = answer_free(t, after)
            ok = Policy.allowed_mask(name, known)
            if not ok.any():
                continue
            p_after = models.probability(fx.take(t, np.where(ok)[0]), after[ok])
            feats.append(policy_row(p_now[ok], known[ok], name, cut))
            labels.append((p_after >= cut) != full_decline[ok])
    return np.vstack(feats), np.concatenate(labels).astype(int)


def fit_policy(x, y):
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=200,
                           n_estimators=300, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                           n_jobs=threads, verbose=-1, random_state=3)
    return m.fit(x, y)


def replay(models, policy, t, y, cut, max_risk, required, full_cut=None):
    """Ask question by question for every row at once. Returns decisions and questions asked.
    full_cut: the cut-off once every answer is known, if the full model has its own."""
    n = len(y)
    known = np.zeros((n, len(qs)), bool)
    asked = np.zeros(n, int)
    done = np.zeros(n, bool)
    decision = np.zeros(n, bool)
    risk_at_stop = np.zeros(n)
    for _ in range(len(qs) + 1):
        live = np.where(~done)[0]
        if not len(live):
            break
        tl, kl = fx.take(t, live), known[live]
        p = models.probability(tl, kl)
        plan = policy.plan_many(p, kl, max_risk=max_risk, required=required)
        stop = plan["next"] == ""
        cuts = np.where(kl.all(axis=1), cut if full_cut is None else full_cut, cut)
        decision[live[stop]] = p[stop] >= cuts[stop]
        risk_at_stop[live[stop]] = plan["risk"][stop]
        done[live[stop]] = True
        go = live[~stop]
        for i, q in zip(go, plan["next"][~stop]):
            known[i, qs.index(q)] = True
        known[go] = answer_free(fx.take(t, go), known[go])
        asked[go] += 1
    return decision, asked, risk_at_stop


def scores(decision, y):
    m = at_threshold(decision.astype(float), y, 0.5)
    return {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "declined_share")}


def run_replay(cache, cut):
    with open(cache, "rb") as f:
        saved = pickle.load(f)
    models, policy = saved["models"], Policy.from_dict(saved["policy"])
    _, t, y, groups = load()
    _, test = locked_split(y, groups)
    t_test = fx.blank_out(fx.take(t, test), drop_fields())
    y_test = y[test]

    everything = np.ones((len(test), len(qs)), bool)
    p_full = models.probability(t_test, everything)
    full_decision = p_full >= cut
    out = {"rows": int(len(test)), "full": {**scores(full_decision, y_test),
                                           "auc": round(roc_auc_score(y_test, p_full), 4)}}

    # how calibrated the partial model is with answers missing
    rng = np.random.default_rng(31)
    known = answer_free(t_test, random_known(len(test), rng))
    p_part = models.probability(t_test, known)
    count = known.sum(axis=1)
    out["partial_calibration"] = [
        {"answers_known": int(k), "rows": int((count == k).sum()),
         "mean_probability": round(float(p_part[count == k].mean()), 4),
         "decline_rate": round(float(y_test[count == k].mean()), 4),
         "auc": round(roc_auc_score(y_test[count == k], p_part[count == k]), 4)}
        for k in range(len(qs) + 1) if (count == k).sum() > 200 and len(set(y_test[count == k])) > 1]
    edges = np.quantile(p_part, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, p_part, side="right") - 1, 0, 9)
    out["partial_reliability"] = [{"mean_probability": round(float(p_part[bins == b].mean()), 4),
                                   "decline_rate": round(float(y_test[bins == b].mean()), 4)} for b in range(10)]

    settings = []
    for required in ([], ["age"]):
        for max_risk in (0.002, 0.005, 0.01, 0.02, 0.05):
            start = time.time()
            decision, asked, risk = replay(models, policy, t_test, y_test, cut, max_risk, required)
            settings.append({
                "max_risk": max_risk, "always_ask": required, **scores(decision, y_test),
                "agreement_with_full": round(float((decision == full_decision).mean()), 4),
                "expected_disagreement": round(float(risk.mean()), 4),
                "correct_lost": int(((full_decision == y_test) & (decision != y_test)).sum()),
                "correct_gained": int(((full_decision != y_test) & (decision == y_test)).sum()),
                "questions": {"mean": round(float(asked.mean()), 2), "median": float(np.median(asked)),
                              "max": int(asked.max()),
                              "counts": {int(k): int((asked == k).sum()) for k in range(len(qs) + 1)}},
                "seconds": round(time.time() - start, 1)})
            print(json.dumps(settings[-1]), flush=True)
    out["policy"] = settings

    # a fixed order with the same stopping rule, to see what choosing the question buys
    fixed = Policy.from_dict({**policy.to_dict(), "fixed_order": qs})
    decision, asked, _ = replay(models, fixed, t_test, y_test, cut, 0.01, ["age"])
    out["fixed_order_same_stop"] = {**scores(decision, y_test),
                                    "agreement_with_full": round(float((decision == full_decision).mean()), 4),
                                    "questions_mean": round(float(asked.mean()), 2)}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "question_policy.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "policy"}, indent=1))


# the localhost model (pipeline/train_final.py) as the full model

final_runs = runs / "final"
local_dir = root / "server" / "creditbot" / "model_local"


class WithFinal:
    """The partial model for missing answers, and the final model's saved scores once every
    answer is known (t["row"] says which saved score belongs to a row)."""

    def __init__(self, look, rates, partial, partial_cal, full_p):
        self.look, self.rates, self.partial, self.partial_cal = look, rates, partial, partial_cal
        self.full_p = full_p

    @classmethod
    def fit(cls, t, y, look, partial_cal, partial_trees, rng, full_p):
        x, ya, _ = train_matrix(t, y, look, rng, copies)
        return cls(look, fx.fit_rates(t, y, look), fit_trees(x, ya, partial_trees), partial_cal, full_p)

    def probability(self, t, known):
        x = matrix(t, known, self.look, self.rates)
        p = apply_platt(self.partial.predict_proba(x, raw_score=True), self.partial_cal)
        full = known.all(axis=1)
        p[full] = self.full_p[t["row"][full]]
        return p


def replay_row(decision, asked, risk, y, full_decision, extra=None):
    return {**(extra or {}), **scores(decision, y),
            "agreement_with_full": round(float((decision == full_decision).mean()), 4),
            "differ": int((decision != full_decision).sum()),
            "correct_lost": int(((full_decision == y) & (decision != y)).sum()),
            "correct_gained": int(((full_decision != y) & (decision == y)).sum()),
            "expected_disagreement": round(float(risk.mean()), 4),
            "questions": {"mean": round(float(asked.mean()), 2), "median": float(np.median(asked)),
                          "max": int(asked.max())}}


def final_mode(refit):
    """Re-checks the question policy with the final model deciding once every answer is known,
    and with --refit fits a policy against that model's decisions and saves it next to it."""
    stack = json.loads((final_runs / "stack.json").read_text())
    final_cut = stack["threshold"]
    policy_now = json.loads((model_dir / "policy.json").read_text())
    partial_cal = policy_now["partial_calibration"]
    hosted_policy = Policy.from_dict(policy_now)

    _, t, y, groups = load()
    t = fx.blank_out(t, drop_fields())
    t["row"] = np.zeros(len(y), dtype=int)
    dev, test = locked_split(y, groups)
    t_dev, y_dev = fx.take(t, dev), y[dev]
    t_dev["row"] = np.arange(len(dev))
    t_test, y_test = fx.take(t, test), y[test]
    t_test["row"] = np.arange(len(test))
    with open(runs / "partial_dev.pkl", "rb") as f:
        dev_models = pickle.load(f)["models"]
    p_test = np.load(final_runs / "holdout_chat_final.npy")
    on_test = WithFinal(dev_models.look, dev_models.rates, dev_models.partial, partial_cal, p_test)
    full_decision = p_test >= final_cut
    # with education and residence as well, which the chat never asks
    with_all_columns = np.load(final_runs / "holdout_final.npy") >= final_cut

    out = {"rows": int(len(test)), "final_cut": final_cut,
           "ask_all_8": {**scores(full_decision, y_test), "auc": round(roc_auc_score(y_test, p_test), 4),
                         "same_as_with_education_and_residence": round(float((full_decision == with_all_columns).mean()), 4)},
           "settings": []}

    def run(name, policy, cut, risks, full_cut=None):
        for max_risk in risks:
            started = time.time()
            decision, asked, risk = replay(on_test, policy, t_test, y_test, cut, max_risk, ["age"], full_cut)
            row = replay_row(decision, asked, risk, y_test, full_decision,
                             {"policy": name, "max_risk": max_risk, "seconds": round(time.time() - started, 1)})
            out["settings"].append(row)
            print(json.dumps(row), flush=True)

    # 1. as it stands: the hosted policy, partial answers decided at the hosted cut-off
    run("hosted policy, hosted cut-off for partial answers", hosted_policy, hosted_policy.cut, (0.01,), final_cut)
    # 2. the same policy measured from the final cut-off
    moved = Policy.from_dict({**policy_now, "cut": final_cut})
    run("hosted policy, final cut-off", moved, final_cut, (0.002, 0.005, 0.01))

    if refit:
        p_dev = np.load(final_runs / "dev_chat_final_oof.npy")
        folds = dev_folds(y_dev, groups[dev])
        partial_trees = int(len(json.loads((model_dir / "trees.json").read_text())) * 1.3)
        feats, labels = [], []
        started = time.time()
        for k, (tr, va) in enumerate(folds):
            cache = runs / f"partial_final_fold{k}.pkl"
            if cache.exists():
                with open(cache, "rb") as f:
                    f_k, l_k = pickle.load(f)
            else:
                rng = np.random.default_rng(2027 + k)
                t_tr = fx.take(t_dev, tr)
                models = WithFinal.fit(t_tr, y_dev[tr], fx.fit_lookups(t_tr), partial_cal, partial_trees, rng, p_dev)
                f_k, l_k = policy_samples(models, fx.take(t_dev, va), final_cut, rng)
                with open(cache, "wb") as f:
                    pickle.dump((f_k, l_k), f)
            feats.append(f_k)
            labels.append(l_k)
            print(f"policy fold {k}: {len(l_k)} samples, {time.time() - started:.0f}s", flush=True)
        policy_model = fit_policy(np.vstack(feats), np.concatenate(labels))
        refitted = Policy(compact_trees(policy_model.booster_), final_cut)
        write_json(final_runs / "policy_candidate.json", refitted.to_dict())
        run("refitted on the final model", refitted, final_cut, (0.002, 0.005, 0.01, 0.02))

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "question_policy_final.json").write_text(json.dumps(out, indent=1))


def save_final_policy(max_risk):
    """Copies the refitted policy next to the final model, with the chosen stopping point."""
    policy = json.loads((final_runs / "policy_candidate.json").read_text())
    write_json(local_dir / "policy.json", {**policy, "max_risk": max_risk, "version": time.strftime("%Y.%m.%d")})
    print("saved", local_dir / "policy.json")




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--final", action="store_true", help="re-check against the localhost model")
    ap.add_argument("--refit", action="store_true", help="with --final, fit a policy for that model")
    ap.add_argument("--save-final", type=float, metavar="MAX_RISK",
                    help="save the refitted policy to model_local with this stopping point")
    args = ap.parse_args()
    if args.final:
        return final_mode(args.refit)
    if args.save_final is not None:
        return save_final_policy(args.save_final)
    meta = json.loads((model_dir / "meta.json").read_text())
    cut, cal = meta["threshold"], meta["calibration"]
    full_trees = len(json.loads((model_dir / "trees.json").read_text()))
    partial_trees = int(full_trees * 1.3)
    runs.mkdir(exist_ok=True)
    cache = runs / "partial_dev.pkl"
    if args.replay:
        return run_replay(cache, cut)

    rng = np.random.default_rng(2027)
    df, t, y, groups = load()
    t = fx.blank_out(t, drop_fields())
    dev, test = locked_split(y, groups)
    t_dev, y_dev = fx.take(t, dev), y[dev]
    folds = dev_folds(y_dev, groups[dev])
    look_dev = fx.fit_lookups(t_dev)

    started = time.time()
    raw, ys = oof_partial_raw(t_dev, y_dev, look_dev, folds[:2], partial_trees, rng)
    partial_cal = fit_platt(raw, ys)
    print("partial calibration", partial_cal, f"{time.time() - started:.0f}s", flush=True)

    # policy samples, out of fold so the probabilities are as honest as on new applicants
    feats, labels = [], []
    for k, (tr, va) in enumerate(folds):
        fold_models = FoldModels(fx.take(t_dev, tr), y_dev[tr], fx.fit_lookups(fx.take(t_dev, tr)),
                                 cal, partial_cal, full_trees, partial_trees, rng)
        f, l = policy_samples(fold_models, fx.take(t_dev, va), cut, rng)
        feats.append(f)
        labels.append(l)
        print(f"policy fold {k}: {len(l)} samples, {time.time() - started:.0f}s", flush=True)
    policy_model = fit_policy(np.vstack(feats), np.concatenate(labels))
    policy = Policy(compact_trees(policy_model.booster_), cut)

    # models on all dev rows, for the replay on the locked rows
    dev_models = FoldModels(t_dev, y_dev, look_dev, cal, partial_cal, full_trees, partial_trees, rng)
    with open(cache, "wb") as f:
        pickle.dump({"models": dev_models, "policy": policy.to_dict()}, f)
    print(f"dev models done, {time.time() - started:.0f}s", flush=True)

    # final partial model on every row, with the lookups and rates the live model already uses
    look = json.loads((model_dir / "lookups.json").read_text())
    x, ya, _ = train_matrix(t, y, look, rng, copies)
    final = fit_trees(x, ya, partial_trees)
    write_json(model_dir / "partial_trees.json", compact_trees(final.booster_))
    write_json(model_dir / "policy.json", {**policy.to_dict(), "partial_calibration": partial_cal,
                                           "version": time.strftime("%Y.%m.%d")})
    print("exported", f"{time.time() - started:.0f}s", flush=True)
    run_replay(cache, cut)


if __name__ == "__main__":
    main()
