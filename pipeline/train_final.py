"""Trains the localhost model (creditbot/final_model.py) and measures it.

The model is a logistic stack of two parts, picked in a wider model search:
  trees   5 LightGBM and 5 CatBoost models (different seeds), their logits averaged 50/50
  linear  logistic regression on cubic splines of the numbers and one-hot categories, C = 0.1
Both also see each pincode's area (creditbot/places.py): the trees get the census and location
numbers, the cells of nearby pincodes and their decline rates, the linear part the cell and the
census district as categories.

Steps, each saving what it makes in runs/final/ so an interrupted run picks up where it stopped:
  cv       out of fold predictions on the development rows, same 5 folds as train.py
  holdout  fit on all development rows, score the locked test rows once
  report   fit the stacker on the out of fold predictions, choose the cut-off, write
           report/results/final_model.json
  export   fit on every labelled row and save to server/creditbot/model_local/

    python -m pipeline.train_final               (all steps, about 50 minutes on 4 threads)
    python -m pipeline.train_final report export (only these)
"""
import os

threads = 4
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, str(threads))

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler  # noqa: E402

from . import root  # noqa: E402
from .data import dev_folds, locked_split, profile_groups, read_raw  # noqa: E402
from .export import compact_trees, write_json  # noqa: E402
from .train import at_threshold  # noqa: E402
from creditbot import final_features as ff  # noqa: E402
from creditbot.final_model import SplineLogistic, logit, sigmoid  # noqa: E402

seeds = 5
lgb_params = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.4, reg_lambda=5.0, verbose=-1, num_threads=threads)
cat_params = dict(learning_rate=0.04, depth=6, l2_leaf_reg=10, rsm=0.5, verbose=0, thread_count=threads)
# rounds were chosen by cross validation in the model search (4/5 of the development rows),
# and grow a little when a model is fitted on more rows
lgb_rounds, cat_rounds = 600, 834
more_rows = {"fold": 1.0, "dev": 1.15, "all": 1.25}
linear_c = 0.1
cost_ratio = 8.0

runs = root / "runs" / "final"
out_dir = root / "server" / "creditbot" / "model_local"
results_file = root / "report" / "results" / "final_model.json"
# what the chat never asks, blanked to see how the model copes there
not_asked = ["Qualifications", "Resident_Type"]


def load():
    df = read_raw()
    y = (df["Decision"].str.upper() == "DECLINED").astype(int).to_numpy()
    groups = profile_groups(df)
    dev, test = locked_split(y, groups)
    folds = dev_folds(y[dev], groups[dev])
    return df, y, dev, test, folds


# the parts

def fit_lightgbm(t, y, seed, rounds):
    import lightgbm as lgb
    feats = ff.TreeFeatures().fit(t, y, seed=seed)
    x, _, _ = feats.matrices(t, train=True)
    model = lgb.train({**lgb_params, "seed": 100 + seed}, lgb.Dataset(x, y), rounds)
    return feats, model, list(x.columns)


def fit_catboost(t, y, seed, rounds, feats):
    from catboost import CatBoostClassifier
    frame, _ = feats.catboost_matrix(t)
    model = CatBoostClassifier(iterations=rounds, **cat_params, random_seed=100 + seed)
    model.fit(frame, y, cat_features=ff.catboost_cats)
    return model, list(frame.columns)


def fit_linear(t, y, feats):
    """Returns the features and the model as plain numbers (see SplineLogistic)."""
    _, fixed = feats.base(t)
    lf = ff.LinearFeatures().fit(t, fixed)
    x = lf.transform(t, fixed)
    cat_cols = ["c_" + c for c in ff.category_columns]
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile", extrapolation="constant").fit(x[ff.spline_columns])
    ohe = OneHotEncoder(handle_unknown="ignore").fit(x[cat_cols])
    sc = StandardScaler().fit(x[ff.flag_columns].to_numpy())
    design = sparse.hstack([spl.transform(x[ff.spline_columns]), ohe.transform(x[cat_cols]),
                            sc.transform(x[ff.flag_columns].to_numpy())]).tocsr()
    m = LogisticRegression(C=linear_c, max_iter=4000).fit(design, y)

    coef, at = m.coef_[0], 0
    splines = []
    for col, b in zip(ff.spline_columns, spl.bsplines_):
        size = b.c.shape[1]
        splines.append({"column": col, "knots": b.t.tolist(), "coef": coef[at:at + size].tolist()})
        at += size
    categories = {}
    for col, levels in zip(cat_cols, ohe.categories_):
        categories[col] = {str(v): float(w) for v, w in zip(levels, coef[at:at + len(levels)])}
        at += len(levels)
    flags = {"columns": ff.flag_columns, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
             "coef": coef[at:].tolist()}
    model = {"degree": 3, "splines": splines, "categories": categories, "flags": flags,
             "intercept": float(m.intercept_[0])}
    # the saved numbers have to give what sklearn gives
    check = SplineLogistic(model).raw(x.iloc[:2000])
    assert np.allclose(check, m.decision_function(design[:2000]), atol=1e-8)
    return lf, model


def linear_probability(lf, model, t, feats):
    _, fixed = feats.base(t)
    return sigmoid(SplineLogistic(model).raw(lf.transform(t, fixed)))


# fitting on some rows and scoring others, one saved file per model and set of rows

def fit_and_score(name, t_fit, y_fit, targets, scale):
    """Fits every model on t_fit and scores each frame in targets (name -> rows). Saves
    runs/final/<target>_<part>_<seed>.npy, and skips a model whose files are all there."""
    runs.mkdir(parents=True, exist_ok=True)
    lgb_n, cat_n = int(lgb_rounds * scale), int(cat_rounds * scale)
    lookups = None

    def plain():
        nonlocal lookups
        lookups = lookups or ff.TreeFeatures().fit_lookups(t_fit)
        return lookups

    def run(part, make):
        paths = {target: runs / f"{target}_{part}.npy" for target in targets}
        if all(p.exists() for p in paths.values()):
            return
        started = time.time()
        for target, p in make().items():
            np.save(paths[target], p)
        print(f"  {name} {part} {time.time() - started:.0f}s", flush=True)

    for s in range(seeds):
        def lgb_part(s=s):
            feats, model, cols = fit_lightgbm(t_fit, y_fit, s, lgb_n)
            return {k: model.predict(feats.matrices(t)[0][cols]) for k, t in targets.items()}
        run(f"lightgbm_{s}", lgb_part)
    for s in range(seeds):
        def cat_part(s=s):
            model, cols = fit_catboost(t_fit, y_fit, s, cat_n, plain())
            return {k: model.predict_proba(plain().catboost_matrix(t)[0][cols])[:, 1] for k, t in targets.items()}
        run(f"catboost_{s}", cat_part)

    def linear_part():
        lf, model = fit_linear(t_fit, y_fit, plain())
        return {k: linear_probability(lf, model, t, plain()) for k, t in targets.items()}
    run("linear", linear_part)


def read_parts(target, folder=None):
    """Saved probabilities of one set of rows: each part, seeds averaged."""
    folder = folder or runs
    lgb = np.mean([np.load(folder / f"{target}_lightgbm_{s}.npy") for s in range(seeds)], axis=0)
    cat = np.mean([np.load(folder / f"{target}_catboost_{s}.npy") for s in range(seeds)], axis=0)
    return {"lightgbm": lgb, "catboost": cat, "trees": sigmoid((logit(lgb) + logit(cat)) / 2),
            "linear": np.load(folder / f"{target}_linear.npy")}


def chat_rows(rows):
    """The same rows as the chat sees them: education and residence are never asked."""
    rows = rows.copy()
    rows[not_asked] = ""
    return rows


def step_cv(data):
    df, y, dev, test, folds = data
    rows = df.iloc[dev].reset_index(drop=True)
    for k, (a, b) in enumerate(folds):
        print(f"fold {k}", flush=True)
        va = rows.iloc[b]
        fit_and_score(f"fold {k}", ff.clean(rows.iloc[a]), y[dev][a],
                      {f"fold{k}": ff.clean(va), f"fold{k}_chat": ff.clean(chat_rows(va))}, more_rows["fold"])


def step_holdout(data):
    df, y, dev, test, folds = data
    rows = df.iloc[test]
    fit_and_score("dev", ff.clean(df.iloc[dev]), y[dev],
                  {"holdout": ff.clean(rows), "holdout_chat": ff.clean(chat_rows(rows))}, more_rows["dev"])


# the stack, the cut-off and the numbers

def out_of_fold(data, chat=False, folder=None):
    df, y, dev, test, folds = data
    parts = {k: np.zeros(len(dev)) for k in ("lightgbm", "catboost", "trees", "linear")}
    for k, (a, b) in enumerate(folds):
        fold = read_parts(f"fold{k}_chat" if chat else f"fold{k}", folder)
        for name in parts:
            parts[name][b] = fold[name]
    return parts


def stack_inputs(parts):
    return np.column_stack([logit(parts["trees"]), logit(parts["linear"])])


def stack_out_of_fold(x_dev, y_dev, folds):
    """The stacker's own out of fold predictions, to judge it and to choose the cut-off."""
    p = np.zeros(len(y_dev))
    for a, b in folds:
        m = LogisticRegression(max_iter=2000).fit(x_dev[a], y_dev[a])
        p[b] = m.predict_proba(x_dev[b])[:, 1]
    return p


def best_f1_cut(p, y):
    order = np.argsort(-p)
    hits = np.cumsum(y[order])
    f1 = 2 * hits / (np.arange(1, len(y) + 1) + y.sum())
    return float(p[order][int(np.argmax(f1))])


def other_cuts(p, y):
    grid = np.linspace(0.02, 0.6, 581)
    accuracy = grid[int(np.argmax([((p >= g) == y).mean() for g in grid]))]
    cost = grid[int(np.argmin([cost_ratio * np.sum((p < g) & (y == 1)) + np.sum((p >= g) & (y == 0))
                               for g in grid]))]
    return float(accuracy), float(cost)


def summary(p, y):
    return {"auc": round(float(roc_auc_score(y, p)), 4), "ap": round(float(average_precision_score(y, p)), 4)}


def step_report(data):
    df, y, dev, test, folds = data
    y_dev, y_test = y[dev], y[test]
    oof = out_of_fold(data)
    x_dev = stack_inputs(oof)

    stacked_oof = stack_out_of_fold(x_dev, y_dev, folds)
    stacker = LogisticRegression(max_iter=2000).fit(x_dev, y_dev)
    stack = {"trees": float(stacker.coef_[0][0]), "linear": float(stacker.coef_[0][1]),
             "intercept": float(stacker.intercept_[0])}

    hold_parts = read_parts("holdout")
    p_test = stacker.predict_proba(stack_inputs(hold_parts))[:, 1]
    np.save(runs / "holdout_final.npy", p_test)
    np.save(runs / "dev_final_oof.npy", stacked_oof)
    # the chat never asks education or residence: the same rows with those blank
    p_chat = stacker.predict_proba(stack_inputs(read_parts("holdout_chat")))[:, 1]
    np.save(runs / "holdout_chat_final.npy", p_chat)
    np.save(runs / "dev_chat_final_oof.npy", stacker.predict_proba(stack_inputs(out_of_fold(data, chat=True)))[:, 1])

    f1_cut = round(best_f1_cut(stacked_oof, y_dev), 3)
    accuracy_cut, cost_cut = other_cuts(stacked_oof, y_dev)
    cuts = {"f1": f1_cut, "accuracy": round(accuracy_cut, 3), "cost_8x": round(cost_cut, 3)}

    report = {
        "rows": {"dev": int(len(dev)), "test": int(len(test))},
        "recipe": {"seeds": seeds, "lightgbm": {**lgb_params, "rounds": lgb_rounds},
                   "catboost": {**cat_params, "rounds": cat_rounds}, "rounds_scale": more_rows,
                   "linear_c": linear_c},
        "stack": {k: round(v, 4) for k, v in stack.items()},
        "parts": {"dev_out_of_fold": {k: summary(v, y_dev) for k, v in oof.items()},
                  "test": {k: summary(v, y_test) for k, v in hold_parts.items()}},
        "dev_out_of_fold": summary(stacked_oof, y_dev),
        "test": summary(p_test, y_test),
        "cuts": {name: {"cut": c, "dev": at_threshold(stacked_oof, y_dev, c), "test": at_threshold(p_test, y_test, c)}
                 for name, c in cuts.items()},
        "chat_setting": {"blank": not_asked, "test": summary(p_chat, y_test),
                         "test_at_threshold": at_threshold(p_chat, y_test, f1_cut),
                         "same_decision_as_with_them": round(float(((p_chat >= f1_cut) == (p_test >= f1_cut)).mean()), 4)},
        "threshold": f1_cut,
        "threshold_rule": "best F1 for DECLINED on the stacker's out of fold predictions",
    }
    hosted = json.loads((root / "report" / "results" / "metrics.json").read_text())["test"]["hosted"]
    report["hosted_model_test"] = {k: hosted[k] for k in ("auc", "ap", "threshold", "accuracy", "precision",
                                                          "recall", "f1")}
    results_file.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(results_file.read_text()) if results_file.exists() else {}
    results_file.write_text(json.dumps({**old, **report}, indent=1))
    write_json(runs / "stack.json", {"stack": stack, "threshold": f1_cut})
    print(json.dumps({k: report[k] for k in ("stack", "dev_out_of_fold", "test", "threshold")}, indent=1))
    for name, c in report["cuts"].items():
        print(name, c["cut"], "dev", {k: c["dev"][k] for k in ("accuracy", "precision", "recall", "f1")},
              "test", {k: c["test"][k] for k in ("accuracy", "precision", "recall", "f1")})


def step_export(data):
    df, y, dev, test, folds = data
    labelled = df[df["Decision"] != ""].reset_index(drop=True)
    y_all = (labelled["Decision"].str.upper() == "DECLINED").astype(int).to_numpy()
    t = ff.clean(labelled)
    scale = more_rows["all"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stack = json.loads((runs / "stack.json").read_text())

    meta = {"version": time.strftime("%Y.%m.%d"), "kind": "lightgbm+catboost+spline logistic, stacked",
            "threshold": stack["threshold"], "stack": stack["stack"], "rows": int(len(t)),
            "lightgbm_files": [], "catboost_files": []}
    feats = None
    for s in range(seeds):
        f, model, cols = fit_lightgbm(t, y_all, s, int(lgb_rounds * scale))
        feats = feats or f
        name = f"lightgbm_{s}.json"
        write_json(out_dir / name, compact_trees(model))
        meta["lightgbm_files"].append(name)
        meta["lightgbm_columns"] = cols
        print("lightgbm", s, "done", flush=True)
    # the saved encodings are fitted on every row, so they're the same whichever seed made them
    ff.write_json_gz(out_dir / "tree_features.json.gz", feats.to_dict())
    for s in range(seeds):
        model, cols = fit_catboost(t, y_all, s, int(cat_rounds * scale), feats)
        name = f"catboost_{s}.cbm"
        model.save_model(str(out_dir / name))
        meta["catboost_files"].append(name)
        meta["catboost_columns"] = cols
        print("catboost", s, "done", flush=True)
    lf, model = fit_linear(t, y_all, feats)
    ff.write_json_gz(out_dir / "linear.json.gz", {"features": lf.to_dict(), "model": model})
    # the older lightgbm + catboost blend that used to live here
    (out_dir / "catboost.cbm").unlink(missing_ok=True)
    write_json(out_dir / "meta.json", meta)
    print("saved to", out_dir)


steps = {"cv": step_cv, "holdout": step_holdout, "report": step_report, "export": step_export}


def main():
    wanted = sys.argv[1:] or list(steps)
    unknown = [w for w in wanted if w not in steps]
    if unknown:
        sys.exit(f"unknown step {unknown}, choose from {list(steps)}")
    data = load()
    for w in wanted:
        started = time.time()
        steps[w](data)
        print(f"{w} done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
