"""Checks the localhost model's decisions across groups, and writes report/results/fairness.json.

    python -m pipeline.fairness

Groups:
  gender          from the applicant's own Gender column, which no model reads
  sc_st_share     fifths of the district's Scheduled Caste plus Scheduled Tribe share (Census 2011)
  sex_ratio       fifths of the district's sex ratio (Census 2011)
The district columns come from pipeline/district_groups.csv.gz (made by pipeline/places.py), which
the model never sees. The fifths are cut on the development applicants and reused for the test rows.

For each group, at each model's own cut-off (best F1 on its out of fold predictions):
  approval rate        share the model would approve
  decline capture      share of past declines the model also declines (recall on DECLINED)
  false decline rate   share of past approvals the model declines
  precision            share of the model's declines that were declined in the past
and the base decline rate, so the rates can be read against it. The gaps are the largest group
minus the smallest: approval rate (demographic parity) and false decline rate (equal opportunity,
since approval is the outcome applicants want). Ranges are 95% bootstrap intervals.

It compares whichever of these saved runs exist (see pipeline/train_final.py):
  old       runs/final_v1, before the pincode table
  v2        runs/final_v2, with the pincode table as it first was
  v2_fair   runs/final, the shipped one, protected columns removed and taken out of the rest
"""
import json

import numpy as np
import pandas as pd
from scipy import sparse

from . import root
from . import train_final as tf
from creditbot import final_features as ff
from creditbot import places

runs = {"old": root / "runs" / "final_v1", "v2": root / "runs" / "final_v2", "v2_fair": root / "runs" / "final"}
out_file = root / "report" / "results" / "fairness.json"
groups_file = root / "pipeline" / "district_groups.csv.gz"
district_columns = ["c11_sex_ratio", "c11_sc_share", "c11_st_share"]
repeats = 1000


def scores(folder, data):
    """Stacked out of fold probabilities on the development rows, test row probabilities from the
    stack fitted on all of them, and the best F1 cut-off, as in train_final.step_report."""
    df, y, dev, test, folds = data
    x_dev = tf.stack_inputs(tf.out_of_fold(data, folder=folder))
    oof = tf.stack_out_of_fold(x_dev, y[dev], folds)
    stacker = tf.LogisticRegression(max_iter=2000).fit(x_dev, y[dev])
    p_test = stacker.predict_proba(tf.stack_inputs(tf.read_parts("holdout", folder)))[:, 1]
    return {"dev": oof, "test": p_test, "cut": round(tf.best_f1_cut(oof, y[dev]), 3)}


def district_facts(df):
    """Each applicant's district columns, through the same pincode lookup the model uses."""
    pins = ff.clean(df[["Pincode"]])["Pincode"]
    code = places.load().lookup(pins)["district_code"].to_numpy()
    table = pd.read_csv(groups_file).set_index("district_code")
    out = table.reindex(code).reset_index(drop=True)
    out["sc_st_share"] = out["c11_sc_share"] + out["c11_st_share"]
    return out


def fifths(values, dev):
    """Group number 0 to 4 by fifths of the development applicants, -1 where unknown."""
    edges = np.unique(np.nanquantile(values[dev], [0.2, 0.4, 0.6, 0.8]))
    g = np.searchsorted(edges, values, side="right")
    g = np.where(np.isfinite(values), g, -1)
    bounds = np.concatenate([[np.nanmin(values)], edges, [np.nanmax(values)]])
    labels = [f"{bounds[i]:.3g} to {bounds[i + 1]:.3g}" for i in range(len(edges) + 1)]
    return g, labels


def groupings(df, dev):
    facts = district_facts(df)
    gender = df["Gender"].str.strip().str.title()
    out = {"gender": (np.select([gender == "Female", gender == "Male"], [0, 1], -1), ["Female", "Male"])}
    out["sc_st_share"] = fifths(facts["sc_st_share"].to_numpy(), dev)
    out["sex_ratio"] = fifths(facts["c11_sex_ratio"].to_numpy(), dev)
    return out, facts


def counts_matrix(group, y, declined, n_groups):
    """Rows x (4 per group): applicants, past declines, model declines, both."""
    cols = []
    for g in range(n_groups):
        inside = (group == g).astype(float)
        cols += [inside, inside * y, inside * declined, inside * y * declined]
    return sparse.csr_matrix(np.column_stack(cols))


def rates(c):
    """Counts (... x 4 per group) -> dict of arrays (... x groups)."""
    c = c.reshape(c.shape[:-1] + (-1, 4))
    n, bad, flagged, caught = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"base_decline_rate": bad / n,
                "approval_rate": 1 - flagged / n,
                "decline_capture": caught / bad,
                "false_decline_rate": (flagged - caught) / (n - bad),
                "precision": caught / flagged}


def gaps(r):
    return {"parity_gap": np.nanmax(r["approval_rate"], -1) - np.nanmin(r["approval_rate"], -1),
            "opportunity_gap": np.nanmax(r["false_decline_rate"], -1) - np.nanmin(r["false_decline_rate"], -1),
            "capture_gap": np.nanmax(r["decline_capture"], -1) - np.nanmin(r["decline_capture"], -1)}


def interval(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def audit(y, group, labels, decisions, seed=0):
    """decisions: model -> 0/1 declined. Bootstrap weights are shared across models, so the
    differences between models are paired."""
    n_groups = len(labels)
    mats = {m: counts_matrix(group, y, d, n_groups) for m, d in decisions.items()}
    rng = np.random.default_rng(seed)
    boot = {m: [] for m in decisions}
    for _ in range(repeats // 100):
        w = rng.poisson(1.0, size=(100, len(y))).astype(float)
        for m, mat in mats.items():
            boot[m].append((mat.T @ w.T).T)
    out = {}
    for m, mat in mats.items():
        point = rates(np.asarray(mat.sum(axis=0)).ravel())
        spread = rates(np.vstack(boot[m]))
        size = np.asarray(mat.sum(axis=0)).ravel().reshape(-1, 4)
        out[m] = {"groups": {label: {"rows": int(size[i, 0]), "past_declines": int(size[i, 1]),
                                     **{k: round(float(point[k][i]), 4) for k in point},
                                     "ranges": {k: interval(spread[k][:, i]) for k in point}}
                             for i, label in enumerate(labels)},
                  "gaps": {k: {"value": round(float(v), 4), "range": interval(gaps(spread)[k])}
                           for k, v in gaps(point).items()},
                  "_boot_gaps": gaps(spread)}
    first = next(iter(decisions))
    for m in out:
        if m != first:
            out[m]["gap_change_vs_" + first] = {
                k: {"value": round(out[m]["gaps"][k]["value"] - out[first]["gaps"][k]["value"], 4),
                    "range": interval(out[m]["_boot_gaps"][k] - out[first]["_boot_gaps"][k])}
                for k in out[m]["gaps"]}
    for m in out:
        del out[m]["_boot_gaps"]
    return out


def score_vs_district(p, facts):
    """How the score moves with the district columns: correlation of the log odds with each, and
    the share of the log odds they explain together (linear plus spline)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import SplineTransformer
    z = facts[district_columns].to_numpy()
    ok = np.isfinite(z).all(axis=1)
    s = tf.logit(p)[ok]
    out = {c: round(float(np.corrcoef(s, z[ok, i])[0, 1]), 4) for i, c in enumerate(district_columns)}
    basis = SplineTransformer(n_knots=5, degree=3, knots="quantile").fit_transform(z[ok])
    basis = np.column_stack([z[ok], basis])
    out["r2_all_three"] = round(float(LinearRegression().fit(basis, s).score(basis, s)), 4)
    return out


def main():
    data = tf.load()
    df, y, dev, test, folds = data
    found = {m: f for m, f in runs.items() if (f / "fold4_linear.npy").exists() and (f / "holdout_linear.npy").exists()}
    made = {m: scores(f, data) for m, f in found.items()}
    groups, facts = groupings(df, dev)
    report = {"cut_rule": "each model's best F1 cut-off on its own out of fold predictions",
              "cuts": {m: s["cut"] for m, s in made.items()},
              "bootstrap_repeats": repeats, "score_vs_district": {}, "audit": {}}
    for part, rows in (("dev_out_of_fold", dev), ("test", test)):
        key = "dev" if part.startswith("dev") else "test"
        report["score_vs_district"][part] = {m: score_vs_district(s[key], facts.iloc[rows]) for m, s in made.items()}
        decisions = {m: (s[key] >= s["cut"]).astype(float) for m, s in made.items()}
        report["audit"][part] = {name: audit(y[rows].astype(float), g[rows], labels, decisions)
                                 for name, (g, labels) in groups.items()}
    out_file.write_text(json.dumps(report, indent=1))
    print_tables(report)
    print("wrote", out_file)


def print_tables(report):
    for part, by_group in report["audit"].items():
        print(f"\n== {part}")
        for name, by_model in by_group.items():
            for m, r in by_model.items():
                g = r["gaps"]
                print(f"{name:12s} {m:8s} parity gap {g['parity_gap']['value']:.4f} {g['parity_gap']['range']}  "
                      f"opportunity gap {g['opportunity_gap']['value']:.4f} {g['opportunity_gap']['range']}")
                for label, v in r["groups"].items():
                    print(f"    {label:16s} n {v['rows']:6d} base {v['base_decline_rate']:.3f} "
                          f"approve {v['approval_rate']:.3f} capture {v['decline_capture']:.3f} "
                          f"false decline {v['false_decline_rate']:.3f} precision {v['precision']:.3f}")
    print("\nscore against district columns", json.dumps(report["score_vs_district"], indent=1))


if __name__ == "__main__":
    main()
