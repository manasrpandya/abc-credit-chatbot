"""The localhost model: its features, the saved spline logistic, and scoring messy files with it.

The first tests need no data and no saved model. The rest run when server/creditbot/model_local
has the trained model (python -m pipeline.train_final export, or the release zip).
"""
import csv
import io
import json

import numpy as np
import pandas as pd
import pytest

from creditbot import batch, final_model, places
from creditbot import final_features as ff

header = ["ID", "Qualifications", "Employment_Type", "Age", "Pincode", "Gender", "Product_Code", "Loan_Amount",
          "LTV", "Resident_Type", "Net_salary", "Final_Tier", "Make_Code", "Model_Description", "Model_Variant",
          "PAST_LOANS_ACTIVE"]


def made_up(n=3000, seed=2, noise=False):
    """Rows in the training layout, with a decline rate that rises with ltv unless noise=True."""
    rng = np.random.default_rng(seed)
    ltv = rng.uniform(40, 98, n).round(2)
    loan = rng.integers(40000, 140000, n)
    rows = pd.DataFrame({
        "ID": [str(i) for i in range(n)],
        "Qualifications": rng.choice(["HSC", "GRAD", "SSC", "OTHERS"], n),
        "Employment_Type": rng.choice(["SAL", "SEP", "AGR"], n),
        "Age": rng.integers(18, 65, n).astype(str),
        "Pincode": [str(p) for p in rng.integers(110001, 110400, n)],
        "Gender": rng.choice(["Male", "Female"], n),
        "Product_Code": rng.choice(["MC", "SC"], n),
        "Loan_Amount": loan.astype(str),
        "LTV": ltv.astype(str),
        "Resident_Type": rng.choice(["O", "R"], n),
        "Net_salary": rng.integers(8000, 60000, n).astype(str),
        "Final_Tier": rng.choice(["07 Rural", "06 Semi-Urban"], n),
        "Make_Code": rng.choice(["JUPITER", "APACHE"], n),
        "Model_Description": rng.choice(["JUPITER 110", "APACHE 160 DISC", "RAIDER 125 DRUM"], n),
        "Model_Variant": rng.choice(["110 CC", "160 DISC"], n),
        "PAST_LOANS_ACTIVE": rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"], n),
    })
    chance = np.full(n, 0.3) if noise else 1 / (1 + np.exp(-(ltv - 85) / 4))
    return rows, (rng.random(n) < chance).astype(int)


def test_cleaning_reads_messy_values():
    raw = pd.DataFrame({"Loan_Amount": ["1,20,000", "₹ 85000", "abc", ""], "Age": ["32", " 40 ", "old", "200"],
                        "Pincode": ["560002", "560002.0", "56000", "x"], "LTV": ["80", "0", "-3", "75.5"],
                        "Net_salary": ["25,000", "1", "0", ""], "Model_Variant": ["125CC DISC", "", "", ""]})
    t = ff.clean(raw)
    assert t.Loan_Amount.tolist()[:2] == [120000.0, 85000.0] and t.Loan_Amount[2:].isna().all()
    assert t.Age.tolist()[:2] == [32.0, 40.0] and t.Age[2:].isna().all()
    assert t.Pincode.tolist() == ["560002", "560002", "", ""]
    assert t.LTV.isna().tolist() == [False, True, True, False]
    assert t.Net_salary.isna().tolist() == [False, True, True, True]
    assert t.Model_Variant[0] == "125 CC DISC"
    # columns that aren't there are blank, not an error
    assert (t.Employment_Type == "").all() and t.Model_Description.eq("").all()


def test_rate_encodings_of_training_rows_are_out_of_fold():
    """Each pincode has a few rows and labels are noise. A training row's own label must not
    show up in its encoding, or the trees would learn to trust it."""
    rows, y = made_up(n=4000, noise=True)
    t = ff.clean(rows)
    feats = ff.TreeFeatures().fit(t, y, seed=0)
    for name in ("te_pincode", "te_pin_prod", "te_pin3_model", "te_cells_pin"):
        r = np.corrcoef(feats.train_rates[name], y)[0, 1]
        assert r < 0.05, name


def test_saved_features_give_the_same_matrices():
    rows, y = made_up()
    t = ff.clean(rows)
    feats = ff.TreeFeatures().fit(t, y, seed=1)
    again = ff.TreeFeatures.from_dict(roundtrip(feats.to_dict()))
    new, _ = made_up(n=300, seed=9)
    a = feats.matrices(ff.clean(new))
    b = again.matrices(ff.clean(new))
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])


def roundtrip(d):
    """What saving to json and reading back does to it."""
    return json.loads(json.dumps(d))


def test_spline_logistic_matches_sklearn():
    pytest.importorskip("sklearn")
    from pipeline import train_final
    rows, y = made_up()
    t = ff.clean(rows)
    feats = ff.TreeFeatures().fit_lookups(t)
    # fit_linear itself checks the saved numbers against sklearn's decision function
    lf, model = train_final.fit_linear(t, y, feats)
    lf = ff.LinearFeatures.from_dict(roundtrip(lf.to_dict()))
    p = train_final.linear_probability(lf, roundtrip(model), ff.clean(made_up(200, seed=5)[0]), feats)
    assert np.isfinite(p).all() and 0 < p.min() < p.max() < 1


def test_area_lookup_for_known_missing_and_broken_pincodes():
    table = places.load()
    known = table.table.index[100]
    got = table.lookup([known, "400200", "", "000001"])
    assert np.allclose(got.iloc[0].to_numpy(), table.table.loc[known].to_numpy(), equal_nan=True)
    # not in the table, nor anything starting 4002: the typical values of pincodes starting 400
    assert "400200" not in table.table.index and "4002" not in table.by_prefix[4].index
    assert got.iloc[1].notna().all()
    assert got.loc[1, "lat"] == pytest.approx(table.by_prefix[3].loc["400", "lat"])
    assert float(got.loc[1, "geo_cluster_300"]).is_integer()
    # blank, and no pincode anywhere near it: blanks
    assert got.iloc[2].isna().all() and got.iloc[3].isna().all()


def test_area_features_cope_with_odd_pincodes():
    rows, y = made_up()
    feats = ff.TreeFeatures().fit(ff.clean(rows), y, seed=0)
    new, _ = made_up(n=4, seed=3)
    new["Pincode"] = ["400200", "", "000001", "56000"]
    x, cat, fixed = feats.matrices(ff.clean(new))
    assert x.loc[0, "pl_lat"] > 0 and np.isfinite(x.loc[0, "te_cells_pin"])
    assert x.loc[1:, "pl_lat"].isna().all()
    # no cell to go on: the overall decline rate
    assert x.loc[1, "te_cells"] == pytest.approx(feats.encodings[-2].base)
    assert (cat.loc[1:, ["district", "cell300"]] == "NA").all().all()


def test_gender_and_id_are_never_read():
    assert "Gender" not in ff.input_fields and "ID" not in ff.input_fields
    rows, y = made_up(500)
    t = ff.clean(rows)
    assert "Gender" not in t.columns and "ID" not in t.columns


# district columns that describe protected groups, never model inputs
protected_words = ("sex_ratio", "sc_share", "st_share", "female", "gender")


def protected_columns(columns):
    return [c for c in columns if any(w in c.lower() for w in protected_words)]


def test_no_protected_group_column_is_a_feature():
    assert protected_columns(places.load().columns) == []
    rows, y = made_up(500)
    t = ff.clean(rows)
    x, cat, _ = ff.TreeFeatures().fit(t, y, seed=0).matrices(t, train=True)
    assert len(x.columns) > 50 and protected_columns(x.columns) == []
    assert protected_columns(cat.columns) == []


def test_census_columns_carry_nothing_linear_of_the_protected_ones():
    groups = places.here.parent.parent / "pipeline" / "district_groups.csv.gz"
    if not groups.exists():
        pytest.skip("made by python -m pipeline.places")
    tab = places.load().table
    z = pd.read_csv(groups).set_index("district_code").reindex(tab["district_code"]).to_numpy()
    census = [c for c in tab.columns if c.startswith("c11_")]
    for c in census:
        v = tab[c].to_numpy()
        ok = np.isfinite(v)
        for j in range(z.shape[1]):
            assert abs(np.corrcoef(v[ok], z[ok, j])[0, 1]) < 0.01, c


# with the trained model

needs_model = pytest.mark.skipif(not final_model.available(), reason="train it: python -m pipeline.train_final")


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("catboost")
    return final_model.load()


@pytest.fixture(scope="module")
def local():
    pytest.importorskip("catboost")
    from creditbot.scorer import load_scorer
    return load_scorer("local")


def real_looking(n=30, seed=4):
    m = final_model.load()
    models = sorted(m.tree_features.look["model_price"])
    models = [x for x in models if x]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append({"ID": f"A{1000 + i}", "Qualifications": rng.choice(["GRAD", "HSC", "OTHERS"]),
                    "Employment_Type": rng.choice(["SAL", "SEP", "AGR"]), "Age": str(rng.integers(20, 60)),
                    "Pincode": str(rng.integers(110001, 799999)), "Gender": "Male", "Product_Code": "",
                    "Loan_Amount": str(rng.integers(40000, 120000)), "LTV": f"{rng.uniform(55, 95):.2f}",
                    "Resident_Type": "O", "Net_salary": str(rng.integers(8000, 60000)), "Final_Tier": "",
                    "Make_Code": "", "Model_Description": models[rng.integers(len(models))], "Model_Variant": "",
                    "PAST_LOANS_ACTIVE": rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"])})
    return out


def as_rows(records):
    return {c: [r.get(c, "") for r in records] for c in header}


def as_csv(records, columns):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


@needs_model
def test_probabilities_are_sane(model):
    p = model.batch_probability(as_rows(real_looking()))
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    assert 0 < model.threshold < 0.5


@needs_model
def test_saved_model_reads_no_protected_group_column(model):
    columns = model.meta["lightgbm_columns"] + model.meta["catboost_columns"]
    assert "pl_lat" in columns and protected_columns(columns) == []


@needs_model
def test_one_row_scores_the_same_alone_and_in_a_batch(model):
    records = real_looking()
    together = model.batch_probability(as_rows(records))
    for i in (0, 7, 19):
        alone = model.batch_probability(as_rows([records[i]]))
        assert alone[0] == pytest.approx(together[i], abs=1e-9)


@needs_model
def test_row_order_does_not_matter(model):
    records = real_looking()
    p = model.batch_probability(as_rows(records))
    order = np.random.default_rng(1).permutation(len(records))
    shuffled = model.batch_probability(as_rows([records[i] for i in order]))
    assert np.allclose(shuffled, p[order], atol=1e-9)


@needs_model
def test_written_amounts_and_ignored_columns(model):
    a = real_looking(1)[0]
    b = dict(a, Loan_Amount=f"{int(a['Loan_Amount']):,}", Gender="Female", ID="something else")
    c = dict(a, Loan_Amount=" " + a["Loan_Amount"] + " ")
    p = model.batch_probability(as_rows([a, b, c]))
    assert p[0] == pytest.approx(p[1], abs=1e-12) and p[0] == pytest.approx(p[2], abs=1e-12)
    # indian grouping too
    d = dict(a, Loan_Amount="1,20,000")
    e = dict(a, Loan_Amount="120000")
    q = model.batch_probability(as_rows([d, e]))
    assert q[0] == pytest.approx(q[1], abs=1e-12)


@needs_model
def test_junk_blanks_and_unseen_values(model):
    records = real_looking(8)
    records[0]["Model_Description"] = "A BIKE NOBODY HAS HEARD OF"
    records[1]["Employment_Type"] = "ASTRONAUT"
    records[2]["Age"] = "abc"
    records[3]["Pincode"] = "99999X"
    records[4]["Net_salary"] = "lots"
    records[5]["LTV"] = "0"
    records[6] = {c: "" for c in header}
    p = model.batch_probability(as_rows(records))
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    # some columns missing altogether
    rows = {c: [r[c] for r in records] for c in ("Age", "Pincode", "Loan_Amount", "LTV", "Model_Description")}
    p = model.batch_probability(rows)
    assert np.isfinite(p).all()


@needs_model
def test_pincodes_unseen_missing_from_the_table_and_blank(model):
    records = real_looking(6)
    records[0]["Pincode"] = "400200"   # not in the area table, nor in training
    records[1]["Pincode"] = "000001"   # nothing anywhere near it
    records[2]["Pincode"] = ""
    records[3]["Pincode"] = "12345"
    records[4] = {c: "" for c in header}
    together = model.batch_probability(as_rows(records))
    assert np.isfinite(together).all() and ((together > 0) & (together < 1)).all()
    # the same answer alone as in the batch
    for i in range(len(records)):
        alone = model.batch_probability(as_rows([records[i]]))
        assert alone[0] == pytest.approx(together[i], abs=1e-9)


@needs_model
def test_a_file_through_the_local_scorer(local):
    records = real_looking(25)
    records[3]["Loan_Amount"] = "1,05,000"
    records[4]["Age"] = "unknown"
    records.insert(6, {c: "" for c in header})  # fully blank lines are dropped
    text = as_csv(records, list(reversed(header)) + ["Decision"])
    out, summary = batch.score_file(local, text)
    out = list(csv.DictReader(io.StringIO(out)))
    assert [r["ID"] for r in out] == [r["ID"] for r in records if r["ID"]]
    assert summary["model"] in (final_model.FinalModel.kind, local.kind)
    assert summary["threshold"] == pytest.approx(local.threshold)
    # the row without an age goes to the partial answers model, with its own cut-off
    assert summary["rows_with_missing_answers"] == 1
    for r in out:
        cut = local.partial_threshold if r["ID"] == "A1004" else local.threshold
        assert (float(r["P(DECLINED)"]) >= cut) == (r["Decision"] == "DECLINED")


@needs_model
def test_a_single_row_file(local):
    out, summary = batch.score_file(local, as_csv(real_looking(1), header))
    assert summary["rows"] == 1 and len(list(csv.DictReader(io.StringIO(out)))) == 1


@needs_model
def test_chat_decision_uses_it(local):
    application = {"Model_Description": real_looking(1)[0]["Model_Description"], "Price": 100000,
                   "Loan_Amount": 70000, "LTV": 70.0, "Pincode": "560002", "Age": 30, "Employment_Type": "SAL",
                   "Net_salary": 35000, "PAST_LOANS_ACTIVE": "NO_PAST_LOANS"}
    result = local.decide(application)
    assert result["all_answers"] and result["model_kind"] in (final_model.FinalModel.kind, local.kind)
    assert result["threshold"] == local.threshold
    assert (result["probability"] >= result["threshold"]) == (result["decision"] == "declined")


@needs_model
def test_slider_never_punishes_a_bigger_down_payment(local):
    model = real_looking(1)[0]["Model_Description"]
    application = {"Model_Description": model, "Price": 100000, "Loan_Amount": 80000, "LTV": 80.0,
                   "Pincode": "560002", "Age": 30, "Employment_Type": "SAL", "Net_salary": 35000,
                   "PAST_LOANS_ACTIVE": "NO_PAST_LOANS"}
    own, cut = local.slider_probability(application, 100000, 20000)
    assert own == pytest.approx(local.probability(application)) and cut == local.threshold
    last = 1.0
    for down in range(5000, 80001, 2500):
        p, _ = local.slider_probability(application, 100000, down)
        assert p <= last + 1e-12
        last = p
