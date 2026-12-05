"""Scoring a whole file: the cli, the api and the parsing behind both."""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from creditbot import audit, batch, scorer

model_there = (Path(scorer.__file__).parent / "model" / "trees.json").exists()
pytestmark = pytest.mark.skipif(not model_there, reason="train the model first")

header = ["ID", "Qualifications", "Employment_Type", "Age", "Pincode", "Gender", "Product_Code", "Loan_Amount",
          "LTV", "Resident_Type", "Net_salary", "Final_Tier", "Make_Code", "Model_Description", "Model_Variant",
          "PAST_LOANS_ACTIVE"]


@pytest.fixture(autouse=True)
def fresh_log(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "log.sqlite3"))
    monkeypatch.setattr(audit, "_ready", False)


@pytest.fixture(scope="module")
def s():
    return scorer.load_scorer("hosted")


def sample_rows(s, n=40, seed=4):
    rng = np.random.default_rng(seed)
    models = sorted(s.look["model_price"])
    rows = []
    for i in range(n):
        rows.append({"ID": str(1000 + i), "Qualifications": "GRAD", "Employment_Type": rng.choice(["SAL", "SEP", "AGR"]),
                     "Age": str(rng.integers(20, 60)), "Pincode": str(rng.integers(110001, 799999)), "Gender": "Male",
                     "Product_Code": "", "Loan_Amount": str(rng.integers(40000, 120000)),
                     "LTV": f"{rng.uniform(55, 95):.2f}", "Resident_Type": "O", "Net_salary": str(rng.integers(8000, 60000)),
                     "Final_Tier": "", "Make_Code": "", "Model_Description": models[rng.integers(len(models))],
                     "Model_Variant": "", "PAST_LOANS_ACTIVE": rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"])})
    return rows


def as_csv(rows, columns, sep=",", newline="\n"):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, delimiter=sep, lineterminator=newline, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def read_out(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_same_answers_whatever_the_layout(s):
    rows = sample_rows(s)
    plain, _ = batch.score_file(s, as_csv(rows, header))
    # shuffled, renamed, an extra column, semicolons, windows line endings and a byte order mark
    odd = [c for c in reversed(header)]
    for r in rows:
        r["notes"] = "anything"
    text = as_csv(rows, odd + ["notes"], sep=";", newline="\r\n").replace("Net_salary", "net salary")
    messy, summary = batch.score_file(s, ("﻿" + text).encode("utf-8"))
    assert read_out(plain) == read_out(messy)
    assert summary["ignored_columns"] == ["notes"]
    out = read_out(plain)
    assert [r["ID"] for r in out] == [r["ID"] for r in rows]
    assert set(out[0]) == {"ID", "P(DECLINED)", "Decision"}
    assert all(r["Decision"] in ("APPROVED", "DECLINED") for r in out)


def test_missing_columns_blanks_and_unseen_values(s):
    rows = sample_rows(s, 10)
    rows[0]["Model_Description"] = "SOME BIKE NOBODY HAS HEARD OF"
    rows[1]["Age"] = ""
    rows[2]["Pincode"] = "not a pincode"
    rows.insert(3, {c: "" for c in header})  # a fully blank line is dropped
    text = as_csv(rows, [c for c in header if c not in ("Net_salary", "ID")])
    out, summary = batch.score_file(s, text)
    out = read_out(out)
    assert len(out) == 10 and [r["ID"] for r in out] == [str(i) for i in range(1, 11)]
    assert summary["missing_columns"] == ["Net_salary"]
    assert summary["unseen_vehicle_rows"] == 1
    assert summary["rows_with_missing_answers"] == 10  # no income column at all
    assert all(0 < float(r["P(DECLINED)"]) < 1 for r in out)


def test_metrics_when_the_file_has_labels(s):
    rows = sample_rows(s, 60)
    for i, r in enumerate(rows):
        r["Decision"] = "DECLINED" if i % 4 == 0 else "APPROVED"
    rows[5]["Decision"] = ""
    _, summary = batch.score_file(s, as_csv(rows, header + ["Decision"]))
    m = summary["metrics"]
    assert m["rows"] == 59 and m["rows_without_label"] == 1
    assert sum(m["confusion"].values()) == 59
    assert 0 <= m["auc"] <= 1


def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    p = np.round(rng.random(500), 2)  # plenty of ties
    y = (rng.random(500) < p).astype(int)
    assert batch.auc(p, y) == pytest.approx(roc_auc_score(y, p))


def test_not_a_training_file_is_refused(s):
    with pytest.raises(ValueError):
        batch.score_file(s, "name,phone\nravi,98765\n")
    with pytest.raises(ValueError):
        batch.score_file(s, ",".join(header) + "\n")


def test_cli_writes_the_file(s, tmp_path, monkeypatch):
    from pipeline import predict
    src = tmp_path / "my test file.csv"
    src.write_text(as_csv(sample_rows(s, 15), header), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["predict", f'"{src}"'])
    predict.main()
    out = read_out((tmp_path / "my test file_predictions.csv").read_text(encoding="utf-8"))
    assert len(out) == 15


def test_api_scores_and_logs_only_a_summary(s):
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(Path(scorer.__file__).parent.parent))
    from main import app
    client = TestClient(app)
    rows = sample_rows(s, 12)
    rows[0]["Pincode"] = "560002"
    rows[0]["ID"] = "APP-7731"
    body = as_csv(rows, header)
    r = client.post("/api/score", content=body, headers={"content-type": "text/csv"})
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["rows"] == 12 and len(read_out(data["csv"])) == 12
    r = client.post("/api/score?format=csv", content=body)
    assert r.headers["content-type"].startswith("text/csv") and len(read_out(r.text)) == 12
    assert client.post("/api/score", content=b"").status_code == 400

    files = [x for x in audit.recent_sessions() if x["session_id"].startswith("file-")]
    assert len(files) == 2 and files[0]["file"]["rows"] == 12
    dump = json.dumps([audit.session_events(x["session_id"]) for x in files])
    assert "560002" not in dump and rows[0]["ID"] not in dump
