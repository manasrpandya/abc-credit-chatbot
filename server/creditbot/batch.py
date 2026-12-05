"""Scoring a whole file in the training layout, such as the hidden test set.

Used by python -m pipeline.predict, the /api/score endpoint and the "Score a file" page. Only the
csv module and numpy, so it runs on the hosted function too. Forgiving on purpose: columns can
be missing, in any order, named in another case, with extra columns, blank cells, categories the
model has never seen, a byte order mark, windows line endings, or semicolons instead of commas.
"""
import csv
import io
import re

import numpy as np

from . import features as fx

label_column = "Decision"


def _squash(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


known_columns = {_squash(c): c for c in ["ID", label_column] + fx.all_fields}


def decode(data):
    if isinstance(data, str):
        return data.lstrip("﻿")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def read_table(text):
    """(rows as a dict of column -> list, columns found, columns ignored). Fully blank lines are dropped."""
    first = text.split("\n", 1)[0]
    sep = max(",;\t|", key=first.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
    header = next(reader, None)
    if not header:
        raise ValueError("The file is empty.")
    names = []
    for h in header:
        n = known_columns.get(_squash(h))
        names.append(n if n not in names else None)  # a repeated column: the first one counts
    found = [n for n in names if n]
    if not set(found) & set(fx.all_fields):
        raise ValueError("None of the expected columns are there. The first line should be the column names, "
                         "like ID, Age, Pincode, Loan_Amount, LTV, Model_Description.")
    ignored = [h for h, n in zip(header, names) if not n and str(h).strip()]
    rows = {n: [] for n in found}
    for line in reader:
        if not any(cell.strip() for cell in line):
            continue
        for i, n in enumerate(names):
            if n:
                rows[n].append(line[i].strip() if i < len(line) else "")
    return rows, found, ignored


def auc(p, y):
    """Area under the roc curve from ranks, ties shared."""
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if not pos or not neg:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def metrics(p, decline, y):
    tp = int(((decline == 1) & (y == 1)).sum())
    fp = int(((decline == 1) & (y == 0)).sum())
    fn = int(((decline == 0) & (y == 1)).sum())
    tn = int(((decline == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    area = auc(p, y)
    return {"rows": int(len(y)), "accuracy": round((tp + tn) / len(y), 4), "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4), "auc": None if area is None else round(area, 4),
            "confusion": {"declined_and_predicted_declined": tp, "approved_but_predicted_declined": fp,
                          "declined_but_predicted_approved": fn, "approved_and_predicted_approved": tn},
            "note": "precision, recall and f1 are for DECLINED"}


def score_rows(scorer, rows):
    """rows: column -> list of raw values. Returns (predictions, summary)."""
    n = len(next(iter(rows.values()))) if rows else 0
    if not n:
        raise ValueError("The file has a header but no rows.")
    ids = rows.get("ID") or [str(i + 1) for i in range(n)]
    ids = [v or str(i + 1) for i, v in enumerate(ids)]
    fields = {f: rows.get(f, [""] * n) for f in fx.all_fields}
    p, cut, complete = scorer.batch_scores(fields)
    decline = (p >= cut).astype(int)
    out = [{"ID": i, "P(DECLINED)": round(float(q), 6), "Decision": "DECLINED" if d else "APPROVED"}
           for i, q, d in zip(ids, p, decline)]

    vehicles = scorer.look["model_price"]
    summary = {"rows": n, "declined": int(decline.sum()), "approved": int(n - decline.sum()),
               "declined_share": round(float(decline.mean()), 4),
               "mean_probability": round(float(p.mean()), 4),
               "rows_with_missing_answers": int((~complete).sum()),
               "unseen_vehicle_rows": int(sum(1 for m in fields["Model_Description"]
                                              if m and fx.fix_text(m) not in vehicles)),
               "missing_columns": [f for f in fx.all_fields if f not in rows],
               "threshold": round(float(cut[0]), 4), "model": scorer.kind, "model_version": scorer.version}

    if label_column in rows:
        labels = np.array([{"DECLINED": 1, "APPROVED": 0}.get(v.strip().upper(), -1) for v in rows[label_column]])
        has = labels >= 0
        if has.any():
            summary["metrics"] = metrics(p[has], decline[has], labels[has])
            summary["metrics"]["rows_without_label"] = int((~has).sum())
    return out, summary


def to_csv(predictions):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["ID", "P(DECLINED)", "Decision"], lineterminator="\n")
    w.writeheader()
    w.writerows(predictions)
    return buf.getvalue()


def score_file(scorer, data):
    """Bytes or text of a csv -> (predictions csv text, summary)."""
    rows, found, ignored = read_table(decode(data))
    predictions, summary = score_rows(scorer, rows)
    summary["ignored_columns"] = ignored
    return to_csv(predictions), summary


def log_summary(summary):
    """What goes in the audit log about a scored file: counts and metrics only, never a row."""
    keep = ("rows", "declined", "declined_share", "rows_with_missing_answers", "unseen_vehicle_rows",
            "missing_columns", "threshold", "model", "model_version", "metrics", "seconds")
    return {k: summary[k] for k in keep if k in summary}
