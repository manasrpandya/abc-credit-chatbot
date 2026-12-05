"""Score a csv in the training layout.

    python -m pipeline.predict test.csv predictions.csv
    python -m pipeline.predict test.csv                              (writes test_predictions.csv)
    python -m pipeline.predict test.csv predictions.csv --hosted    (the smaller hosted model)

It uses the stacked localhost model when server/creditbot/model_local/ has it (the release zip
does, or run python -m pipeline.train_final), and the hosted lightgbm otherwise.

The output has ID, P(DECLINED) and Decision, one line per input row in the same order. Missing
columns, blank cells, unseen categories and extra columns are all fine, see creditbot/batch.py.
If the file has a Decision column too, accuracy, precision, recall, F1 and AUC are printed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from creditbot import batch
from creditbot.scorer import load_scorer


def clean_path(raw):
    # paths pasted from a file manager often keep their quotes, on windows especially
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def main():
    ap = argparse.ArgumentParser(description="Score a csv in the training layout.")
    ap.add_argument("csv")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--hosted", action="store_true", help="use the smaller hosted model")
    # older instructions said --better, which is now the default
    ap.add_argument("--better", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    src = clean_path(args.csv)
    if not src.exists():
        sys.exit(f"Can't find {src}")
    out = clean_path(args.out) if args.out else src.with_name(src.stem + "_predictions.csv")

    started = time.perf_counter()
    scorer = load_scorer("hosted" if args.hosted else "local")
    try:
        text, summary = batch.score_file(scorer, src.read_bytes())
    except ValueError as err:
        sys.exit(str(err))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="")
    summary["seconds"] = round(time.perf_counter() - started, 1)

    print(f"{summary['rows']} rows scored with {summary['model']} in {summary['seconds']} s, "
          f"{summary['declined']} declined ({summary['declined_share']:.1%}), written to {out}")
    for k in ("missing_columns", "ignored_columns"):
        if summary.get(k):
            print(f"{k.replace('_', ' ')}: {', '.join(summary[k])}")
    if summary.get("metrics"):
        print(json.dumps(summary["metrics"], indent=1))


if __name__ == "__main__":
    main()
