# abc credit loan approval model & chatbot

mini project for Z6008. predicts two-wheeler loan declines with a stacked ensemble (xgboost, focal-loss lightgbm, lightgbm, catboost, spline logistic, and a gpu vime-supcon autoencoder) enriched with public indian geographic/economic data, paired with a dynamic-questioning local web app.

## running it locally

grab `abc-credit-local.zip` from the latest [github release](https://github.com/manasrpandya/abc-credit-chatbot/releases) (it bundles the trained model, external pincode lookups, and built frontend), unzip it, and install the python deps:

```bash
python3 -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements-local.txt
# optional, enables the pytorch autoencoder inside the stack (otherwise auto-reweights):
pip install torch
```

### score a test csv

works on any csv in the training layout (handles missing columns, blanks, messy formatting, unseen pincodes/models):

```bash
python -m pipeline.predict path/to/test.csv predictions.csv
```

writes `ID, P(DECLINED), Decision`. if the input file already has a `Decision` column, it prints accuracy, precision, recall, f1, and auc right away.

### api keys (`.env`)

copy `.env.example` to `.env` in the project folder and add the keys (for course evaluation, working keys are included in the submitted presentation pdf):

- `NVIDIA_NIM_KEY_1` (plus optional `_2`, `_3` backups) : required for natural-language / hinglish chat via nvidia nim. without it, the guided button flow still works.
- `AUDIT_KEY` : required to unlock the `/audit` log page.
- `TAVILY_API_KEY` (optional) : rough on-road prices for two-wheelers outside the training data.

### open the local site

```bash
python run_local.py
```

open **http://127.0.0.1:8000**:
- `/` : dynamic loan chatbot (stops early on clear approvals, asks more questions on borderline cases)
- `/score` : drag and drop csv batch scoring
- `/audit` : pii-masked application log (unlocked with `AUDIT_KEY`)

## headline results

evaluated on 108,422 labelled applications (5.26% declined), split by applicant profile groups into 86,736 dev rows (5-fold cv) and 21,686 locked unseen holdout rows.

- **validation (5-fold dev oof)**: `0.79186` roc-auc, `0.18525` pr-auc, `0.17637` logloss
- **unseen holdout (21,686 rows)**: `0.80491` roc-auc, `0.20736` pr-auc, `0.17330` logloss
- **rejected-class recall (default cut `0.0519`)**: `77.98%` recall on unseen holdout (`75.0%` recall gives `71.68%` approved recall and `73.34%` balanced accuracy)
- **dynamic questioning (unseen holdout, accuracy-first `max_risk=0.06`)**: `99.41%` agreement with asking all 8 questions, `5.41` mean / `5.0` median questions (3 questions on clear approvals, 5 to 8 on borderline/risky profiles), and `77.81%` rejected-class recall

full tables, model breakdown, public datasets, and autoencoder experiments are in [RESULTS.md](RESULTS.md).

## project structure & tests

- `server/creditbot/v3_model.py` : main stacked model loader
- `server/creditbot/` : scorer, dynamic policy, chat engine, batch csv scorer, audit log
- `pipeline/v3/` : training, external data builders, gpu autoencoders, stacking, dynamic policy, and export scripts
- `pipeline/predict.py` : cli csv scorer
- `presentation/` : overleaf-ready beamer slides (`slides.tex`) and figures
- `tests/` : 99 automated tests (`pytest tests/ -q`)
