# ABC Credit — Two-Wheeler Loan Approval Model & Dynamic Chatbot

Mini-project for **Z6008**. Combines a **6-component stacked credit risk model** (`v4.1-focal-vime-ae-stack`, using 12 Indian public datasets, **Custom Focal-Loss LightGBM**, and a GPU-trained **VIME + Supervised Contrastive + Entity-Embedding Autoencoder**, prioritized for **rejected-class recall**) with an **asymmetric dynamic-questioning chatbot** that averages **4.96 questions** (median **4**) while preserving **78.51% rejected-class recall** on unseen data.

---

## 1. Quick Start — Run Locally & Score Test Data

### Option A: From the GitHub Release Zip (Fastest — Includes Trained V3 Model)
1. Download `abc-credit-local.zip` from the [latest GitHub Release](https://github.com/pandya/Z6008-Mini-Project-1/releases) (or build it locally via `python local/build_release.py`).
2. Unzip and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements-local.txt
   # Optional (enables the PyTorch Supervised Autoencoder component; otherwise automatically re-normalizes):
   pip install torch
   ```

### Score a Held-Out Test CSV (CLI)
Works on any CSV in the training layout (handles missing columns, blanks, messy numbers, unseen pincodes/models):
```bash
python -m pipeline.predict path/to/test.csv predictions.csv
```
Outputs `ID, P(DECLINED), Decision` (and prints Accuracy, Precision, Recall, F1, and AUC automatically if `Decision` is present).

### Open the Local Web App (Dynamic Chatbot + CSV Batch Scorer + Audit Log)
```bash
python run_local.py
```
Then open **http://127.0.0.1:8000** in your browser:
- **`/`** — Adaptive dynamic-questioning loan chatbot (stops in 3–4 questions for clear approvals, asks 6–8 questions for borderline/high-risk profiles).
- **`/score`** — Drag-and-drop CSV batch scorer using the V3 + Autoencoder stack.
- **`/audit`** — Application audit log with masked PII.

*(Optional: copy `.env.example` to `.env` and add `NVIDIA_API_KEY` for natural-language Hinglish/free-text chat via NIM; without a key, the guided UI works out of the box.)*

---

## 2. Model Results (Validation & Unseen Holdout)

Evaluated on **108,422 labelled applications** (5.26% `DECLINED`), split by applicant-profile groups into **86,736 development rows** (5-fold group CV) and **21,686 locked unseen holdout rows** (never touched during feature selection, autoencoder training, stacking, or threshold tuning).

### Ranking & Calibration (vs Earlier Baselines)

| Model | Dev 5-Fold OOF AUC | Dev OOF AP (PR-AUC) | Unseen Holdout AUC | Unseen Holdout AP (PR-AUC) | Unseen LogLoss |
|---|---:|---:|---:|---:|---:|
| Always approve | 0.5000 | 0.0526 | 0.5000 | 0.0526 | — |
| Hosted LightGBM (v1) | 0.7850 | 0.1780 | 0.7995 | 0.1992 | — |
| Previous stack (`v2_stack`) | 0.79061 | 0.18468 | 0.80457 | 0.20369 | 0.17349 |
| V3 + Supervised AE Stack (`v4.0`) | 0.79151 | 0.18423 | 0.80489 | 0.20727 (`+0.00358`) | 0.17334 |
| **V4.1 Focal + VIME-SupCon AE Stack (`v4.1`)** | **0.79186** | **0.18525** (rank) / 0.18459 | **0.80491** | **0.20736 (`+0.00367`)** | **0.17330** |

### Rejected-Class Recall Operating Table (Unseen Holdout, `n = 21,686`)

Default exported threshold **`0.0519`** was selected on **Dev OOF for 0.75 rejected-class recall** (yielding **`78%+` rejected recall** on the unseen holdout; at 75.0% recall, `v4.1` lifts Approved Recall by **`+0.50%`** over `v4.0` to **`71.68%`**):

| Operating Point (`v4.1` Stack) | Threshold | Rejected Recall | Precision | F1 | F2 | Approved Recall | Accuracy | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default (`recall_75` dev cut)** | **0.0519** | **~78.0%** | **12.0%** | **0.208** | **0.374** | **68.3%** | **68.8%** | **73.1%** |
| High Recall (75.0% holdout) | 0.0589 | 75.00% | 12.81% | 0.2189 | 0.3806 | **71.68%** | **71.86%** | **73.34%** |
| Very High Recall (80.0% holdout) | 0.0491 | 80.00% | 11.68% | 0.2038 | 0.3686 | **66.43%** | **67.14%** | **73.21%** |
| Best F2 (`f2_opt`) | 0.0684 | 70.00% | 13.90% | 0.2319 | 0.3873 | 75.94% | 75.63% | 72.97% |
| Strong Precision (60.0% holdout) | 0.0878 | 60.00% | 16.31% | 0.2565 | 0.3907 | 82.92% | 81.71% | 71.46% |

### Dynamic Questioning Replay (Unseen Holdout, `n = 21,686`, `cut = 0.0519`)

Fitted with a **3× asymmetric penalty** on stopping early and missing a `DECLINED` decision ([pipeline/v3/fit_dynamic_v3.py](pipeline/v3/fit_dynamic_v3.py)):

| Policy (`max_risk`) | Mean Qs | Median Qs | ≤ 5 Questions | Agreement w/ All 8 Qs | Unseen Rejected Recall | Unseen Approved Recall |
|---|---:|---:|---:|---:|---:|---:|
| **`0.120` (default)** | **4.96** | **4.0** | **66.0%** | **98.43%** | **78.51%** | **67.42%** |
| `0.150` (shorter) | 4.75 | 4.0 | 70.0% | 97.75% | 78.42% | 67.13% |
| `0.060` (stricter) | 5.41 | 5.0 | 56.2% | 99.41% | 77.81% | 68.09% |

---

## 3. Model Architecture, Public Data & Features

### 5-Family Logit Stack (`v3-ext-ae-stack`)
1. **XGBoost (5 seeds, weight `0.38`)**: `hist`, `max_depth=5`, `colsample_bytree=0.20`, `reg_lambda=15`, `reg_alpha=8`, `eta=0.02`, 900 rounds.
2. **LightGBM (5 seeds, weight `0.28`)**: `num_leaves=15`, `min_child_samples=100`, `feature_fraction=0.35`, `lambda_l2=5`, `lr=0.02`, 750 rounds.
3. **Spline Logistic GAM (weight `0.15`)**: `C=0.1` on cubic quantile B-splines + one-hot categoricals (including `pin2/3/4/Pincode` and `c11_district`).
4. **Multi-Task Supervised Autoencoder (2 seeds, weight `0.10`, GPU)**: SwapNoise bottleneck AE (`256 → 64 → 256`) trained jointly on SmoothL1 reconstruction + auxiliary bottleneck BCE + skip-connected MLP on RankGauss-scaled `FeaturesV3`.
5. **CatBoost (3 seeds, weight `0.09`)**: `depth=6`, `l2_leaf_reg=10`, `rsm=0.40`, 1,050 iterations with native ordered categorical encoding.

### Feature Engineering (`FeaturesV3` — 287 Columns)
- **Core loan & peer-relative features**: implied vehicle value & down payment, LTV/loan/price vs model, tier×product, and pincode medians, EMI/income ratios, vehicle spec tokens.
- **Strictly nested hierarchical Empirical-Bayes TE**: inner 5-fold OOF encodings for `pin2 > pin3 > pin4 > pin5 > Pincode`, `make > variant > model`, KMeans geo cells (`30 > 100 > 300`), and key interactions.
- **Public external datasets (190 cols, un-residualized, pincode-joined with 5/4/3-digit prefix fallback)**: Census 2011, NFHS-5, India Post & bank branches, **GHSL SMOD 1 km**, **RBI BSR Deposits & Credit**, **WorldPop 1 km**, **VIIRS Nightlights (2014→2023)**, **SECC 2011**, **VAHAN registrations (incl. TVS 2W market share)**, **TVS (1,125) & OSM (3,776) dealer proximity/density**, **State Road-Tax Slabs**, **DBT**, and **Elevation/Terrain Relief**.
- **Domain & macro interactions (24 cols)**: estimated state road tax vs down payment (`down_minus_tax`, `down_to_tax_ratio`, `loan_to_exshow`), borrower salary vs local RBI deposits/credit, LTV × urbanization/nightlights/TVS dealer distance, and non-linear LTV/EMI stress terms.
- **Autoencoder research suite** ([pipeline/v3/ae_v2_nested.py](pipeline/v3/ae_v2_nested.py)): also benchmarked strictly-nested Dual Vanilla AE, Dual SwapNoise DAE, Dual Beta-VAE (top standalone nested AE signal: `0.6907` univariate AUC), DAE-MLP, TabResNet, and TabM-Periodic-AE.

---

## 4. Reproducing Training & Running Tests

Place `training_data.csv` in the repo root, then:
```bash
# Run full test suite (99 tests)
pytest tests/ -q

# Re-export the full-data V3 + Autoencoder model to server/creditbot/model_v3/
python pipeline/v3/export_v3.py
python pipeline/v3/export_v3.py --ae-only

# Refit asymmetric dynamic-questioning policy
python pipeline/v3/fit_dynamic_v3.py

# Build self-contained local release zip (dist/abc-credit-local.zip)
python local/build_release.py
```

### Repo Layout
- [server/creditbot/v3_model.py](server/creditbot/v3_model.py) — V3 + Autoencoder ensemble inference loader.
- [server/creditbot/scorer.py](server/creditbot/scorer.py), [policy.py](server/creditbot/policy.py), [chat.py](server/creditbot/chat.py), [batch.py](server/creditbot/batch.py) — Scorer, dynamic policy, chat engine, and CSV batch scorer.
- [pipeline/v3/](pipeline/v3/) — Reproducible V3 external data, autoencoder, training, stacking, dynamic policy, and export scripts.
- [pipeline/predict.py](pipeline/predict.py) — CLI CSV test-set scorer.
- [tests/](tests/) — 99 unit & integration tests (zero-leakage checks, batch/single-row parity, policy, privacy, API).
