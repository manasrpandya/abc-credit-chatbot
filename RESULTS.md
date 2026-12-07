# full model details & results

detailed breakdown of the stacked credit risk model, public datasets, autoencoder suite, and dynamic questioning policy.

## 1. dataset & split

- 108,422 labelled two-wheeler loan rows (`5,698` declined = `5.26%`, `102,724` approved = `94.74%`). `ID` and `Gender` are dropped.
- grouped by applicant profile so near-duplicates never span train and test:
  - **dev (validation)**: 86,736 rows (80%), 5 stratified group folds. all feature selection, target encoding, scaling, autoencoder training, stack weights, and thresholds are fitted on dev oof only.
  - **unseen holdout**: 21,686 rows (20%), locked during development and used only for final reporting.

## 2. features & public external data (287 columns)

- **core loan & peer features**: implied vehicle value & down payment, ltv/loan/price relative to model, tier x product, and pincode medians, emi/income ratios, vehicle description tokens.
- **nested hierarchical target encoding**: inner 5-fold oof empirical-bayes rates for `pin2 > pin3 > pin4 > pin5 > Pincode`, `make > variant > model`, kmeans geo cells (`30 > 100 > 300`), and key pairs (`pin3 x prod`, `pin3 x ltv_band`, `model x ltv_band`, `tier x prod`).
- **public indian datasets (190 pincode-mapped cols, with 5/4/3-digit prefix fallback)**:
  - census 2011 district socio-economics & household assets, nfhs-5 health/education, india post & bank branches, distances to cities/towns/state capitals
  - ghsl smod 1 km settlement/urbanization shares (`1/5/15 km`)
  - rbi bsr district deposits & bank credit (per capita, cd ratio, growth, occupation shares)
  - worldpop 1 km population density (`1/5/15 km` + peak ratio)
  - viirs nightlights (2023 radiance + 2014 to 2023 growth + lit share)
  - secc 2011 rural household indicators (31 cols)
  - vahan vehicle registrations (2w/moped/car shares + tvs motor 2w market share)
  - dealer proximity/density from 1,125 tvs dealers and 3,776 osm motorcycle dealers
  - state two-wheeler road-tax slabs (`<60k`, `60k-100k`, `>100k`)
  - direct benefit transfer (dbt) per capita & per transaction
  - terrain elevation & 3 km relief
- **domain & macro interactions (24 cols)**: estimated state road tax vs down payment (`down_minus_tax`, `down_to_tax_ratio`, `loan_to_exshow`), salary vs local rbi deposits/credit, ltv x nightlights/urbanization/tvs dealer distance, non-linear ltv & emi stress terms.

## 3. model architecture & autoencoder suite

### stacked ensemble components

| component | weight | details |
|---|---:|---|
| xgboost (5 seeds) | 0.29 | `hist`, depth 5, colsample 0.20, reg_lambda 15, reg_alpha 8, eta 0.02, 900 rounds |
| custom focal-loss lightgbm (5 seeds) | 0.19 | analytic focal loss (`gamma=2.0, alpha=0.65`), 15 leaves, min_child 100, lr 0.02, 750 rounds |
| vime + supcon + entity-emb autoencoder (3 seeds, gpu) | 0.15 | self-supervised vime masked ae (`512 -> 256`, swapnoise `p=0.25`) + categorical entity embeddings + residual head trained with bce + focal + supervised contrastive loss |
| lightgbm (5 seeds) | 0.14 | bce, 15 leaves, min_child 100, feature_fraction 0.35, lambda_l2 5, lr 0.02, 750 rounds |
| catboost (3 seeds) | 0.12 | depth 6, l2 10, rsm 0.40, 1050 iterations, native ordered categorical encoding (14 cats incl. pincode & district) |
| spline logistic gam | 0.11 | `C=0.1`, cubic quantile b-splines + one-hot categories incl. pincode prefixes & census district |

### individual model performance (5-fold dev oof)

| model | dev auc | dev ap (pr-auc) | approved recall @ 75% rej recall |
|---|---:|---:|---:|
| spline logistic gam | 0.78433 | 0.17691 | 66.65% |
| supervised contrastive ae (gpu) | 0.78525 | 0.17763 | 67.77% |
| vime masked ae (gpu) | 0.78585 | 0.17860 | 68.01% |
| catboost (native cats, 5 seeds) | 0.78785 | 0.18133 | 67.35% |
| **vime + supcon + entity-emb ae (gpu)** | **0.78807** | 0.17773 | **68.20%** |
| lightgbm (bce, 5 seeds) | 0.79104 | 0.18344 | 68.04% |
| custom focal-loss lightgbm (5 seeds) | 0.79101 | 0.18367 | 68.12% |
| xgboost (hist) | 0.79143 | 0.18310 | 68.27% |
| **final stacked ensemble** | **0.79186** | **0.18525** (rank) / 0.18459 | **68.00%** |

in addition, strictly-nested multi-scale dual autoencoders (approved-only vs declined-only vanilla ae, swapnoise dae, and beta-vae) produced standalone anomaly signals up to `0.6907` univariate auc (`gdae_pc6`) and `0.6730` (`ddae_mae_lrat`).

## 4. unseen holdout metrics (`n = 21,686`)

- **roc-auc**: `0.80491`
- **pr-auc (ap)**: `0.20736` (nearly 4x the 0.0526 base rate)
- **logloss**: `0.17330`

### rejected-class recall operating frontier (unseen holdout)

| target rejected recall | threshold | precision | f1 | f2 | approved recall | accuracy | balanced acc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50.0% | 0.1046 | 17.89% | 0.2635 | 0.3679 | 87.26% | 85.30% | 68.63% |
| 60.0% | 0.0878 | 16.31% | 0.2565 | 0.3907 | 82.92% | 81.71% | 71.46% |
| 70.0% | 0.0684 | 13.90% | 0.2319 | 0.3873 | 75.94% | 75.63% | 72.97% |
| **75.0%** | **0.0589** | **12.81%** | **0.2189** | **0.3806** | **71.68%** | **71.86%** | **73.34%** |
| **78.0% (default dev cut)** | **0.0519** | **12.02%** | **0.2083** | **0.3740** | **68.28%** | **68.84%** | **73.13%** |
| 80.0% | 0.0491 | 11.68% | 0.2038 | 0.3686 | 66.43% | 67.14% | 73.21% |
| 85.0% | 0.0401 | 10.68% | 0.1897 | 0.3553 | 60.54% | 61.82% | 72.77% |

## 5. dynamic questioning policy replay (unseen holdout, `cut = 0.0519`)

lightgbm flip-risk policy trained with a 3x asymmetric penalty on stopping early and missing a `DECLINED` decision:

| `max_risk` | mean questions | median | <= 5 questions | agreement w/ all 8 | unseen rejected recall | approved recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.040 | 5.74 | 6.0 | 48.2% | 99.73% | 77.98% | 68.23% |
| **0.060 (default)** | **5.41** | **5.0** | **56.2%** | **99.41%** | **77.81%** | **68.09%** |
| 0.080 | 5.23 | 4.0 | 60.3% | 99.06% | 77.89% | 67.86% |
| 0.120 (shorter) | 4.96 | 4.0 | 66.0% | 98.43% | 78.51% | 67.42% |

## 6. reproducing training

place `training_data.csv` in the repo root:

```bash
pytest tests/ -q
python pipeline/v3/export_v3.py
python pipeline/v3/export_v41_addons.py --focal
python pipeline/v3/export_v41_addons.py --vime
python pipeline/v3/fit_dynamic_v3.py
python local/build_release.py
```
