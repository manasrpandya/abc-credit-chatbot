# ABC Credit loan chatbot

A chatbot that takes a two-wheeler loan application in a short conversation, scores it with a trained
model and returns approve or decline straight away, along with what influenced the result.

Mini project for Z6008.

**Live site:** https://abc-credit-loans.vercel.app

## Contents

| Part | Where it is |
|---|---|
| Cleaning and preprocessing, data quality, encoding, feature selection | [pipeline/](pipeline), [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), report sections 2 to 4 |
| Trained model with reproducible training code | `python -m pipeline.train`, exported model in [server/creditbot/model](server/creditbot/model) |
| Chatbot: dynamic questions, model call, approve or decline, next steps, PII masking | the [live site](https://abc-credit-loans.vercel.app), [server/creditbot/chat.py](server/creditbot/chat.py), [privacy.py](server/creditbot/privacy.py) |
| Log of every input, answer, feature value and score | [audit.py](server/creditbot/audit.py), the `/audit` page (needs the key) |
| Predictions on the hold-out set | `python -m pipeline.predict test.csv predictions.csv`, ready for the file |
| Report: fields kept, data issues, model, metrics, latency, X and Y | [report/report.md](report/report.md) |
| Decision kept away from the language model | the decision is `probability >= cut-off` in [scorer.py](server/creditbot/scorer.py), tested in [tests/](tests) |

**X = 3 minutes, Y = 1 second.** A decision takes 530 ms (median), 731 ms at the 95th percentile, on the hosted site.


## How it works

A language model runs the conversation, and the trained model makes the decision. Every typed message goes through
three steps:

```
 applicant types ──► 1. UNDERSTAND   language model (Nemotron Ultra on NVIDIA NIM)
                        reads the message with the conversation so far and returns
                        what it says as data: answers, corrections, a question,
                        "show me my decision"
                              │
                              ▼
                     2. ACT          plain code
                        checks each value is really in the message, runs the same
                        validators as a typed answer, saves it, searches vehicles.
                        If the applicant asked for their decision and nothing is
                        missing, it calls the credit model:
                              │
                              ├──► LightGBM ► probability ≥ 11.5% ? declined : approved
                              │    (localhost: the stacked model, cut-off 12.5%)
                              │               + SHAP reasons, what-if, audit log
                              ▼
                     3. REPLY        language model
                        writes the next message from exactly what step 2 did,
                        and asks for the next missing detail in its own words
```

- **The decision never comes from the language model.** It can only signal that the applicant wants one. The result
  shown is the model's own output, and a reply that mentions approval or decline is blocked.
- **It can't invent answers.** A value is saved only if the applicant's message contains it. "70" can stand for ₹70,000
  only when the price is what was just asked, and "yes" to a suggested price needs an actual yes.
- **It reads context.** "no" to a suggested price, "3k i mean", "the comfort one", Hinglish ("25 hazaar", "koi loan nahi"),
  several answers in one message, and side questions all work.
- **Model choice.** On 12 tricky replies taken from real test chats, Nemotron Ultra read 12 of 12 right in three runs,
  against 8 of 12 for the smaller Nemotron Lightning. A turn takes about 3 to 5 seconds. The decision itself is under a
  second.
- **Bikes outside the data.** A two-wheeler that isn't in the training data (say a Honda Activa) can still apply. The chat
  looks up a rough on-road price, from a web search if `TAVILY_API_KEY` is set and otherwise from the language model, and
  then asks for the actual quote. Unseen models don't break scoring.
- **Ages above 60** are outside the stated policy. They're scored, flagged in the log, and told that such cases are
  considered one by one and that they can explain their situation to the team.
- **Fallback.** Buttons and a scripted state machine still work if NIM is down or the keys run out.

## Results

On a 20% test split that was kept locked during model selection (21,686 rows):

| | AUC | Avg. precision | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Always approve | 0.500 | 0.053 | 94.7% | 0% | 0% | 0 |
| Hosted model (LightGBM, cut-off 11.5%) | 0.799 | 0.199 | 87.6% | 18.9% | 41.1% | 0.259 |
| **Localhost model (stacked, cut-off 12.5%)** | **0.805** | **0.204** | **88.5%** | **19.7%** | **39.0%** | **0.262** |

Precision, recall and F1 are for the declined class. The localhost model is the one we'd use for the hidden test set.
In 5 fold cross validation on the development rows it scores 0.790 AUC, against 0.785 for the hosted one. That split turned out to be a kind one: refitting on 8 other random
splits gave AUCs of 0.786 to 0.798, so about **0.79** is the fair number to expect on new data. With shuffled labels the
pipeline scores 0.50, so nothing is leaking.

### The localhost model

We tried a lot of models on the development rows (more LightGBM and CatBoost settings, XGBoost, several neural
networks) and kept the simplest mix that helped:

- **Trees:** 5 LightGBM models with decline rate encodings fitted out of fold (pincode prefixes from 2 to 6 digits,
  cells of nearby pincodes, make, variant and model, and pairs such as pincode area by product), and 5 CatBoost
  models that encode the categories themselves, census district included. Both also get public facts about the
  pincode's area (see [Public data about pincodes](#public-data-about-pincodes)). Each set is averaged, then the two
  are averaged on the logit scale.
- **Linear:** a logistic regression on cubic splines of the numbers and one-hot categories, including pincode prefixes,
  the census district and the area cell.
- **Stack:** a logistic regression on the two logits, fitted on out-of-fold predictions: 0.75 × trees + 0.27 × linear.

| On the locked test rows | AUC | Avg. precision |
|---|---|---|
| LightGBM part | 0.803 | 0.204 |
| CatBoost part | 0.803 | 0.200 |
| Trees (both) | 0.804 | 0.204 |
| Spline logistic | 0.798 | 0.190 |
| **Stack** | **0.805** | **0.204** |

The two parts are different enough (the linear one has no trees at all) that stacking adds a little. The gain over
the hosted model is small, about 0.005 AUC, and we know the metric used on the hidden set isn't given, so we
picked the cut-off where F1 on the declined class peaks in cross validation, **12.5%**. For reference:

| Cut-off rule (chosen on development rows) | Cut-off | Accuracy | Precision | Recall | F1 | Declined |
|---|---|---|---|---|---|---|
| **Best F1 (used)** | **12.5%** | **88.5%** | **19.7%** | **39.0%** | **0.262** | **10.4%** |
| Lowest cost, a bad approval 8x a lost customer | 10.9% | 86.4% | 18.6% | 47.2% | 0.267 | 13.4% |
| Best accuracy | 54.9% | 94.8% | 75% | 0.3% | 0.005 | 0.02% |

(Locked test rows.) Best accuracy is just "approve almost everyone", which is why we don't use it.

**The area facts.** The pincode table below, with the columns about protected groups taken out (see
[Fairness](#fairness)), adds about 0.002 AUC in cross validation: 0.7900 against 0.7877 for the same stack without
it, better on all 5 folds (+0.0022, with a fold to fold standard error of 0.0003), with average precision and log
loss better too. The full table, protected columns included, gave 0.7906, so the cleaning costs about a quarter of
the gain. On the locked test rows the gain is smaller, 0.8045 against 0.8038 AUC, with average precision level and
F1 at the chosen cut-off a little lower (0.262 against 0.266), all within what that split can tell apart. We kept it
because the cross validation was clear, and we scored the test rows only once, after deciding.
`python -m pipeline.train_final` rebuilds all of this, and the numbers are in
[report/results/final_model.json](report/results/final_model.json).

The full reasoning is in [report/report.md](report/report.md), and the data exploration is in
[notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## What we believe are the differentiators here

- **It's a real chat.** People can type the whole thing in one go, in English or Hinglish, such as "Jupiter 125, 98 hazaar
  on road, 20k down, I run a dukaan". Plain parsers handle short answers, and a language model reads longer ones. The
  side panel fills several fields from one message. Buttons are there only as shortcuts.
- **Answers are checked, not trusted.** Anything the language model pulls out goes through the same validators as typed
  input, and it's kept only if the message actually mentions that topic.
- **Reasons come from the model itself.** TreeSHAP values, grouped by question, under a disclaimer.
- **What-if slider.** Drag the down payment and the real model re-scores live.
- **It asks only what it needs.** After each answer it scores what it knows and asks the question that best settles
  this applicant's decision, then stops once the rest has under a 1% chance of changing it. That's 4.8 questions on
  average instead of 8, with the same accuracy (see [Asking fewer questions](#asking-fewer-questions)).
- **Score a whole file.** The Score a file page, `/api/score` and `python -m pipeline.predict` all take a csv in the
  training layout and give back predictions, plus accuracy, F1, AUC and a confusion matrix if it has a Decision column.
- **Tamper-evident log.** Each row hashes the previous one, so an edited entry breaks the chain.
- **A stronger offline version.** The release zip runs a bigger model on your own machine: LightGBM and CatBoost
  blended, then stacked with a spline logistic regression. It's also what scores files there.

## Choosing the questions

We dropped one question at a time and measured the loss in AUC with grouped cross-validation. Down payment and pincode
carry most of the signal. All eight questions score 0.784. Six would score almost the same, but we keep employment and
income as asked in the requirements. Gender would add 0.0003 AUC, so it's left out, credits to the Responsible AI course. additionally, residence and education were dropped.

![questions vs auc](report/figures/questions_vs_auc.png)

## Asking fewer questions

Every applicant gets their own sequence. A second LightGBM, fitted on copies of the rows with random questions hidden,
scores any partial application, and a small model estimates the chance that the answers still missing would flip
the decision. The chat asks the question that lowers that chance most and stops once it's under 1% (the age is always
asked, for the 18+ rule). Replayed on the locked test rows with each row's own answers:

| Setting | Questions, mean (median) | Accuracy | F1 (declined) | Same decision as asking all |
|---|---|---|---|---|
| Ask all 8 | 8 (8) | 87.6% | 0.259 | 100% |
| **Stop below 1% (used)** | **4.8 (4)** | **87.7%** | **0.259** | **99.93%** |
| Stop below 5% | 4.2 (3) | 87.8% | 0.254 | 99.44% |

The setting is `CREDITBOT_MAX_RISK` (default 0.01), and `CREDITBOT_ASK_ALL=1` goes back to asking everything. The
applicant can still add a skipped answer before the decision. Details in section 9 of the report, and
`python -m pipeline.partial` refits it (about 10 minutes on 2 threads).

On localhost the stacked model makes the final call, so the stopping rule was fitted again against its decisions
(`python -m pipeline.partial --final --refit`), and stops below 0.5% there. Same replay, stacked model:

| Setting | Questions, mean (median) | Accuracy | F1 (declined) | Same decision as asking all |
|---|---|---|---|---|
| Ask all 8 | 8 (8) | 87.5% | 0.260 | 100% |
| Hosted rule as it was, stop below 1% | 4.8 (4) | 87.7% | 0.261 | 99.71% |
| **Refitted, stop below 0.5% (used)** | **5.1 (4)** | **87.6%** | **0.260** | **99.88%** |
| Refitted, stop below 1% | 4.9 (4) | 87.7% | 0.261 | 99.77% |

With the refitted rule 27 of 21,686 decisions differ from asking everything: 4 were right with every answer and
wrong early, 23 the other way round. The chat never asks education or residence, so these numbers have them blank,
which is why "ask all 8" sits a bit off the table above (0.804 AUC instead of 0.805).

## Choosing the cut-off

Our assumption is that a bad approval costs about 8 times as much as a lost customer, and picked the cut-off with the lowest total
cost on out-of-fold predictions (11.5%). The ratio is an assumption, and this is how the choice moves with it:

| A bad approval costs | Cut-off | Declined | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| 2x a lost customer | 31.6% | 0.5% | 4.0% | 38.6% | 94.6% |
| 3x | 25.2% | 1.6% | 9.6% | 32.3% | 94.2% |
| 5x | 17.5% | 4.9% | 22.1% | 23.5% | 92.1% |
| **8x (chosen)** | **11.5%** | **12.2%** | **41.4%** | **17.9%** | **86.9%** |
| 10x | 8.7% | 19.3% | 55.3% | 15.1% | 81.3% |
| 15x | 6.3% | 28.9% | 68.6% | 12.5% | 73.1% |


![threshold trade-off](report/figures/threshold_tradeoff.png)

## Data issues and what we did

| What was found | Our Soluition |
|---|---|
| One fully empty row at the end | Dropped |
| Placeholder incomes like ₹1, ₹2, ₹25, ₹100 | Treated as missing |
| 65 rows with LTV = 0 | Estimated from loan amount and the model's usual price |
| 1,105 applicants above the stated age limit of 60 | Kept and flagged, though they were otherwise clearly processed |
| Broken characters and spelling variants in model names | Normalised |
| Blank tier, make, variant and product cells | Filled from the pincode or model, which determine them |
| About 14,000 pincodes, most with under 20 rows | Smoothed target encoding on 2 and 3 digit areas, fitted out of fold |

## Public data about pincodes

The localhost model also looks up each pincode in a small table of public facts about its area,
[server/creditbot/data/pincodes.csv.gz](server/creditbot/data/pincodes.csv.gz) (about 0.9 MB, 19,713 pincodes, every
one in India rather than only those in the training file). Nothing in it comes from the loan data. It's built from:

- **Census of India 2011** district tables (population, urban share, literacy, workers, household assets, banking),
  joined to pincodes through the Census 2011 district boundaries from [DataMeet](https://github.com/datameet/maps),
  licensed CC BY 2.5 India.
- **GeoNames** postal codes and towns over 15,000 people ([geonames.org](https://www.geonames.org)), CC BY 4.0.
- **India Post** all India pincode directory, published on data.gov.in under the Government Open Data License India:
  post office counts, the share of branch offices, and coordinates.

From these come the location, distances to the nearest towns and cities, how many pincodes and post offices lie
nearby, and cells of nearby pincodes (k-means on the coordinates). A pincode that isn't in the table takes the typical
values of pincodes sharing its first 5, 4 or 3 digits, and a blank one is left blank. The district's sex ratio,
Scheduled Caste and Scheduled Tribe shares and female literacy are not in the table, and the other census columns
have had what those explain taken out (see [Fairness](#fairness)). `python -m pipeline.places`
rebuilds the file from the full joined table. We also tried NFHS-5 district health figures, which added nothing we
could measure, and their copy has no clear licence, so they're not used.

## Fairness

**Hosted model.** On the locked test rows, gender isn't an input and both groups are close: women 11.2% declined by
the model and 43% recall, men 11.5% and 40%. Location is an input, and rural and semi-urban applicants get declined
about 12% of the time against 3 to 7% in the big cities, despite similar historical rates. We haven't resolved that
gap, and the report discusses it.

**Localhost model.** It also reads Census 2011 facts about the applicant's district, and a few of those describe who
lives there rather than how people live. What we did:

- **Removed** the district's sex ratio, Scheduled Caste share and Scheduled Tribe share, since they stand in for
  protected groups, and female literacy, which is measured for women only and with overall literacy gives the gap
  between women and men. There's no religion column. Gender and ID were never inputs.
- **Cleaned the rest.** Each other census column was regressed on the three protected columns across all pincodes
  (a straight line plus a spline) and only the leftover part is kept, so none of them correlates with a protected
  column any more. This uses no loan data, so the shipped table is already cleaned. Location columns stay as they
  are, because cleaning coordinates turned out to leak the shares back in.
- **Kept the protected columns for checking only.** They sit in a separate file,
  [pipeline/district_groups.csv.gz](pipeline/district_groups.csv.gz), which only the audit reads. A test checks that
  no such column is a model feature.

`python -m pipeline.fairness` audits the decisions at the cut-off, comparing the stack from before the pincode
table ("old") with the shipped one. Gaps are the largest group minus the smallest, in percentage points; the approval
gap is demographic parity, and the false decline gap (approved in the past, declined by the model) is equal
opportunity. Dev is out of fold on the development rows, test is the locked rows.

| Groups | Past decline rate | Approval gap, dev: old → shipped | Approval gap, test: old → shipped | False decline gap, dev: old → shipped |
|---|---|---:|---:|---:|
| Gender | 5.3% and 5.3% | 0.1 → 0.0 | 0.4 → 0.4 | 0.0 → 0.1 |
| District SC/ST share, fifths | 4.9% to 5.8% | 2.0 → 2.9 | 2.6 → 2.6 | 2.0 → 2.6 |
| District sex ratio, fifths | 4.3% to 6.2% | 5.9 → 6.7 | 6.8 → 7.0 | 4.8 → 5.7 |

**The trade-off.** The shipped model treats women and men as evenly as the old one. Across district groups its
approval gaps are about 0.9 points wider on the development rows, which is more than noise, and within noise on the
locked test rows. Part of the spread is already in the past decisions, whose decline rates range from 4.3% to 6.2%
across sex ratio fifths. Location still hints at who lives in an area, as the pincode always did. We chose the
extra 0.002 AUC and say so openly here; per group rates, recall, precision and bootstrap ranges are in
[report/results/fairness.json](report/results/fairness.json) and section 8 of the report.

## Run it on your own machine

This is the stronger model, and it needs python 3.10 to 3.13 but no node.

1. Download `abc-credit-local.zip` from the [releases page](https://github.com/manasrpandya/abc-credit-chatbot/releases/latest) and unzip it.
2. **Mac or Linux:** open a terminal in the folder and run `sh start_mac_linux.sh`.
   **Windows:** double click `start_windows.bat`.
3. It sets itself up on the first run (a few minutes), then opens http://127.0.0.1:8000.

To turn on the language model, copy `.env.example` to `.env` and paste up to three NIM keys. It works fine without them.

## Working from source

Mac and Linux:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-train.txt
```

Windows:

```bat
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-train.txt
```

On a Mac, training also needs `brew install libomp` because of LightGBM. The app itself doesn't, since it walks the exported
trees in plain python.

Then, with `.venv/bin/python` (or `.venv\Scripts\python`) as `python`:

```sh
python -m pytest tests                 # no csv needed
python -m pipeline.search_fields       # which questions are worth asking
python -m pipeline.train               # compare models, evaluate, export the hosted model
python -m pipeline.train_final         # the localhost model, about 50 minutes on 4 threads
python -m pipeline.partial             # partial answers model and question policy
python -m pipeline.partial --final --refit && python -m pipeline.partial --save-final 0.005
python -m pipeline.stability           # repeat on other splits, shuffled label check
python -m pipeline.figures             # charts for the report
python -m pipeline.site_data           # numbers for the site
python notebooks/build_eda.py          # rerun the notebook
```

To build the site (needs node), run `npm install` and `npm run build` in `web`. After that `python run_local.py` serves
the whole thing, or use `npm run dev` in `web` next to `uvicorn main:app --app-dir server` while working on it.

## Scoring a new file

```sh
python -m pipeline.predict test.csv predictions.csv            # stacked model, if model_local has it
python -m pipeline.predict test.csv predictions.csv --hosted   # the smaller hosted model
```

The output has `ID`, `P(DECLINED)` and `Decision` for every row, in the input order. The input has the same columns as
the training file. Columns can be in any order or case, missing, or extra, and blank cells, unseen categories,
semicolons and Windows line endings are all fine, and so are amounts written like "1,20,000" and text where a number
should be (read as blank). If it has a `Decision` column, accuracy, precision, recall, F1 and AUC are printed. Rows
missing a whole answer (no age, say) are scored by the partial-answer model. With the stacked model 20,000 rows take
about 10 seconds on a laptop, 2.5 with the hosted one.

The same is on the site under **Score a file** (upload, download the predictions, see the metrics), and as an api:

```sh
curl --data-binary @test.csv "http://127.0.0.1:8000/api/score?format=csv" -o predictions.csv
```

Without `?format=csv` it returns json with the summary and the csv. Uploaded files aren't kept, and the audit log
records only the counts and metrics.

### Plugging in another model

[scorer.py](server/creditbot/scorer.py) uses the full model whenever every answer is known. A different model can take
that place without other changes: any object with `batch_probability(rows)` returning P(DECLINED) per row and a
`threshold`, where `rows` maps each training column to a list of raw values. Name it in `CREDITBOT_FULL_MODEL` as
`package.module:name`. The chat, the file scoring and the api all go through it. The localhost model
([final_model.py](server/creditbot/final_model.py)) plugs in exactly this way.

## What's where

```
pipeline/    field search, training, evaluation, scoring a csv
server/      the api, chat flow, masking, audit log, tree scorer and the exported model
web/         the site (next.js, exported as static files)
notebooks/   data exploration
report/      the report, figures and the raw result files
tests/       scorer parity, leakage checks, masking, the chat flow
local/       start scripts and the release builder
```

Keys and secrets stay in `.env`, which is ignored.
