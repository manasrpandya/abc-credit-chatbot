# ABC Credit loan approval chatbot: report

Live site: https://abc-credit-loans.vercel.app

## 1. Summary

The chatbot asks eight short questions and returns approve or decline with what influenced it. A trained LightGBM model makes the
decision on the hosted site, and a stack of LightGBM, CatBoost and a spline logistic regression makes it on localhost. A language model only helps with the conversation.

| What the brief asks for | Our choice | Measured |
|---|---|---|
| Time to complete, X | 3 minutes | 4.8 questions on average (8 at most), most answered with one tap or a short number |
| Response after final input, Y | 1 second | 530 ms median, 731 ms at the 95th percentile, 1,016 ms worst, over 25 runs on the hosted site |
| Fields asked | 8 answers fill 12 of the 15 input columns | Within noise of asking everything (0.785 vs 0.784 AUC) |
| Expected AUC | | About 0.79 |
| Logging | Every question, answer, feature value and score | Masked, and chained so that edits show up |

## 2. What we found in the data, and what we did

There are 108,422 applications, of which 5,698 (5.26%) were declined. The full exploration is in `notebooks/01_eda.ipynb`.

| Issue | Evidence | What we did and why |
|---|---|---|
| Empty last row | One row with no id, and a single space as its age | Dropped. This is the "blank-string age" |
| Class imbalance | Always approving scores 94.74% accuracy | Compared models on AUC and average precision, and set the cut-off from costs |
| Placeholder incomes | 1, 2, 25 and 100 appear often; 106 rows fall between 1 and 999 | Set to missing, with a flag. They aren't rupee amounts |
| Zero income | 626 rows: 601 students, 6 non-earners, 19 with blank employment | Kept, since this is a real value |
| Zero LTV | 65 rows | Impossible on a financed vehicle. Estimated from the loan and the model's usual price, with a flag |
| Ages above policy | 1,105 rows aged 61 to 69, declined 3.35% of the time vs 5.28% | The brief says 18 to 60, but these were clearly processed. Kept and flagged. The chatbot scores them and logs a policy flag |
| Broken text | 4 model names contain `â€“`, which is utf-8 read as cp1252 | Normalised, so any spelling in the hidden set still matches |
| Inconsistent labels | `125 CC DISC` and `125CC DISC` | Merged |
| Blank categories | 3 to 27 blanks in several columns | Tier, make, variant and product are filled from pincode or model, which fully determine them |
| Duplicates | 14 repeated profiles over 30 rows, 3 with conflicting decisions | Kept, but identical profiles always stay on one side of a split |
| High cardinality pincode | 13,999 values, 12,701 of them with under 20 rows | Reduced to 2 and 3 digit prefixes |

Two findings shaped the design:

- **Some fields fully determine others.** Model description determines make, variant and product, with no exceptions across 87 models.
  Pincode determines tier across 13,981 pincodes. So one answer can fill several columns.
- **Implied vehicle price is stable.** Loan divided by LTV stays within about 4% for a given model. The bot can suggest a price for the
  applicant to confirm, then calculate LTV from the price and down payment, which people can actually answer.

**What the label means.** `Decision` records what the lender decided, not whether anyone repaid. The model learns to repeat past
decisions, including any bias in them. It doesn't measure default risk directly.

## 3. Features

All features are built by one function (`server/creditbot/features.py`) used for training, for scoring a csv and for the live chat, so
training and serving can't drift apart.

- **Money:** implied vehicle value, down payment, loan to income
- **Relative to the vehicle:** price, LTV and loan compared with that model's median
- **Relative to the area:** LTV and income compared with the 3 digit pincode area's median, price level by postal region, area size
- **Decline rate encodings:** smoothed rates for pincode prefixes (each backing off to its parent level), model, variant, make, employment and others
- **Flags:** zero income, placeholder income, repaired LTV, age above policy

Interactions we tried, such as pincode by product and LTV band by model, stayed within noise, so we left them out. Full 6 digit
pincode rates added only 0.001 AUC. We dropped them, which also keeps single-applicant rates out of a public repo.

**Leakage controls.** These are the things we checked, most with tests in `tests/test_leakage.py`:

1. Label based encodings are out of fold. Each row is encoded by the other folds. For validation and test rows they're fit only on training rows.
2. Medians and other lookups take no labels, and are fit on training rows only.
3. `ID` and `Decision` aren't inputs. `ID` shows no clear trend against the outcome anyway.
4. Identical profiles never straddle a split.
5. **Shuffled label test:** with the labels randomly shuffled, the whole pipeline scores 0.50 and 0.49 AUC, about what pure chance gives. A leak would show up as a score above that.

## 4. Choosing the fields

We searched over questions, not columns, because a question is what costs the applicant time. Each step removes the question whose loss
hurt least (3 fold cross validation, LightGBM).

![AUC against number of questions](figures/questions_vs_auc.png)

| Questions | Removed | AUC | Avg. precision |
|---|---|---:|---:|
| 10 | none | 0.7842 | 0.177 |
| 9 | education | 0.7845 | 0.176 |
| 8 | income | 0.7844 | 0.178 |
| 7 | residence | 0.7846 | 0.177 |
| 6 | employment | 0.7837 | 0.176 |
| 5 | age | 0.7822 | 0.174 |
| 4 | active loans | 0.7789 | 0.169 |
| 3 | vehicle | 0.7710 | 0.163 |
| 2 | on-road price | 0.6972 | 0.118 |
| 1 | pincode | 0.6126 | 0.076 |

This order comes from removing questions one at a time, so "8 questions" in this table isn't the set we ask. Our final eight are vehicle,
on-road price, down payment, pincode, age, employment, income and active loans. We removed residence and education, and the final model
scored 0.785 in 5 fold cross validation.

- **Removed: gender** (a choice of principle, costing 0.0003 AUC), **education** and **residence** (no measurable loss).
- **Kept despite the numbers: employment and income.** Six questions would score about the same, and income adds almost nothing to
  predicting past decisions. We keep them because the brief lists employment and self-reported finances, and a lender needs them to judge
  affordability whatever the historical label says. It costs about 20 seconds. Removing them is a fair option if the shortest form is the only goal.
- **Why ask the price rather than use a catalogue price?** Asking keeps 0.0075 AUC, and it only takes one tap when the suggested price is right.

The flow is dynamic: the income question changes wording by employment type, students and non-earners skip it, the price question is prefilled from
the chosen vehicle, a message containing several answers can fill several steps, and anyone can change an answer before submitting.

## 5. Models

Five fold cross validation on the 80% development rows, with every label based step refit inside each fold.

| Model | AUC | Avg. precision |
|---|---:|---:|
| Logistic regression on the same features | 0.7751 | 0.165 |
| LightGBM with class weighting | 0.7850 | 0.176 |
| CatBoost | 0.7829 | 0.174 |
| **LightGBM (hosted)** | **0.7852** | **0.179** |
| LightGBM and CatBoost blend (localhost) | 0.7859 | 0.179 |

- **Feature engineering did more than model choice.** CatBoost on the 15 raw columns scored about 0.76 in an early single split, against about 0.785 here.
- **Class weighting didn't help ranking** and distorts probabilities, so we left it off and handled imbalance through the cut-off.
- **Monotonic constraints:** the model can't raise risk when the down payment rises. They cost nothing, and they keep the what-if slider believable.
- **Tuning isn't where the gains are.** Every tree model we tried lands between 0.78 and 0.79 in cross validation. The likely limit is the missing inputs, such as credit bureau data, and not the algorithm.

**Hosted vs localhost.** The hosted site runs the LightGBM above. LightGBM's trees are exported to JSON and walked in
plain python, and a test checks that scores and SHAP values match LightGBM exactly. That keeps the serverless function
small (CatBoost alone is 268 MB) and avoids the OpenMP dependency LightGBM needs on a Mac.

### The localhost model

For the release zip we searched further, always on the same development folds, with the locked rows only scored at
the end. The search covered seeds, feature sets and settings for LightGBM, CatBoost and XGBoost, and a few neural
networks. The neural networks never beat a plain spline logistic regression, which tells us the signal here is close
to additive. What we kept:

1. **Trees.** 5 LightGBM models on richer features: everything above, plus LTV against the pincode and against the
   tier and product median, a rough monthly payment against income, counts per pincode and model, and decline rate
   encodings for pincode prefixes of 2 to 6 digits (each shrunk toward the shorter prefix), make, variant and model,
   and pairs such as pincode area by product or model by LTV band. The encodings for training rows come from other
   folds inside the training rows, so no row sees its own label. Next to them, 5 CatBoost models that get the raw
   categories, pincode prefixes included, and encode them themselves. Each set of 5 is averaged, then the two are
   averaged on the logit scale.
2. **Linear.** A logistic regression (C = 0.1) on cubic splines of age, loan, LTV, income, price, numeric pincode and
   area counts, plus one-hot categories with rare levels pooled.
3. **Stack.** A logistic regression on the two logits, fitted on out-of-fold predictions: 0.75 × trees + 0.27 × linear + 0.07.

**Public facts about each pincode.** Late on we joined a table of public, label-free facts to every pincode:
its location and distances to towns and cities (GeoNames, India Post directory), how many pincodes and post offices
are nearby, the share of branch post offices, and its district's Census 2011 figures (urban share, literacy,
workers, household assets, banking), placed with the DataMeet 2011 district boundaries. Census columns that describe
protected groups (sex ratio, Scheduled Caste and Scheduled Tribe shares, female literacy) are left out, and what they
explain is taken out of the other census columns (section 8). The trees get all of these
as numbers, plus how the stated tier fits the district's urban share, and decline rates over cells of nearby pincodes
(k-means on the coordinates, 30, 100 and 300 cells, then the pincode), fitted out of fold like the other rates.
CatBoost also gets the census district and the cells as categories. In the linear part the census numbers made
things slightly worse (0.7839 against 0.7847 without them), so it only gets the district and the 300 cells as
categories. NFHS-5 district health figures were tried as well and added nothing (+0.00005 AUC, with a standard
error of 0.00013), and their copy has no clear licence, so they're left out. The table covers all 19,713 pincodes in
India. One that isn't in it takes the typical values of pincodes with the same first 5, 4 or 3 digits.

| Five fold cross validation | Before the pincode table | With all census columns | **With protected columns removed (used)** |
|---|---:|---:|---:|
| LightGBM part | 0.7864 | 0.7900 | 0.7892 |
| CatBoost part | 0.7840 | 0.7876 | 0.7867 |
| Trees | 0.7869 | 0.7902 | 0.7893 |
| Spline logistic | 0.7834 | 0.7847 | 0.7846 |
| **Stack** | **0.7877** | **0.7906** | **0.7900** |
| Stack, avg. precision | 0.181 | 0.185 | 0.184 |

Compared fold by fold, the table with every census column added 0.0029 AUC (standard error over the 5 folds
0.0004). With the protected columns removed it adds 0.0022 (standard error 0.0003, every fold better), 0.0021
average precision and 0.0005 lower log loss, so it keeps about three quarters of the gain. Seed to seed noise in a
5 seed LightGBM average is about 0.0003. The locked rows were scored once for the version we use, after these
decisions: 0.8045 AUC against 0.8038 without the table, and 0.204 average precision both times, a smaller gain
that the 21,686 rows can't really separate from zero.

So the stack is about 0.005 AUC over the hosted model in cross validation, and on the locked rows it's 0.805
against 0.800. Neither gender nor ID is an input. The cut-off is the one
where F1 for declines peaks on the stack's out-of-fold predictions, 12.5%, since we don't know which metric the hidden
set will be judged on (section 7 has the alternatives). Rounds for the tree models were fixed in the search and grow by
15 to 25% when a model is fitted on more rows. The model runs on the laptop without LightGBM installed, because its
trees are walked the same way as the hosted one's. `python -m pipeline.train_final` redoes all of it in about 50
minutes and writes `report/results/final_model.json`.

The chat never asks education or residence, so the stack sees those blank there. On the locked rows that costs
0.0005 AUC, and 98.7% of decisions stay the same.

## 6. The cut-off

Declined is the positive class. We chose the cut-off from a stated cost assumption, using calibrated out-of-fold predictions.

**Assumption: approving a bad case costs about 8 times as much as turning away a good one.** Rough working on the average loan of ₹89,000: losing about 60% of
principal is around ₹53,000, while net earnings on a good loan are perhaps ₹7,000 to ₹10,000, which gives 5 to 8 times. These are our assumptions and not ABC Credit's figures, so
the table below shows how the choice moves. Eight is also close to where F1 peaks on the development rows.

| Bad approval costs | Cut-off | Applicants declined | Recall | Precision | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 2x | 31.6% | 0.5% | 4.0% | 38.6% | 94.6% |
| 3x | 25.2% | 1.6% | 9.6% | 32.3% | 94.2% |
| 5x | 17.5% | 4.9% | 22.1% | 23.5% | 92.1% |
| **8x** | **11.5%** | **12.2%** | **41.4%** | **17.9%** | **86.9%** |
| 10x | 8.7% | 19.3% | 55.3% | 15.1% | 81.3% |
| 15x | 6.3% | 28.9% | 68.6% | 12.5% | 73.1% |

![Precision and recall across cut-offs](figures/threshold_tradeoff.png)

The business trade-off is plain here. At 11.5% the model declines about 12% of applicants, more than the 5.3% declined historically, and that's the price of catching 41% of the past declines.
An evaluator who weighs lost customers more heavily should prefer 5x, which declines about the same share as today.

**A note on process.** Our first run used 5x. After seeing those results, including on the test rows, we moved to 8x because the brief stresses recall on the declined class and the
development table shows 8x has the best F1. AUC doesn't depend on the cut-off, but the test rows did get a second look for this one setting, so we report both. The hidden set is the clean check.

## 7. Results on the locked test rows

21,686 rows, 1,140 of them declined. The ranges are 95% bootstrap intervals.

| | AUC | Avg. precision | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Always approve | 0.500 | 0.053 | 94.7% | 0% | 0% | 0 |
| **Hosted, 11.5% cut-off** | **0.7995** (0.788 to 0.812) | **0.199** | **87.6%** | **18.9%** | **41.1%** | **0.259** |
| Hosted at 5x, 17.5% cut-off | same | same | 92.5% | 24.6% | 20.6% | 0.224 |
| **Localhost stack, 12.5% cut-off (best F1)** | **0.8045** | **0.204** | **88.5%** | **19.7%** | **39.0%** | **0.262** |
| Localhost stack, 10.9% cut-off (8x cost) | same | same | 86.4% | 18.6% | 47.2% | 0.267 |
| Localhost stack, 54.9% cut-off (best accuracy) | same | same | 94.8% | 75% | 0.3% | 0.005 |

![Confusion matrix](figures/confusion_matrix.png)

**The fair number is 0.79, not 0.80.** This split turned out to be a kind one, a little above the 0.785 from cross validation. So we refit the
frozen pipeline on 8 other random 80/20 splits, which gave 0.786 to 0.798, with a mean of 0.790 and a standard deviation of 0.004.

**Accuracy is below the naive baseline on purpose.** Catching declines means flagging people, and most flagged people were approved in the past, since declines are rare. Precision of 19%
is still about 3.6 times the 5.3% base rate. Precision this low also means many applicants the model declines would have been approved historically, so a real deployment would want
human review for those cases.

The brief's wording describes accuracy, precision and recall as independent of any cut-off. That description fits AUC, not those metrics, so we report both.

## 8. Fairness

On the locked test rows, at the chosen cut-off:

| Group | Rows | Declined historically | Declined by model | Recall |
|---|---:|---:|---:|---:|
| Female | 5,109 | 5.3% | 11.2% | 43.3% |
| Male | 16,577 | 5.3% | 11.5% | 40.5% |
| Megapolis (A) | 133 | 2.3% | 3.0% | 0.0% |
| Megapolis (B) | 744 | 5.5% | 6.9% | 29.3% |
| Large metro | 262 | 5.0% | 3.0% | 23.1% |
| Metro | 535 | 4.1% | 5.6% | 27.3% |
| Urban | 1,207 | 5.5% | 9.7% | 35.8% |
| Semi-urban | 4,311 | 5.4% | 12.0% | 44.2% |
| Rural | 14,494 | 5.3% | 12.1% | 42.2% |

Gender isn't an input, and outcomes are close. **Location is the concern:** rural and semi-urban applicants are declined about 12% of the time against 3 to 7% in the largest
cities, despite similar historical rates in several tiers. This may reflect higher LTVs and the local decline rates that the pincode features pick up, but we haven't separated those effects. Some of the small
groups have few declines, so their recall is noisy. Before any real use, this gap needs a review.

### The localhost model and protected groups

The table above is for the hosted model. The localhost model also reads public facts about each pincode's district
(section 5), and some census columns describe who lives there rather than how people live. We treat those as
stand-ins for protected groups.

**What we removed.** The district's sex ratio, its Scheduled Caste share and its Scheduled Tribe share are not
features. Female literacy is removed too: it's measured for women only, and next to overall literacy it gives the
gap between women and men. The census has no religion column. Gender and ID were never inputs.

**What we did to the rest.** Removing a column isn't enough if the other columns carry it. So each remaining census
column (literacy, urban share, household assets and so on) was regressed on the three protected columns across all
19,713 pincodes, unweighted, with a straight line and a cubic spline for each, and only the leftover part is kept.
That uses no loan data, so the shipped pincode table is already in this form and nothing extra happens when scoring.
Afterwards no census column correlates with a protected one at all (below 0.01). We left the location columns
(coordinates, post offices, distances to towns) as they were. Cleaning those made things worse: a coordinate minus
a fitted share, next to the other location columns, gives the share back. A gradient boosted model predicting the
sex ratio of districts it never saw got R² 0.85 from cleaned location columns, against 0.72 from the raw ones.

**What that can't do.** Where someone lives still hints at who lives around them. The pincode number alone predicts
a district's sex ratio with R² 0.57, and the old model already had it, along with decline rates by pincode. The new
decline rates over cells of nearby pincodes follow the protected columns no more than the old pincode rates do
(R² 0.14 against 0.24 for the 2 digit rate). The protected columns explain only 4.2% of the variation in the
shipped model's score (4.0% for the old model, 4.6% before the cleaning). The district columns are kept in a
separate file, `pipeline/district_groups.csv.gz`, used only by the audit below. The model never sees them.

**The audit.** `python -m pipeline.fairness` compares the old stack (before the pincode table) with the shipped one,
each at its own best F1 cut-off (13.1% and 12.5%), on the development rows out of fold and on the locked test rows.
Applicant groups are by gender, from the data, and by fifths of the district's Scheduled Caste plus Scheduled Tribe
share and of its sex ratio. Gaps are the largest group minus the smallest, in percentage points. The approval gap
is demographic parity. The false decline gap (approved in the past, declined by the model) is equal opportunity,
since approval is what applicants want. Ranges are 95% bootstrap intervals.

| Groups | Past decline rate by group | Approval gap, old → shipped (dev) | Change (dev) | Approval gap, old → shipped (test) | False decline gap, old → shipped (dev / test) |
|---|---|---:|---:|---:|---:|
| Gender | 5.3% and 5.3% | 0.1 → 0.0 | −0.1 (−0.3 to 0.3) | 0.4 → 0.4 | 0.0 → 0.1 / 0.5 → 0.4 |
| SC/ST share fifths | 4.9% to 5.8% | 2.0 → 2.9 | +0.9 (0.4 to 1.2) | 2.6 → 2.6 | 2.0 → 2.6 / 2.5 → 2.5 |
| Sex ratio fifths | 4.3% to 6.2% | 5.9 → 6.7 | +0.8 (0.3 to 1.4) | 6.8 → 7.0 | 4.8 → 5.7 / 5.4 → 5.9 |

The shipped model on the locked test rows, by group:

| Group | Rows | Past decline rate | Approved by model | Past declines caught | False declines | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Female | 5,109 | 5.3% | 89.9% | 38.5% | 8.5% | 20.2% |
| Male | 16,577 | 5.3% | 89.5% | 39.1% | 8.9% | 19.6% |
| SC/ST share 0.8% to 15% | 4,265 | 5.2% | 88.6% | 44.1% | 9.6% | 20.2% |
| SC/ST share 15% to 20% | 4,365 | 5.3% | 91.0% | 34.2% | 7.6% | 20.2% |
| SC/ST share 20% to 23% | 4,342 | 5.7% | 88.7% | 40.2% | 9.6% | 20.3% |
| SC/ST share 23% to 32% | 4,252 | 5.1% | 91.2% | 35.9% | 7.4% | 20.8% |
| SC/ST share 32% to 99% | 4,462 | 5.0% | 88.6% | 40.3% | 9.9% | 17.5% |
| Sex ratio 767 to 909 | 4,297 | 6.1% | 87.1% | 42.8% | 11.0% | 20.2% |
| Sex ratio 909 to 943 | 4,250 | 4.7% | 91.9% | 34.5% | 6.8% | 20.0% |
| Sex ratio 943 to 963 | 4,344 | 5.4% | 87.2% | 50.9% | 10.6% | 21.4% |
| Sex ratio 963 to 992 | 4,257 | 6.0% | 87.6% | 38.0% | 10.8% | 18.3% |
| Sex ratio 992 to 1,140 | 4,538 | 4.2% | 94.1% | 24.9% | 5.1% | 17.5% |

(Sex ratio is women per 1,000 men. Every number is in `report/results/fairness.json`, with the development rows too.)

**The trade-off, stated plainly.** Between women and men the shipped model is as even as the old one. Across
districts it isn't quite. On the development rows its approval gaps are about 0.9 points wider than the old
model's, for both groupings. That's outside the bootstrap noise, and it stays when both models decline the same share
of applicants. On the locked test rows the change is within noise (0 and +0.2 points). Part of the spread is in the
data itself: past decline rates already differ between 4.3% and 6.2% across sex ratio fifths, and a sharper model
follows those differences more closely. Removing the protected columns barely moved the decisions (the first version
had the same gaps), so the wider gaps come from the area signal as a whole and not from those columns. We accepted
about 0.2 AUC points of extra accuracy at this cost and say so here. Anyone deploying this should watch these
gaps, and could close them with group-aware cut-offs or a fairness constraint if the business prefers that.

## 9. The chatbot

A language model runs the conversation and the trained model makes the decision. Each typed message takes three steps:

1. **Understand.** Nemotron Ultra (NVIDIA NIM) reads the message along with the recent conversation, and returns what it says as structured data: answers, corrections, a question, or a request for the decision.
2. **Act.** Plain code checks that each value actually appears in the message, runs the same validators as a typed answer, saves it and searches the vehicle list. When the applicant asks for their decision and nothing is missing, code calls the credit model. The decision is `probability >= cut-off`, and the language model can't reach it.
3. **Reply.** The language model writes the next message from exactly what step 2 did. So it can't claim a save that didn't happen, and code decides what's still missing.

Our first version let the language model call tools directly. With the smaller model it said "saved" without saving, filled in answers nobody gave, and lost track of the order. Splitting each turn into understand, act and reply, with code in the middle, fixed that.

- **Guards in step 2.** A value counts only if the applicant's own message contains it. The earlier conversation supports only the field that was just asked, so "70" means ₹70,000 for a price question but not elsewhere, and "29" answering the age question can't become a down payment. Agreeing to a suggested price needs an actual yes. Tests cover each guard, with the language model faked.
- **Model choice.** We wrote 12 hard replies from real test chats ("no" to a suggested price, "70", "3k i mean", Hinglish, "the comfort one", a side question). Nemotron Lightning (30B) read 8 of 12 correctly. Nemotron Ultra (550B) read 12 of 12 in each of three runs, at about 2 seconds a call, so the agent uses it, with Lightning as its fallback.
- **Side questions** are answered from a short list of true facts (no credit bureau check, how data is masked, no interest rate information) and the reasons each question is asked.
- **Explanation guard.** The worded summary after a decision is dropped for a fixed template if it contradicts the decision, mentions a number that isn't in the facts, or uses words like "guarantee". Any chat reply that mentions approval or decline before the result is blocked.
- **Prices that don't fit.** A price given before the exact model is known is checked again once it is. A "30k" Jupiter, which usually costs about ₹97,000 on-road, is cleared and asked again.
- **Bikes outside the data.** For a two-wheeler not in the training data, the chat looks up a rough on-road price (web search when a search key is set, otherwise the language model's estimate), saves the model as not listed and asks for the actual quote. The brief asks that unseen categories don't break the pipeline, and here the chat can still finish too.
- **Ages above 60.** The brief's policy covers 18 to 60, yet 1,105 training rows are above 60 and were clearly processed. So we score these applications, flag them in the log, and tell the applicant they're considered case by case and can explain their situation to the team.
- **Fallback.** Buttons, plain parsers and the scripted state machine still finish an application if NIM is down.
- **Why a result came out that way.** SHAP values from the model, grouped by answer and shown as plain reasons, under a disclaimer saying these are patterns in past decisions, not the formal reason or a statement of cause.
- **What-if slider.** Dragging the down payment re-scores with the same model, and applying with a new value creates a new logged decision.

### Asking fewer questions

The chat doesn't ask a fixed list of eight. After every answer it scores what it knows so far, and stops as soon as
the remaining answers are very unlikely to change the decision. Run it with `python -m pipeline.partial`.

- **Scoring with answers missing.** A second LightGBM is fitted on four extra copies of the training rows, each with a
  random set of questions hidden (from none to all, hidden as a whole question, so the vehicle hides make, variant
  and product too). A down payment is never known without its price, and a price can be known without the down
  payment. Rate features come from other folds, split by the original row, so no copy sees its own label. When every
  answer is known, the normal model is used, so full applications and the csv scores don't change. It stays
  calibrated with answers missing: on the locked rows, the mean predicted chance tracks the real decline rate within
  about half a point for every number of answers known, and AUC rises from 0.54 with one answer to 0.82 with all of them.
- **How settled is the decision.** A small tree model, fitted on out-of-fold predictions, estimates the chance that
  the decision on the answers so far differs from the decision with every answer. Its inputs are only the distance
  from the cut-off and which answers are known, so it works with any scorer that gives a probability for a partial
  application. It also gives that chance after each possible next question, and the chat asks whichever question
  lowers it most per question asked. The price and down payment are also weighed as a pair, since neither says much
  alone.
- **When to stop.** Once that chance is under 1% and the age is known (anyone under 18 has to be stopped).
  The applicant can still add any skipped answer from the review step.

Replayed on the 21,686 locked rows, one answer per question, with the answers taken from each row:

| Setting | Questions (mean, median, max) | Accuracy | Precision | Recall | F1 | Same as asking all |
|---|---|---|---|---|---|---|
| Ask everything | 8, 8, 8 | 87.6% | 18.9% | 41.1% | 0.259 | 100% |
| Stop below 0.5% | 5.0, 4, 8 | 87.7% | 19.0% | 41.1% | 0.260 | 99.95% |
| **Stop below 1% (used)** | **4.8, 4, 8** | **87.7%** | **19.0%** | **41.1%** | **0.259** | **99.93%** |
| Stop below 2% | 4.5, 4, 8 | 87.7% | 18.8% | 40.5% | 0.257 | 99.83% |
| Stop below 5% | 4.2, 3, 8 | 87.8% | 18.7% | 39.6% | 0.254 | 99.44% |
| Fixed order, stop below 1% | 5.3 | 87.7% | 19.0% | 41.1% | 0.260 | 99.94% |

At 1%, 15 of the 21,686 decisions differ from asking everything: one of them was right with every answer and
wrong early, the other 14 the other way round. So stopping early costs nothing measurable here, and the average
applicant answers 4.8 questions instead of 8. Choosing the question per applicant saves half a question over the
same stopping rule with the usual order. Without the age rule the average would be 4.0. Full numbers are in
`report/results/question_policy.json`.

**With the localhost model.** There the stack makes the call once every answer is in, so we replayed the same rows
with it (`python -m pipeline.partial --final`). The hosted rule still did well, 4.8 questions and 99.71% agreement,
but it decided partial applications at the hosted cut-off of 11.5% and lost 12 correct decisions. So we fitted the
stopping model again, with the stack's out-of-fold decisions as the target and 12.5% as the cut-off for every
decision, and set it to stop below 0.5%:

| Setting | Questions (mean, median) | Accuracy | F1 | Same as asking all | Right before, wrong now | Wrong before, right now |
|---|---|---|---|---|---:|---:|
| Ask all 8 | 8, 8 | 87.5% | 0.260 | 100% | | |
| Hosted rule, stop below 1% | 4.8, 4 | 87.7% | 0.261 | 99.71% | 12 | 50 |
| Refitted, stop below 0.2% | 5.3, 4 | 87.5% | 0.260 | 99.95% | 2 | 9 |
| **Refitted, stop below 0.5% (used)** | **5.1, 4** | **87.6%** | **0.260** | **99.88%** | **4** | **23** |
| Refitted, stop below 1% | 4.9, 4 | 87.7% | 0.261 | 99.77% | 6 | 43 |
| Refitted, stop below 2% | 4.7, 4 | 87.7% | 0.261 | 99.66% | 11 | 63 |

The first row has education and residence blank, as in the chat. Numbers are in `report/results/question_policy_final.json`.

## 10. Privacy and logging

- **Pincode** is cut to three digits in logs, including when typed into a free-text message.
- **PAN, Aadhaar, phone, email,** and names following "my name is" are removed before text is logged or sent to the language model. Plain names can't be spotted reliably, so we don't ask for one.
- **Callback numbers** are stored masked, with a keyed hash so repeats can be linked. A real deployment would need a separate secure contact store.
- **Log contents:** consent, each question, each answer with its source (button, typed or language model), rejected answers, language model calls, all feature values, probability, cut-off, decision, model version, timing, SHAP values and reasons.
- **Scored files:** a file sent to the Score a file page or `/api/score` isn't stored. The log gets one entry with the row count, the share declined and the metrics, never a row, an ID or a pincode.
- **Tamper evidence:** each row carries a hash of the previous one. A test confirms that an edit breaks the chain.
- **Stored in** Postgres on the hosted site and sqlite on localhost. The audit page needs a key on the hosted site.
- **Not masked:** age, income and vehicle, since the brief asks for every input and feature value to be logged. They aren't direct identifiers, but together they could narrow down a person, so access to the log has to stay restricted.

## 11. Latency, and our values of X and Y

Measured over 25 full applications on the hosted site, with the function in Singapore next to the database. The client was one machine connecting through Vercel's Cape Town edge, so applicants in India would see different network times.

| Step | Median | 95th percentile |
|---|---:|---:|
| Model scoring | 2.7 ms | 2.9 ms |
| Reasons (SHAP) | 183 ms | |
| Writing the log | 9.8 ms | 11.1 ms |
| All server work for a decision | 197 ms | 212 ms |
| **Final input to decision, at the client** | **530 ms** | **731 ms** |

The slowest of the 25 took 1,016 ms, just over target.

**Y = 1 second.** Median and 95th percentile are well inside it. Scoring alone takes under 3 ms, and most of what's left is the network. These runs were on a warm function. A cold start, or
the free database waking from sleep, can push a first request past a second (our first run after a deploy saw 3.1 s on the opening request), so the target applies to warm requests. Keeping an instance warm would close that gap in production.

Our first version took 1.4 seconds just to write the log, because it opened a new database connection each time. Reusing the connection brought that to about 10 ms.

Scoring doesn't wait on the language model. When the applicant asks for the decision in the chat, the language model first reads that request (about 2 seconds), then the model scores in the time above. With the decision button, there's no language model step at all. The worded summary is fetched after the decision is on screen. With the language model switched on:

| Step | Median | Slowest |
|---|---:|---:|
| One typed chat turn (understand, act, reply), over a 13-message hosted conversation | 3.2 s | 5.1 s |
| Worded summary, after the decision | 1.4 s | 4.5 s |
| Final input to decision | 528 ms | 680 ms |

All 8 summaries we checked passed the guard. Tapped buttons skip the language model, and so does a short typed
answer that the plain parser reads by itself ("560002", "32", "no", "35k"), which saves both language model calls,
3 to 5 seconds, on most turns after the first.

On localhost, without network, the code for a turn takes about 4 ms (median, 6 ms at the 95th percentile), including
scoring the answers so far and choosing the next question. A decision takes about 120 ms with the hosted model,
nearly all of it the SHAP reasons. With the localhost stack the score itself takes about 125 ms, the SHAP reasons
85 ms and the what-if search for a decline about 150 ms, so under 0.4 s in all. Scoring a 20,000 row csv with the stack
takes about 10 seconds (2.5 with the hosted model). The what-if search for a declined application now scores
all its down payment steps in one batch, and scoring a csv walks the trees with numpy, about 1.6 s for 5,000 rows.

**X = 3 minutes.** About five questions on average (eight at most) at 15 to 20 seconds each comes to well under 2 minutes for most first-time users, and up to 3 for the hardest cases. An automated run takes under 15 seconds, so nearly all the time is the person reading and answering. We haven't timed real applicants. The log records completion time for each session, so this can be checked once people use it.

## 12. Limitations

- The labels are past decisions, not repayment, so this can't claim to predict default.
- Precision is low. Most applicants the model flags were approved historically.
- The cost ratio is our assumption and should come from ABC Credit's own numbers.
- The location gap in section 8 hasn't been resolved. The localhost model leans on location even more, through the
  district census figures. The columns that describe protected groups are removed and cleaned out of the rest, but
  location still hints at them, and its approval gaps across district groups are about 0.9 points wider than the
  old model's in cross validation (section 8).
- The test rows were looked at a second time when we changed the cut-off (section 6).
- Ages above 60 are scored and flagged, pending clarity on the 18 to 60 policy.
- On localhost the reasons shown come from the hosted LightGBM's SHAP values, not from the stack that made the
  decision. The two make the same decision for about 95% of applicants, so the reasons there are a close guide rather
than exact.
- The stack isn't forced to be monotone in the down payment. The what-if slider evens that out around the applicant's
  own answer, so a bigger down payment never looks worse, but the raw score can move up by a fraction of a point.
- The brief gives no numeric benchmark, so we compared against the always-approve baseline and logistic regression.
