# Foundation model on the 10k bank dataset: predicting default within 12 months

> pragmatiq is an independent implementation inspired by the PRAGMA paper
> (arXiv 2604.08649) and is not affiliated with or endorsed by Revolut.

We turned 12 raw bank tables (10,000 customers, Oct 2025 to Sep 2028) into a pretrained
pragmatiq foundation model and used its customer embeddings to predict who reaches 90+ days
past due in the 12 months after a cut date. On their own, the embeddings reach ROC-AUC 0.80.
Added to a handful of raw-table features, they lift ROC-AUC from 0.86 to 0.89. With only 42
defaulters every range is wide, so read the numbers as indicative.

**Full write-up:** [docs/Foundation_Model_Default_Prediction_Report.docx](docs/Foundation_Model_Default_Prediction_Report.docx).
Figures are in [results/figures](results/figures), terminal screenshots in
[results/screenshots](results/screenshots) (captured text in [results/terminal](results/terminal)),
and all metrics in [results/summary.json](results/summary.json).

![ROC-AUC by features and model](results/figures/auc_by_model.png)

## Results

Task: 9,246 customers, 42 new defaulters (0.45%). PR-AUC at chance is 0.0045; recall in the
top 5% at chance is 0.05. Stratified 5-fold cross-validation, pooled out-of-fold scores, 95%
ranges from 1,000 bootstrap resamples (seed 0). The last column repeats the cross-validation
over 5 seeds.

| Features | Model | ROC-AUC | PR-AUC | Recall in top 5% | ROC-AUC, 5 seeds |
| --- | --- | --- | --- | --- | --- |
| **Embeddings + raw features** | **Logistic regression** | **0.885 [0.823-0.932]** | 0.084 [0.036-0.166] | **0.548 [0.389-0.692]** | **0.890 ± 0.007** |
| Embeddings + raw features | LightGBM | 0.855 [0.799-0.903] | 0.036 [0.016-0.106] | 0.286 [0.150-0.429] | 0.854 ± 0.019 |
| Embeddings + raw features | MLP | 0.757 [0.669-0.840] | 0.062 [0.026-0.141] | 0.357 [0.219-0.500] | 0.760 ± 0.034 |
| Raw features only | LightGBM | 0.862 [0.809-0.907] | 0.044 [0.021-0.110] | 0.357 [0.182-0.500] | 0.875 ± 0.014 |
| Raw features only | Logistic regression | 0.853 [0.779-0.911] | 0.071 [0.030-0.142] | 0.524 [0.373-0.667] | 0.858 ± 0.010 |
| Embeddings only | Logistic regression | 0.802 [0.744-0.855] | 0.017 [0.010-0.032] | 0.190 [0.073-0.317] | 0.800 ± 0.010 |
| Embeddings only | LightGBM | 0.756 [0.693-0.811] | 0.011 [0.007-0.021] | 0.143 [0.046-0.257] | 0.753 ± 0.017 |
| Embeddings only | MLP | 0.532 [0.445-0.613] | 0.005 [0.004-0.009] | 0.095 [0.019-0.196] | 0.593 ± 0.061 |

How to read it:

- The embeddings carry real signal. Alone, logistic regression reaches 0.80, slightly above the
  reference fm_t4 in notebook 04 (0.76 to 0.79). Added to the raw features, they raise ROC-AUC
  from 0.858 to 0.890 (both averaged over 5 seeds), with no overlap in the seed ranges. The
  bootstrap ranges do overlap.
- The raw features are 14 simple pre-cut summaries: maximum days past due (overall and in the
  last 6 months), share of snapshots with any days past due, missed instalments, overdue amount,
  utilisation, whether the customer has a credit card, bureau and internal credit scores, AUM,
  number of products, transaction count, decline rate and insufficient-funds declines. On their
  own they match the raw-table model in notebook 04 (Kumo, 0.85).
- Flexible models (LightGBM, MLP) overfit with 42 positives. The MLP is near chance on the
  embeddings and below chance on the raw features; do not use it here.
- `pragmatiq probe` gives the same picture on its single 70/30 split (about 13 test
  defaulters): logistic 0.68 and GBDT 0.73 on the embeddings, against 0.59 and 0.50 for its
  raw-count baseline with the same classifier.

Pretraining longer made things worse. run_cut2 (3 epochs, 2,250 steps) reached masked-token
accuracy 85% against 78%, but its embeddings scored lower: 0.734 ± 0.022 against
0.800 ± 0.010 for logistic regression. Better reconstruction did not mean better default
signal, so run_cut (1 epoch) is the final model.

## Pipeline

| Stage | Command | Result (cut 2027-10-01) |
| --- | --- | --- |
| Intake | `python intake.py run RAW --mapping mapping.yaml --now 2027-10-01 --out $W/intake_cut` | 21,660,143 events, 10,000 profiles; 9,381 customers with events, 619 without |
| Validate | `pragmatiq validate $W/intake_cut` | 0 errors, 1 warning (only the first 2M rows checked) |
| Tokenize | `pragmatiq tokenize ... --n-workers 4` | 9,381 users, 7 shards, vocabulary 2,547, 202.9M tokens, 8 min |
| Token checks | `python validate_tokenized.py $W/tokenized_cut --latest 2028-12-31` | 15 PASS, overall PASS; last event 2027-09-30 |
| Pretrain | `pragmatiq pretrain ... --name run_cut --model-size small --config auto` | 750 steps (1 epoch), loss 1.76, masked-token accuracy 78%, ~300k tokens/s, 3.6 GB GPU, ~13 min |
| Embed | `pragmatiq embed ... --run $W/runs/run_cut` | 9,381 x 192 |
| Evaluate | `python downstream_cut.py --seeds 0,1,2,3,4` | table above |

`run_pipeline.sh` runs the whole sequence (set `NOW` and `TAG` to change the cut). `$W` is
`/opt/dlami/nvme/$USER`: fast, but wiped when the instance stops. `~/project/backup` holds
copies of the run, the embeddings, labels, out-of-fold scores and results.

## Intake (`intake.py`, `mapping.yaml`)

The guide's intake package was not available, so `intake.py` is our own converter. Its
decisions live in `mapping.yaml` and follow the guide:

- fraud_case, fraud_case_snapshot, collections_case and collections_case_snapshot are not model
  input. They are outcomes; feeding them in would leak the label.
- txn_event: alert_id and is_fraud_flagged are dropped, as are ids, masked account numbers and
  later lifecycle timestamps. merchant adds primary_mcc (as mcc), joined on merchant_id.
- product_snapshot and customer_snapshot become change events, diffed per product_id or
  customer_id, so different products are never compared against each other.
- txn_event, product_event and the snapshots use source `transaction`; session and
  interaction_event use `app`. Each event also carries a `kind` field naming its table.
- `--now` fixes the clock. Every event, and every profile milestone (relationship close, KYC
  review), dated on or after it is dropped. `customer_is_active` is not used, because it is the
  end-of-data status and would reveal later closures (157 customers close after the cut).

The raw tables share the same 5 customer-range files, so intake processes one partition at a
time (peak about 6 GB RAM, 3 minutes) and writes events sorted by (user_id, ts), as tokenize
requires.

`mapping_pragmatiq_intake.yaml` records the same decisions for the pragmatiq-intake fork. As
shipped, that fork's `10k_mapping.yaml` feeds the four fraud and collections tables and
is_fraud_flagged to the model, and its intake does not apply `--now` to profile milestones.
Both leak the label; fix them before using it.

## Label and leakage

- Label: 1 if any product has days_delinquent >= 90 in product_snapshot with
  2027-10-01 <= snapshot_date < 2028-10-01.
- 52 customers reach 90+ days past due in that window and 135 were already there before the cut
  (10 are in both). The 135 are dropped, which leaves 42 new defaulters. These counts match the
  guide.
- Tokenizer, pretraining and embeddings use only pre-cut data, so nothing from the window is
  seen. The validation run confirms the latest tokenized event is 2027-09-30.
- `$W/labels/default_12m.parquet` (user_id, eval_ts, label) is pragmatiq's label format for
  `pragmatiq probe` and `pragmatiq finetune`.

## Caveats

- 42 positives: the ranges are wide. Prefer the 5-seed means when comparing models.
- Profile attributes such as kyc_risk_rating come from the single master row, which may reflect
  values later than the cut. This is a small possible leak we could not avoid without a history
  of that table.
- We kept every interaction event, so there are 21.7M events against the 14.3M in the guide.
  The guide's intake evidently folded or filtered them.
- The assignment's notebooks (`foundation_model_data_pipeline_validation.ipynb`,
  `04_downstream_tasks.ipynb`) were not on this machine. `validate_tokenized.py` reimplements
  the validation checks, and `downstream_cut.py` follows notebook 04's task.

## Files

| File | Purpose |
| --- | --- |
| `intake.py` | raw tables to events.parquet and profiles.parquet (`check` and `run`) |
| `mapping.yaml` | client mapping used by intake.py |
| `mapping_pragmatiq_intake.yaml` | the same decisions in pragmatiq-intake's format |
| `validate_tokenized.py` | quality checks on the tokenizer output (PASS, WARNING or FAIL) |
| `downstream_cut.py` | labels, cross-validated evaluation, raw-feature baseline, probe labels |
| `configs/pretrain_3ep.yaml` | the 3-epoch pretraining config (run_cut2) |
| `run_pipeline.sh` | the full sequence |
| `results/` | figures, terminal captures and screenshots, summary.json, and the scripts that build them |
| `docs/` | the Word report |

Parquet files, checkpoints and tokenized folders are excluded by `.gitignore`: they are company
data or large model files.

## Rebuilding the figures, screenshots and report

```bash
W=/opt/dlami/nvme/$USER python results/make_figures.py   # figures + summary.json from the run's outputs
python results/render_terminal.py                        # results/terminal/*.txt -> results/screenshots/*.png
python results/build_report.py                           # docs/Foundation_Model_Default_Prediction_Report.docx
```
