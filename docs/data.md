# Dataset

PTB-XL v1.0.3 (Wagner et al. 2020), 21,799 clinical ECG records from 18,869 patients,
100 Hz, 12 leads (a 12 x 1000 array per record), each annotated by up to two cardiologists.

Records are labeled with five diagnostic superclasses (multi-label: several findings
can apply to one recording):

| class | meaning | records |
|-------|---------|---------|
| NORM  | normal ECG | 9,514 |
| MI    | myocardial infarction | 5,469 |
| STTC  | ST/T changes | 5,235 |
| CD    | conduction disturbance | 4,898 |
| HYP   | hypertrophy | 2,649 |

`python src/data.py` reproduces these counts exactly from the raw metadata and asserts
zero patient overlap between the train and test folds.

## Splits

Official patient-disjoint stratified folds: **1–8 train, 9 validation, 10 test**.
411 records carry no diagnostic superclass and are dropped (as in the Strodthoff
benchmark), leaving **17,084 / 2,146 / 2,158** records.

## Preprocessing

- Per-lead z-scoring using **training-fold statistics only**, applied unchanged to
  validation and test (no test-set peeking).
- Class imbalance handled in the loss: `BCEWithLogitsLoss` with per-class `pos_weight`
  (HYP is the rarest at pos_weight 7.06).
