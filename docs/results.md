# Results

Full sweep: 3 architectures x 3 seeds, identical budget, test fold scored once per run.
Protocol details in [protocol.md](protocol.md).

## Main comparison (official test fold, fold 10; 3 seeds, mean ± std)

| model | params | shared hyperparams | tuned (equal 12-trial search) |
|-------|--------|--------------------|-------------------------------|
| **CNN** | 1,001,349 | **0.9277 ± 0.0012** | **0.9287 ± 0.0003** |
| RNN (BiLSTM) | 971,141 | 0.9240 ± 0.0012 | 0.9240 ± 0.0012 |
| Transformer | 993,765 | 0.9168 ± 0.0020 | 0.9169 ± 0.0018 |

**The 0.90 target is met by all three, under both protocols.** The central
fairness question, "would the Transformer catch up if it were tuned as hard as
the CNN?", is answered empirically: **no**. Every architecture received the same
12-configuration random search (selected on validation only; the test fold was
never touched during tuning), and the ranking CNN > RNN > Transformer is unchanged
to the third decimal. All three searches independently preferred a higher learning
rate than the shared 1e-3 (CNN 2.2e-3; RNN and Transformer 1.6e-3 with dropout 0.4),
but the gains were within noise. The CNN-RNN gap (~0.004) is ~3x the seed std; the
Transformer trails by ~0.011 (~5 std).

## Per-class AUROC (mean over seeds)

| model | NORM | MI | STTC | CD | HYP |
|-------|------|----|------|----|-----|
| CNN | 0.9459 | 0.9292 | 0.9349 | 0.9236 | 0.9048 |
| RNN | 0.9452 | 0.9164 | 0.9362 | 0.9203 | 0.9018 |
| Transformer | 0.9387 | 0.9064 | 0.9280 | 0.9126 | 0.8983 |

Every model is weakest on **HYP**, the rarest class (2,649 records, pos_weight 7.06);
class imbalance, not architecture, is the binding constraint there. The RNN edges the
CNN on STTC; the CNN's overall win comes mainly from **MI** (+0.013 over the RNN).

## Cost (measured in isolation, batch 128, MPS)

| model | forward (ms) | forward+backward (ms) | single ECG latency (ms) |
|-------|--------------|----------------------|-------------------------|
| CNN | 12.4 | 53.1 | 0.91 |
| RNN | 19.4 | 61.8 | 3.17 |
| Transformer | 16.0 | 61.8 | 1.08 |

The CNN is also the cheapest: fastest per step and **3.5x lower single-ECG latency
than the RNN**, whose sequential recurrence cannot be parallelized at inference. For a
screening deployment the CNN wins on both accuracy and cost.

## Stretch goal: single lead (the smartwatch scenario)

| model | 12 leads | lead II retrained | retained |
|-------|----------|-------------------|----------|
| CNN | 0.9277 | **0.8549** | 92.1% |
| RNN | 0.9240 | 0.8518 | 92.2% |
| Transformer | 0.9168 | 0.8474 | 92.4% |

(For contrast: masking 11 leads at test time on the 12-lead CNN gives 0.5626,
near chance. See below for why that number should not be quoted.)

Retraining on one lead keeps **~92% of the 12-lead performance for every
architecture**; the retention rate is architecture-independent, so the single-lead
penalty is a property of the information in the signal, not of the model family.
The masked number is much worse and should not be quoted as the single-lead
result: the 12-lead model has simply never seen 11 zeroed channels, so masking measures
out-of-distribution brittleness rather than the information content of one lead.

## Honest caveats

- Wall-clock in the training table was recorded while other short GPU jobs occasionally
  ran; the isolated benchmark above is the trustworthy cost measurement.
- The tuned protocol used a 12-trial random search per architecture over lr, dropout,
  and weight decay with capacity fixed. A larger search (more trials, architecture
  shape included) could in principle still shift the picture, but the shared-vs-tuned
  agreement suggests the ordering is not a tuning artifact.
- The comparison holds for this task at ~1M parameters; it is not a general ranking.
