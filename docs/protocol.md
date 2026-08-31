# The fairness protocol

The point of this project is to compare *architectures*, not budgets. Everything
below is held identical across the three models; only the architecture varies.

1. **Same data and splits**: identical preprocessing, identical official folds
   (see [data.md](data.md)).
2. **Same normalization**: per-lead z-scoring using **training-fold statistics only**,
   applied unchanged to validation and test (no test-set peeking).
3. **Matched capacity**: all three tuned to a ~1.0M parameter budget:

   | model | parameters |
   |-------|-----------|
   | CNN | 1,001,349 |
   | RNN (BiLSTM) | 971,141 |
   | Transformer | 993,765 |

   Within 3% of each other. Cost is *also reported* (epochs, wall-clock) so the
   compute difference is visible rather than hidden.
4. **Same optimizer family and schedule**: AdamW, cosine annealing, batch size 128,
   max 40 epochs. Reported under two protocols: *shared* (identical settings for all)
   and *tuned* (equal search budget: the same 12 sampled configs of lr, dropout, and weight
   decay, evaluated per architecture, winner selected on validation only).
5. **Same stopping rule**: early stopping on **validation** macro-AUROC (patience 8).
   The test fold is never used for any decision.
6. **Same loss**: `BCEWithLogitsLoss` with per-class `pos_weight` for the imbalance.
7. **Multiple seeds**: 3 seeds per architecture; results reported as mean ± std so a
   difference can be read against its own variance.
8. **Test fold scored once**, with the best-validation checkpoint.

Shared design choice worth naming: the RNN and Transformer both use the *same* 3-layer
strided conv stem (1000 → 125 steps) before their sequence module. Without it the LSTM
must backpropagate through 1000 time steps, which is slow and unstable. Applying it to
both keeps the comparison about recurrence vs self-attention rather than tokenization.

## Target

At least **0.90 macro-AUROC** on the held-out test fold. Published reference:
Strodthoff et al. 2021 reach ~0.93 on this task.

## References

- Wagner et al. (2020), *PTB-XL, a large publicly available ECG dataset*, Scientific Data: data and official splits.
- Strodthoff et al. (2021), *Deep learning for ECG analysis*, IEEE JBHI: benchmark and evaluation protocol.
- Hannun et al. (2019), *Cardiologist-level arrhythmia detection*, Nature Medicine: CNN architecture guidance.

## Note on scope

This is screening research on a public dataset, not a diagnostic tool.
