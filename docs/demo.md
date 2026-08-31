# Live demo mode

Every script that writes output accepts `--demo`, which sandboxes ALL of its
outputs (checkpoints, JSONs, predictions, images) into `demo_results/` so
rehearsals and reruns can never touch the real `results/`:

```bash
python src/train.py --model cnn --epochs 3 --demo   # live training, sandboxed
python src/run_all.py --demo                        # full 3x3 sweep, sandboxed
python src/compare.py --demo                        # aggregates demo_results/ instead
python src/saliency.py --model cnn --demo           # reads real weights, writes PNG to sandbox
python src/single_lead.py --model cnn --demo
```

`data.py`, `dataset.py`, and `models.py` are read-only and always safe.
`compare.py` without the flag reads only `results/`, so demo runs never appear
in the real tables. Reset between rehearsals with `rm -rf demo_results/`.

## Demo runbook

```bash
python src/data.py                                  # label counts + zero patient overlap
python src/models.py                                # the three models + parameter counts
python src/train.py --model cnn --epochs 3 --demo   # live training (~0.92 val AUROC by epoch 3)
python src/compare.py                               # the real result tables
```

Then show `results/comparison_curves.png` and `results/saliency_cnn_seed0.png`.
