# Controlled Comparison of CNN, RNN, and Transformer Architectures for Multi-Label ECG Diagnosis on PTB-XL

Festus Kahunla, CS 615 Deep Learning, Drexel University

Three architectures, matched to ~1M parameters, trained on identical data under one
fairness protocol to classify 10-second, 12-lead ECGs into five diagnostic findings.
Headline result (macro-AUROC, official test fold, 3 seeds):

| model | shared recipe | after equal 12-trial tuning |
|-------|---------------|-----------------------------|
| **CNN** | **0.9277** | **0.9287** |
| RNN (BiLSTM) | 0.9240 | 0.9240 |
| Transformer | 0.9168 | 0.9169 |

Equal tuning does not change the ranking.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Runs on Apple silicon (MPS), CUDA, or CPU; the device is picked automatically.

## Get the data

```bash
python src/download.py    # PTB-XL v1.0.3 at 100 Hz, ~530 MB, resumable
```

## Reproduce the results

```bash
python src/run_all.py     # main comparison: 3 architectures x 3 seeds (~30 min on an M3 Max)
python src/compare.py     # prints the tables, writes summary.json + training curves
```

Outputs land in `results/`. **If your `results/` already holds runs you care
about, append `--demo` to both commands**: everything is then written to and
read from `demo_results/` instead, and `results/` is never touched.

Optional experiments (same `--demo` rule applies):

```bash
python src/search.py                    # equal 12-trial hyperparameter search
python src/finalize.py                  # tuned 3x3 sweep + single-lead runs
python src/saliency.py --model cnn      # gradient x input saliency maps
python src/benchmark.py                 # isolated speed benchmark
```

## Layout

```
src/data.py      label mapping, official folds       (self-test: python src/data.py)
src/download.py  fetch 100 Hz waveforms (S3 mirror)
src/dataset.py   waveform cache, z-scoring, splits   (self-test: python src/dataset.py)
src/models.py    CNN / BiLSTM / Transformer          (self-test: python src/models.py)
src/train.py     one training run
src/run_all.py   full sweep: 3 architectures x 3 seeds
src/compare.py   aggregate tables + figures
```

## Documentation

- [docs/data.md](docs/data.md): dataset, labels, splits, preprocessing
- [docs/protocol.md](docs/protocol.md): the fairness protocol and references
- [docs/results.md](docs/results.md): full results, per-class AUROC, cost, single-lead, caveats
- [docs/demo.md](docs/demo.md): the `--demo` sandbox and live demo runbook

## Report

The paper lives in `report/`, in the IEEE MLSP author-kit format
(`mlspconf.sty` + BibTeX with `IEEEbib.bst`); [report.pdf](report/report.pdf) is prebuilt.
To rebuild from source: `cd report && latexmk -pdf main.tex`.
