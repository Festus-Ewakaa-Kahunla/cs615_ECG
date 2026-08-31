"""Equal hyperparameter search budget for every architecture.

This closes the main fairness gap of the first sweep: there, all three models got
IDENTICAL settings, which can under-serve hyperparameter-sensitive architectures
(Transformers especially). Here every architecture gets the SAME search effort:

  * the same 12 candidate configurations, sampled once from a shared grid
    (learning rate log-uniform [1e-4, 3e-3]; dropout {0.1..0.5};
     weight decay log-uniform [1e-5, 1e-3]),
  * evaluated with a shortened budget (14 epochs, patience 4),
  * selected on VALIDATION macro-AUROC only - the test fold is never touched here.

Parameter budgets stay fixed (~1.0M): we tune the optimizer and regularization,
not capacity. The winning config per architecture feeds the final tuned runs.
"""
import json

import numpy as np

from models import MODEL_NAMES
from train import RESULTS_DIR, run

TRIALS = 12
SEARCH_EPOCHS = 14
SEARCH_PATIENCE = 4


def sampleConfigs(numTrials, seed=0):
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(numTrials):
        configs.append({
            "learningRate": float(10 ** rng.uniform(np.log10(1e-4), np.log10(3e-3))),
            "dropout": float(rng.choice([0.1, 0.2, 0.3, 0.4, 0.5])),
            "weightDecay": float(10 ** rng.uniform(-5, -3)),
        })
    return configs


if __name__ == "__main__":
    configs = sampleConfigs(TRIALS)
    print(f"{TRIALS} shared configs, {SEARCH_EPOCHS} epochs each, selection on validation\n")

    for name in MODEL_NAMES:
        trials = []
        for i, config in enumerate(configs):
            print(f"--- {name} trial {i+1}/{TRIALS}  lr={config['learningRate']:.2e}  "
                  f"dropout={config['dropout']}  wd={config['weightDecay']:.2e}", flush=True)
            result = run(name, seed=100 + i, epochs=SEARCH_EPOCHS,
                         patience=SEARCH_PATIENCE, evaluateTest=False,
                         saveArtifacts=False, protocol="search", **config)
            trials.append({**config, "valAuroc": result["valAuroc"],
                           "bestEpoch": result["bestEpoch"]})

        best = max(trials, key=lambda t: t["valAuroc"])
        print(f"\n=== {name} BEST: val {best['valAuroc']:.4f}  lr={best['learningRate']:.2e}  "
              f"dropout={best['dropout']}  wd={best['weightDecay']:.2e} ===\n", flush=True)
        (RESULTS_DIR / f"search_{name}.json").write_text(
            json.dumps({"model": name, "trials": trials, "best": best}, indent=2))

    print("SEARCH COMPLETE", flush=True)
