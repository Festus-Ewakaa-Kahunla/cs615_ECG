"""Final runs after the hyperparameter search, strictly sequential:

  1. tuned sweep: 3 seeds per architecture at each one's best-validation config,
     full budget (40 epochs, patience 8), test fold scored once per run
  2. single-lead (lead II) retrains for the RNN and Transformer, completing the
     smartwatch stretch goal across all three architectures
"""
import json
import traceback

from models import MODEL_NAMES
from single_lead import LEADS
from train import RESULTS_DIR, run

SEEDS = [0, 1, 2]
LEAD = "II"

if __name__ == "__main__":
    #1. tuned sweep
    for name in MODEL_NAMES:
        best = json.loads((RESULTS_DIR / f"search_{name}.json").read_text())["best"]
        config = {k: best[k] for k in ("learningRate", "dropout", "weightDecay")}
        print(f"\n{'='*70}\nTUNED  {name}  lr={config['learningRate']:.2e}  "
              f"dropout={config['dropout']}  wd={config['weightDecay']:.2e}\n{'='*70}", flush=True)
        for seed in SEEDS:
            print(f"\nRUN tuned {name} seed {seed}", flush=True)
            try:
                run(name, seed=seed, epochs=40, protocol="tuned",
                    tagSuffix="_tuned", **config)
            except Exception:
                traceback.print_exc()

    #2. remaining single-lead retrains
    index = LEADS.index(LEAD)
    for name in ["rnn", "transformer"]:
        print(f"\n{'='*70}\nSINGLE-LEAD  {name}  lead {LEAD}\n{'='*70}", flush=True)
        try:
            run(name, seed=0, epochs=40, leadIndices=[index], tagSuffix=f"_lead{LEAD}")
        except Exception:
            traceback.print_exc()

    print("\nFINALIZE COMPLETE", flush=True)
