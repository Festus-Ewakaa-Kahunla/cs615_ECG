"""Run the full controlled comparison: every architecture x every seed, same budget."""
import argparse
import traceback

from models import MODEL_NAMES
from train import DEMO_DIR, run

SEEDS = [0, 1, 2]
EPOCHS = 40

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true",
                        help="write all outputs to demo_results/ instead of results/")
    args = parser.parse_args()
    resultsDir = DEMO_DIR if args.demo else None

    for name in MODEL_NAMES:
        for seed in SEEDS:
            print("\n" + "=" * 70)
            print(f"RUN  model={name}  seed={seed}")
            print("=" * 70, flush=True)
            try:
                run(name, seed=seed, epochs=EPOCHS, resultsDir=resultsDir)
            except Exception:
                traceback.print_exc()
    print("\nALL RUNS COMPLETE", flush=True)
