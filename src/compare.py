"""Aggregate all runs into the controlled-comparison table and figures.

Reports accuracy alongside cost (parameters, training time), and mean +/- std over
seeds, so a difference between architectures can be read against its own variance.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo_results"
from data import CLASSES  # noqa: E402


def loadResults():
    """{protocol: {model: [runs]}} for the main 12-lead training runs."""
    byProtocol = defaultdict(lambda: defaultdict(list))
    for path in sorted(RESULTS_DIR.glob("*_seed*.json")):
        result = json.loads(path.read_text())
        # only main 12-lead training runs; skip single-lead and analysis outputs
        if "testAuroc" not in result or result.get("numLeads", 12) != 12:
            continue
        protocol = result.get("protocol", "shared")
        byProtocol[protocol][result["model"]].append(result)
    return byProtocol


def summarize(runs):
    rows = []
    for model, results in runs.items():
        testAurocs = np.array([r["testAuroc"] for r in results])
        minutes = np.array([r["trainMinutes"] for r in results])
        epochs = np.array([r["epochsRun"] for r in results])
        perClass = {cls: np.mean([r["testPerClass"][cls] for r in results if cls in r["testPerClass"]])
                    for cls in CLASSES}
        rows.append({
            "model": model,
            "params": results[0]["params"],
            "seeds": len(results),
            "testAurocMean": testAurocs.mean(),
            "testAurocStd": testAurocs.std(),
            "minutesMean": minutes.mean(),
            "epochsMean": epochs.mean(),
            "perClass": perClass,
        })
    return sorted(rows, key=lambda r: -r["testAurocMean"])


def printTable(rows):
    print("=" * 78)
    print("CONTROLLED COMPARISON - PTB-XL superdiagnostic, official test fold (fold 10)")
    print("=" * 78)
    print(f"{'model':<13} {'params':>10} {'seeds':>6} {'test macro-AUROC':>18} {'epochs':>7} {'min':>7}")
    for r in rows:
        auroc = f"{r['testAurocMean']:.4f} +/- {r['testAurocStd']:.4f}"
        print(f"{r['model']:<13} {r['params']:>10,} {r['seeds']:>6} {auroc:>18} "
              f"{r['epochsMean']:>7.1f} {r['minutesMean']:>7.1f}")

    print(f"\nper-class AUROC (mean over seeds)")
    print(f"{'model':<13} " + " ".join(f"{c:>8}" for c in CLASSES))
    for r in rows:
        print(f"{r['model']:<13} " + " ".join(f"{r['perClass'][c]:>8.4f}" for c in CLASSES))

    best = rows[0]
    print(f"\nbest: {best['model']} at {best['testAurocMean']:.4f} macro-AUROC")
    print(f"target from proposal: 0.90   published benchmark (Strodthoff 2021): ~0.93")
    print(f"{'MET' if best['testAurocMean'] >= 0.90 else 'NOT MET'}: >= 0.90 goal")


def plotCurves(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model, results in runs.items():
        run = results[0]
        epochs = [h["epoch"] for h in run["history"]]
        axes[0].plot(epochs, [h["trainLoss"] for h in run["history"]], label=model)
        axes[1].plot(epochs, [h["valAuroc"] for h in run["history"]], label=model)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Training loss (weighted BCE)")
    axes[0].set_title("Training loss"); axes[0].grid(True); axes[0].legend()
    axes[1].axhline(0.90, linestyle="--", linewidth=1, color="grey")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation macro-AUROC")
    axes[1].set_title("Validation macro-AUROC (dashed = 0.90 goal)")
    axes[1].grid(True); axes[1].legend()
    fig.tight_layout()
    out = RESULTS_DIR / "comparison_curves.png"
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true",
                        help="aggregate demo_results/ instead of results/")
    args = parser.parse_args()
    if args.demo:
        RESULTS_DIR = DEMO_DIR

    byProtocol = loadResults()
    if not byProtocol:
        print("no results yet - run train.py first")
    else:
        summary = {}
        for protocol in ["shared", "tuned"]:
            if protocol not in byProtocol:
                continue
            print(f"\n############ protocol: {protocol} hyperparameters ############")
            rows = summarize(byProtocol[protocol])
            printTable(rows)
            summary[protocol] = rows
        (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        plotCurves(byProtocol.get("tuned", byProtocol["shared"]))
