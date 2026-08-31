"""Stretch goal: saliency maps — which parts of the ECG drove a prediction?

Gradient x input saliency: the gradient of a class logit with respect to the input
signal, multiplied by the input. Large magnitude = a sample the model leaned on.
Plots the most-confident correct test example for each class, with the saliency
overlaid on lead II (the usual rhythm strip).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import CLASSES
from dataset import buildSplits
from models import buildModel
from train import DEMO_DIR, RESULTS_DIR, pickDevice

LEAD_II = 1


def saliencyFor(model, x, classIndex, device):
    """gradient x input for one example and one class."""
    x = x.unsqueeze(0).to(device).requires_grad_(True)
    logit = model(x)[0, classIndex]
    model.zero_grad()
    logit.backward()
    return (x.grad[0] * x[0]).detach().abs().cpu().numpy()   # (12, 1000)


def main(model, seed, demo=False):
    modelName = model
    outDir = DEMO_DIR if demo else RESULTS_DIR
    outDir.mkdir(exist_ok=True)
    device = pickDevice()
    datasets, _, _, _ = buildSplits()
    testSet = datasets["test"]

    weights = RESULTS_DIR / f"{modelName}_seed{seed}.pt"
    if not weights.exists():
        raise SystemExit(f"missing {weights.name} - train that model first")
    model = buildModel(modelName)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model = model.to(device).eval()

    # score the whole test fold once to find confident, correct examples
    scores = np.zeros((len(testSet), len(CLASSES)), dtype=np.float32)
    targets = np.zeros_like(scores)
    with torch.no_grad():
        for i in range(0, len(testSet), 128):
            batch = torch.stack([testSet[j][0] for j in range(i, min(i + 128, len(testSet)))])
            labels = torch.stack([testSet[j][1] for j in range(i, min(i + 128, len(testSet)))])
            scores[i:i + len(batch)] = torch.sigmoid(model(batch.to(device))).cpu().numpy()
            targets[i:i + len(batch)] = labels.numpy()

    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(12, 2.1 * len(CLASSES)), sharex=True)
    time = np.arange(1000) / 100.0                     

    for k, cls in enumerate(CLASSES):
        positive = np.where(targets[:, k] == 1)[0]
        index = int(positive[np.argmax(scores[positive, k])])   
        x, _ = testSet[index]
        salience = saliencyFor(model, x, k, device)[LEAD_II]
        salience = salience / (salience.max() + 1e-9)

        ax = axes[k]
        ax.plot(time, x[LEAD_II].numpy(), linewidth=0.8, color="black")
        ax.scatter(time, x[LEAD_II].numpy(), c=salience, cmap="hot", s=6, vmin=0, vmax=1)
        ax.set_ylabel(f"{cls}\n(lead II)")
        ax.set_title(f"{cls}: most confident true positive (p={scores[index, k]:.3f}, "
                     f"test index {index})", fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Gradient x input saliency — {modelName} seed{seed} (bright = influential)",
                 y=0.999)
    fig.tight_layout()
    out = outDir / f"saliency_{modelName}_seed{seed}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    main(**vars(parser.parse_args()))
