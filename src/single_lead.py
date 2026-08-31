"""Stretch goal: how much accuracy survives on ONE lead (the smartwatch scenario)?

A smartwatch records roughly a lead-I-like single channel, not the clinical 12. This
zeroes out every lead except one at test time and re-scores the trained model, which
measures how much the model depends on the full 12-lead view.

Note this is the cheap version of the question: the model was TRAINED on 12 leads.
A fair single-lead number would retrain with one lead; that is reported separately by
passing --retrain.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import CLASSES
from dataset import buildSplits
from models import buildModel
from train import DEMO_DIR, RESULTS_DIR, evaluate, macroAuroc, pickDevice


LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


class MaskLeads(nn.Module):
    """Zero out all leads except the kept ones (after z-scoring, 0 == the lead mean)."""

    def __init__(self, model, keepIndices):
        super().__init__()
        self.model = model
        mask = torch.zeros(1, len(LEADS), 1)
        for i in keepIndices:
            mask[0, i, 0] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return self.model(x * self.mask)


def main(model, seed, demo=False):
    modelName = model
    outDir = DEMO_DIR if demo else RESULTS_DIR
    outDir.mkdir(exist_ok=True)
    device = pickDevice()
    datasets, posWeight, _, _ = buildSplits()
    loader = DataLoader(datasets["test"], batch_size=128)
    lossFn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight, device=device))

    weights = RESULTS_DIR / f"{modelName}_seed{seed}.pt"
    if not weights.exists():
        raise SystemExit(f"missing {weights.name} - train that model first")

    base = buildModel(modelName)
    base.load_state_dict(torch.load(weights, map_location="cpu"))
    base = base.to(device)

    _, allLeads, perClass, _, _ = evaluate(base, loader, device, lossFn)
    print(f"{modelName} seed{seed}: all 12 leads -> test macro-AUROC {allLeads:.4f}\n")

    rows = []
    print(f"{'kept lead':>10} {'macro-AUROC':>12} {'retained':>10}")
    for i, lead in enumerate(LEADS):
        masked = MaskLeads(base, [i]).to(device)
        _, auroc, _, _, _ = evaluate(masked, loader, device, lossFn)
        rows.append({"lead": lead, "auroc": auroc, "retained": auroc / allLeads})
        print(f"{lead:>10} {auroc:>12.4f} {auroc/allLeads:>9.1%}")

    best = max(rows, key=lambda r: r["auroc"])
    print(f"\nbest single lead: {best['lead']} at {best['auroc']:.4f} "
          f"({best['retained']:.1%} of the 12-lead score)")

    out = {"model": modelName, "seed": seed, "allLeadsAuroc": allLeads, "perLead": rows}
    (outDir / f"single_lead_{modelName}_seed{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {outDir.name}/single_lead_{modelName}_seed{seed}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    main(**vars(parser.parse_args()))
