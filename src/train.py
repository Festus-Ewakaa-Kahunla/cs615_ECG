"""Train one architecture under the shared budget, and evaluate on the test fold.

Fairness protocol (identical for all three architectures):
  * same data, same official patient-disjoint folds, same z-scoring (train stats)
  * matched parameter budget (~1.0M, see models.py)
  * same optimizer family (AdamW), same max epochs, same batch size
  * same early-stopping rule on VALIDATION macro-AUROC (never the test fold)
  * same class-weighted BCEWithLogitsLoss for the label imbalance
  * test fold is scored exactly once, with the best-validation checkpoint
Only the architecture varies.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from data import CLASSES
from dataset import buildSplits
from models import MODEL_NAMES, buildModel, countParameters

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
#live-demo sandbox
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo_results"


def pickDevice():
    if torch.backends.mps.is_available():
        #Apple silicon GPU (M3 max as tested)
        return torch.device("mps") 
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def macroAuroc(targets, scores):
    """Mean per-class AUROC; classes absent from a split are skipped."""
    perClass = {}
    for i, cls in enumerate(CLASSES):
        if targets[:, i].min() != targets[:, i].max():      
            perClass[cls] = roc_auc_score(targets[:, i], scores[:, i])
    return float(np.mean(list(perClass.values()))), perClass


@torch.no_grad()
def evaluate(model, loader, device, lossFn):
    model.eval()
    allTargets, allScores, totalLoss, count = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        totalLoss += lossFn(logits, y).item() * len(x)
        count += len(x)
        allTargets.append(y.cpu().numpy())
        allScores.append(torch.sigmoid(logits).cpu().numpy())
    targets = np.concatenate(allTargets)
    scores = np.concatenate(allScores)
    auroc, perClass = macroAuroc(targets, scores)
    return totalLoss / count, auroc, perClass, targets, scores


def run(modelName, seed=0, epochs=40, batchSize=128, learningRate=1e-3,
        weightDecay=1e-4, patience=8, leadIndices=None, tagSuffix="",
        dropout=0.3, protocol="shared", evaluateTest=True, saveArtifacts=True,
        resultsDir=None):
    resultsDir = Path(resultsDir) if resultsDir else RESULTS_DIR
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = pickDevice()
    datasets, posWeight, _, _ = buildSplits(leadIndices=leadIndices)

    loaders = {
        name: DataLoader(ds, batch_size=batchSize, shuffle=(name == "train"),
                         num_workers=0, drop_last=False)
        for name, ds in datasets.items()
    }

    numLeads = 12 if leadIndices is None else len(leadIndices)
    model = buildModel(modelName, numLeads=numLeads, dropout=dropout).to(device)
    numParams = countParameters(model)
    lossFn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=weightDecay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"model={modelName}  seed={seed}  params={numParams:,}  device={device}")
    print(f"train={len(datasets['train'])}  val={len(datasets['val'])}  test={len(datasets['test'])}")

    history = []
    bestAuroc, bestState, bestEpoch = -1.0, None, -1
    startTime = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epochLoss, seen = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            loss = lossFn(model(x), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epochLoss += loss.item() * len(x)
            seen += len(x)
        scheduler.step()

        trainLoss = epochLoss / seen
        valLoss, valAuroc, _, _, _ = evaluate(model, loaders["val"], device, lossFn)
        history.append({"epoch": epoch, "trainLoss": trainLoss,
                        "valLoss": valLoss, "valAuroc": valAuroc})
        print(f"  epoch {epoch:3d}  train {trainLoss:.4f}  val {valLoss:.4f}  "
              f"val macro-AUROC {valAuroc:.4f}")

        if valAuroc > bestAuroc:                       # model selection on VALIDATION only
            bestAuroc, bestEpoch = valAuroc, epoch
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - bestEpoch >= patience:
            print(f"  early stop: no val improvement for {patience} epochs")
            break

    trainMinutes = (time.time() - startTime) / 60

    if not evaluateTest:
        # search mode: model selection happens on VALIDATION only; the test fold
        # stays untouched until the final tuned runs.
        print(f"\nbest val macro-AUROC {bestAuroc:.4f} at epoch {bestEpoch}  ({trainMinutes:.1f} min)")
        return {"model": modelName, "seed": seed, "valAuroc": bestAuroc,
                "bestEpoch": bestEpoch, "trainMinutes": trainMinutes}

    # score the untouched test fold ONCE, with the best-validation weights
    model.load_state_dict(bestState)
    testLoss, testAuroc, testPerClass, targets, scores = evaluate(
        model, loaders["test"], device, lossFn)

    print(f"\nbest val macro-AUROC {bestAuroc:.4f} at epoch {bestEpoch}")
    print(f"TEST macro-AUROC {testAuroc:.4f}   ({trainMinutes:.1f} min)")
    for cls, value in testPerClass.items():
        print(f"  {cls:<6} {value:.4f}")

    resultsDir.mkdir(exist_ok=True)
    tag = f"{modelName}_seed{seed}{tagSuffix}"
    result = {
        "model": modelName, "seed": seed, "params": numParams, "numLeads": numLeads,
        "protocol": protocol,
        "epochsRun": len(history), "bestEpoch": bestEpoch,
        "valAuroc": bestAuroc, "testAuroc": testAuroc,
        "testPerClass": testPerClass, "trainMinutes": trainMinutes,
        "budget": {"epochs": epochs, "batchSize": batchSize,
                   "learningRate": learningRate, "weightDecay": weightDecay,
                   "dropout": dropout, "patience": patience, "optimizer": "AdamW"},
        "history": history,
    }
    if saveArtifacts:
        (resultsDir / f"{tag}.json").write_text(json.dumps(result, indent=2))
        np.savez_compressed(resultsDir / f"{tag}_predictions.npz", targets=targets, scores=scores)
        torch.save(bestState, resultsDir / f"{tag}.pt")
        print(f"wrote {resultsDir.name}/{tag}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--demo", action="store_true",
                        help="sandbox mode: write all outputs to demo_results/, never results/")
    args = parser.parse_args()
    run(args.model, seed=args.seed, epochs=args.epochs,
        batchSize=args.batch_size, learningRate=args.lr,
        resultsDir=DEMO_DIR if args.demo else None)
