"""Load PTB-XL waveforms into memory and serve them as a torch Dataset.

The 100 Hz signals are small (21,799 x 12 x 1000 float32 ~= 1 GB), so everything is
cached to a single .npy after the first read; later runs load in seconds.

Preprocessing follows the proposal: z-score using TRAINING-fold statistics only,
computed per lead, and applied unchanged to validation and test.
"""
from pathlib import Path

import numpy as np
import torch
import wfdb
from torch.utils.data import Dataset
from tqdm import tqdm

from data import (CLASSES, DATA_DIR, buildLabels, foldSplit, loadMetadata,
                  loadScpStatements)

CACHE = DATA_DIR / "signals100.npy"


def loadSignals(df, dataDir=DATA_DIR, cache=CACHE):
    """Return an (N, 12, 1000) float32 array of all records, cached on disk."""
    if cache.exists():
        signals = np.load(cache, mmap_mode="r")
        if signals.shape[0] == len(df):
            return signals
        print(f"cache has {signals.shape[0]} records but metadata has {len(df)}; rebuilding")

    signals = np.zeros((len(df), 12, 1000), dtype=np.float32)
    for i, stem in enumerate(tqdm(df["filename_lr"], desc="reading waveforms")):
        record, _ = wfdb.rdsamp(str(dataDir / stem))
        signals[i] = record.T.astype(np.float32)    # wfdb gives (1000, 12)
    np.save(cache, signals)
    return signals


def computeNormalization(signals, trainMask):
    """Per-lead mean/std over the TRAINING folds only (no test-set peeking)."""
    train = signals[trainMask]
    mean = train.mean(axis=(0, 2), keepdims=True).astype(np.float32)   # (1, 12, 1)
    std = train.std(axis=(0, 2), keepdims=True).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


class EcgDataset(Dataset):
    def __init__(self, signals, labels, mean, std, leadIndices=None):
        self.signals = signals
        self.labels = labels
        self.mean = mean
        self.std = std
        self.leadIndices = leadIndices        

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        x = (self.signals[index] - self.mean[0]) / self.std[0]
        if self.leadIndices is not None:
            x = x[self.leadIndices]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(self.labels[index])


def buildSplits(dropUnlabeled=True, leadIndices=None):
    """Return train/val/test EcgDatasets plus the positive-class weights."""
    df = loadMetadata()
    df, Y = buildLabels(df, loadScpStatements())
    signals = loadSignals(df)
    trainMask, valMask, testMask = (m.copy() for m in foldSplit(df))

    if dropUnlabeled:
        # 411 records carry no diagnostic superclass; the Strodthoff benchmark
        # excludes them, since an all-zero target is not a valid multi-label example.
        keep = Y.sum(axis=1) > 0
        trainMask &= keep
        valMask &= keep
        testMask &= keep

    mean, std = computeNormalization(signals, trainMask)

    datasets = {}
    for name, mask in [("train", trainMask), ("val", valMask), ("test", testMask)]:
        idx = np.where(mask)[0]
        datasets[name] = EcgDataset(signals[idx], Y[idx], mean, std, leadIndices)

    trainY = Y[trainMask]
    positives = trainY.sum(axis=0)
    posWeight = ((len(trainY) - positives) / np.maximum(positives, 1)).astype(np.float32)

    return datasets, posWeight, mean, std


if __name__ == "__main__":
    datasets, posWeight, mean, std = buildSplits()
    for name, ds in datasets.items():
        print(f"{name:<6} {len(ds):>6} records")
    x, y = datasets["train"][0]
    print(f"\nsample shape {tuple(x.shape)}  label {y.numpy()}")
    print(f"train mean after z-score: {x.mean():.4f}   std: {x.std():.4f}")
    print(f"\nper-lead mean (raw mV): {np.round(mean.ravel(), 4)}")
    print(f"pos_weight per class:")
    for cls, w in zip(CLASSES, posWeight):
        print(f"  {cls:<6} {w:.3f}")
