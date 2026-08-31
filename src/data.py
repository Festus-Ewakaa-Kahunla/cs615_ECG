"""PTB-XL data pipeline: label mapping, official folds, z-scoring.

Superdiagnostic task: map each record's SCP codes to the 5 diagnostic superclasses
(NORM, MI, STTC, CD, HYP) via scp_statements.csv, as in Wagner et al. 2020 and the
Strodthoff et al. 2021 benchmark. Multi-label: a record may carry several findings.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]      # fixed order, used everywhere

# Official patient-disjoint folds (Wagner et al.): 1-8 train, 9 validation, 10 test.
TRAIN_FOLDS = list(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

SAMPLING_RATE = 100                                 


def loadMetadata(dataDir=DATA_DIR):
    """Return the PTB-XL record table with parsed scp_codes."""
    df = pd.read_csv(dataDir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)   
    return df


def loadScpStatements(dataDir=DATA_DIR):
    """Return only the DIAGNOSTIC scp statements (those with a diagnostic_class)."""
    scp = pd.read_csv(dataDir / "scp_statements.csv", index_col=0)
    return scp[scp["diagnostic"] == 1]


def toSuperclasses(scpCodes, diagnosticScp):
    """Map one record's {scp_code: confidence} dict to its set of diagnostic superclasses."""
    found = set()
    for code in scpCodes:
        if code in diagnosticScp.index:
            found.add(diagnosticScp.loc[code, "diagnostic_class"])
    return sorted(found)


def buildLabels(df, diagnosticScp):
    """Add a 'superclasses' column and a multi-hot label matrix Y (N x 5)."""
    df = df.copy()
    df["superclasses"] = df["scp_codes"].apply(lambda codes: toSuperclasses(codes, diagnosticScp))

    Y = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    for i, labels in enumerate(df["superclasses"]):
        for label in labels:
            Y[i, CLASSES.index(label)] = 1.0
    return df, Y


def foldSplit(df):
    """Boolean masks for the official train / validation / test folds."""
    train = df["strat_fold"].isin(TRAIN_FOLDS).to_numpy()
    val = (df["strat_fold"] == VAL_FOLD).to_numpy()
    test = (df["strat_fold"] == TEST_FOLD).to_numpy()
    return train, val, test


if __name__ == "__main__":
    #test: reproduce the class counts reported in the proposal.
    df = loadMetadata()
    diagnosticScp = loadScpStatements()
    df, Y = buildLabels(df, diagnosticScp)

    print(f"records: {len(df)}   patients: {df['patient_id'].nunique()}")
    print(f"diagnostic scp statements: {len(diagnosticScp)}")
    print()

    expected = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}
    print(f"{'class':<6} {'count':>7} {'expected':>9}  match")
    allMatch = True
    for i, cls in enumerate(CLASSES):
        count = int(Y[:, i].sum())
        ok = count == expected[cls]
        allMatch &= ok
        print(f"{cls:<6} {count:>7} {expected[cls]:>9}  {'OK' if ok else 'MISMATCH'}")
    print()

    labelsPerRecord = Y.sum(axis=1)
    print(f"records with 0 labels: {(labelsPerRecord == 0).sum()}")
    print(f"records with >1 label: {(labelsPerRecord > 1).sum()}  (multi-label)")
    print(f"mean labels per record: {labelsPerRecord.mean():.3f}")
    print()

    train, val, test = foldSplit(df)
    print(f"official folds -> train {train.sum()}, val {val.sum()}, test {test.sum()}")
    trainPatients = set(df.loc[train, "patient_id"])
    testPatients = set(df.loc[test, "patient_id"])
    print(f"patient overlap train/test: {len(trainPatients & testPatients)}  (must be 0)")
    print()
    print("LABEL PIPELINE VERIFIED" if allMatch else "LABEL PIPELINE MISMATCH - investigate")
