"""Stretch goal, done properly: RETRAIN on a single lead (the smartwatch scenario).

Masking 11 of 12 leads at test time only measures out-of-distribution brittleness.
Training from scratch on one lead answers the real question: how much diagnostic
signal is actually available in a single-channel recording?

Lead II is the default: it is the standard rhythm strip and the closest analogue to
what a wrist device records.
"""
import argparse

from single_lead import LEADS
from train import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn")
    parser.add_argument("--lead", default="II", choices=LEADS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    index = LEADS.index(args.lead)
    print(f"retraining {args.model} on lead {args.lead} only (index {index})\n")
    run(args.model, seed=args.seed, epochs=args.epochs,
        leadIndices=[index], tagSuffix=f"_lead{args.lead}")
