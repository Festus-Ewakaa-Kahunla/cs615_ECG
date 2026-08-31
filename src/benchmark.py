"""Clean cost measurement: parameters, forward/backward time, inference latency.

Wall-clock recorded during the training sweep can be contaminated if anything else
used the GPU at the same time. This measures each architecture in isolation, back to
back, so the cost column of the comparison table is trustworthy.
"""
import json
import time

import torch
from torch import nn

from models import MODEL_NAMES, buildModel, countParameters
from train import RESULTS_DIR, pickDevice


def timeIt(fn, repeats, device):
    for _ in range(3):                       
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def main(batchSize=128, repeats=20):
    device = pickDevice()
    x = torch.randn(batchSize, 12, 1000, device=device)
    y = torch.randint(0, 2, (batchSize, 5), device=device).float()
    lossFn = nn.BCEWithLogitsLoss()

    rows = []
    print(f"device={device}  batch={batchSize}  repeats={repeats}\n")
    print(f"{'model':<13} {'params':>10} {'fwd (ms)':>10} {'fwd+bwd (ms)':>14} {'1 ECG (ms)':>12}")
    for name in MODEL_NAMES:
        model = buildModel(name).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        model.eval()
        with torch.no_grad():
            forwardTime = timeIt(lambda: model(x), repeats, device)
            single = torch.randn(1, 12, 1000, device=device)
            latency = timeIt(lambda: model(single), repeats, device)

        model.train()
        def step():
            loss = lossFn(model(x), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        stepTime = timeIt(step, repeats, device)

        rows.append({"model": name, "params": countParameters(model),
                     "forwardMs": forwardTime * 1e3, "trainStepMs": stepTime * 1e3,
                     "singleEcgMs": latency * 1e3})
        print(f"{name:<13} {countParameters(model):>10,} {forwardTime*1e3:>10.1f} "
              f"{stepTime*1e3:>14.1f} {latency*1e3:>12.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote results/benchmark.json")


if __name__ == "__main__":
    main()
