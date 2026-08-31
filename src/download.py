"""Download the PTB-XL 100 Hz waveform files listed in the metadata.

Only records100/ is fetched (~530 MB); the 500 Hz copies are not needed.
Resumable: files already on disk are skipped, so re-running finishes the job.
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

# AWS Open Data mirror: PhysioNet throttles direct downloads to ~80 KB/s per
# connection; the S3 mirror serves the same files ~18x faster.
BASE_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fetchOne(relPath):
    """Download one file unless it already exists. Returns (ok, skipped)."""
    dest = DATA_DIR / relPath
    if dest.exists() and dest.stat().st_size > 0:
        return True, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(BASE_URL + relPath, dest)
        return True, False
    except Exception:
        if dest.exists():
            dest.unlink()
        return False, False


def main():
    df = pd.read_csv(DATA_DIR / "ptbxl_database.csv")
    paths = []
    for stem in df["filename_lr"]:
        paths.append(stem + ".dat")
        paths.append(stem + ".hea")

    print(f"{len(paths)} files to ensure ({len(df)} records)", flush=True)
    start = time.time()
    done = failed = skipped = 0

    with ThreadPoolExecutor(max_workers=48) as pool:
        for ok, wasSkipped in pool.map(fetchOne, paths):
            done += 1
            failed += (not ok)
            skipped += wasSkipped
            if done % 2000 == 0:
                rate = done / (time.time() - start)
                print(f"  {done}/{len(paths)}  failed={failed}  skipped={skipped}  "
                      f"{rate:.0f} files/s  eta {(len(paths)-done)/max(rate,1e-9)/60:.1f} min",
                      flush=True)

    print(f"finished in {(time.time()-start)/60:.1f} min: {done} handled, "
          f"{failed} failed, {skipped} already present", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
