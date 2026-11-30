"""Download the official CLadder v1.5 dataset (causal-nlp/CLadder) into data/cladder/."""

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "cladder"
OUT_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://huggingface.co/datasets/causal-nlp/CLadder/resolve/main/full_v1.5_default.csv"
DEST = OUT_DIR / "full_v1.5_default.csv"


def main():
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Already downloaded: {DEST} ({DEST.stat().st_size:,} bytes)")
        return
    print(f"Downloading official CLadder v1.5 from {URL} ...")
    req = urllib.request.Request(URL, headers={"Accept-Encoding": "identity", "User-Agent": "Rung-DPO-Repro/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(DEST, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    print(f"Saved: {DEST} ({DEST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
