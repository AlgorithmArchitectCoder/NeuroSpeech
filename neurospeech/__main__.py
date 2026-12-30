"""Reproduce the pilot from compact features or rebuild them from the source files."""

import argparse
from pathlib import Path
import numpy as np

from .analysis import evaluate, write_results
from .features import extract
from .report import render
from .source import acquire


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/pilot"), help="report directory")
    ap.add_argument("--raw", type=Path, help="folder with the nine original files (flat layout)")
    ap.add_argument("--download", action="store_true",
                    help="fetch the nine files after you have reviewed OpenNeuro's terms")
    args = ap.parse_args()
    if args.download and args.raw is None:
        ap.error("--download requires --raw DIRECTORY")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    compact = Path(__file__).resolve().parents[1] / "study" / "pilot.npz"
    if args.raw:
        compact = dest / "pilot.npz"
        extract(acquire(args.raw, args.download), compact)
    with np.load(compact, allow_pickle=False) as data:
        results = evaluate(data)
        write_results(results, dest)
        render(data, results, dest / "NeuroSpeech.html")
    for name, r in results.items():
        print(f"{name:12} {r['correct']}/{r['total']}   "
              f"balanced accuracy {r['balanced_accuracy']:.1%}   p = {r['p']:.3f}")
    print("Open", dest / "NeuroSpeech.html")


if __name__ == "__main__":
    main()
