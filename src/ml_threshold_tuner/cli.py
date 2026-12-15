"""CLI for ml-threshold-tuner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import best_cost_threshold, best_fbeta_threshold


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-threshold-tuner", description="Find optimal thresholds by F-beta or cost."
    )
    p.add_argument("data", nargs="?", default="-", type=Path)
    p.add_argument("--label", default="label")
    p.add_argument("--score", default="score")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--fp-cost", type=float, default=1.0)
    p.add_argument("--fn-cost", type=float, default=5.0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if str(args.data) == "-" else args.data.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        labels = [int(r[args.label]) for r in rows]
        scores = [float(r[args.score]) for r in rows]
        result = {
            "fbeta": best_fbeta_threshold(labels, scores, beta=args.beta),
            "cost": best_cost_threshold(labels, scores, fp_cost=args.fp_cost, fn_cost=args.fn_cost),
        }
        print(
            json.dumps(result, indent=2)
            if args.json
            else f"fbeta@t={result['fbeta']['threshold']} cost@t={result['cost']['threshold']}"
        )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
