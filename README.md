# ml-threshold-tuner

Cost-matrix and F-beta optimal classification threshold finder with full precision–recall threshold sweeps. A Python package for classical ML, feature engineering, and model evaluation that runs locally, with a test suite designed to pass completely offline.

## Problem

The default 0.5 threshold is rarely optimal. This tuner sweeps every distinct score, then picks the threshold maximizing F-beta or minimizing asymmetric FP/FN cost.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Tune thresholds on JSONL:

```bash
ml-threshold-tuner predictions.jsonl --fn-cost 10 --json
```

3. Recall-weighted F2:

```bash
ml-threshold-tuner predictions.jsonl --beta 2 --json
```

## Architecture

Sweep rows carry tp/fp/fn/tn and precision/recall per candidate threshold. F-beta uses the standard weighted harmonic mean; cost selection minimizes `fp_cost*FP + fn_cost*FN` with first-best tie-breaking.

## Usage

```python
from ml_threshold_tuner import best_fbeta_threshold

best = best_fbeta_threshold(labels, scores, beta=1.0)
print(best["threshold"])
```

CLI flags: positional `data` (or `-`), `--label`, `--score`, `--beta`, `--fp-cost`, `--fn-cost`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
