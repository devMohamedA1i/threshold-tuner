"""Optimal classification threshold search (F-beta and cost matrix)."""

from __future__ import annotations


def sweep_thresholds(labels, scores):
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels/scores must be non-empty and aligned")
    candidates = sorted({float(s) for s in scores})
    rows = []
    for threshold in candidates:
        tp = fp = fn = tn = 0
        for y, s in zip(labels, scores, strict=True):
            pred = s >= threshold
            if pred and y:
                tp += 1
            elif pred:
                fp += 1
            elif y:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
            }
        )
    return rows


def fbeta(precision, recall, beta=1.0):
    if precision + recall == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def best_fbeta_threshold(labels, scores, beta=1.0):
    best = None
    for row in sweep_thresholds(labels, scores):
        value = round(fbeta(row["precision"], row["recall"], beta), 6)
        if best is None or value > best["fbeta"]:
            best = {**row, "fbeta": value}
    return best


def best_cost_threshold(labels, scores, fp_cost=1.0, fn_cost=1.0):
    best = None
    for row in sweep_thresholds(labels, scores):
        cost = fp_cost * row["fp"] + fn_cost * row["fn"]
        if best is None or cost < best["cost"]:
            best = {**row, "cost": cost}
    return best


def precision_recall_curve(labels, scores):
    return [
        (row["threshold"], round(row["precision"], 6), round(row["recall"], 6))
        for row in sweep_thresholds(labels, scores)
    ]
