import json

from ml_threshold_tuner import best_cost_threshold, best_fbeta_threshold, precision_recall_curve
from ml_threshold_tuner.cli import main

LABELS = [0, 0, 0, 1, 1, 1]
SCORES = [0.05, 0.2, 0.6, 0.4, 0.7, 0.95]


def test_fbeta_and_cost():
    best = best_fbeta_threshold(LABELS, SCORES, beta=1.0)
    assert best["fbeta"] >= 0.8
    costly = best_cost_threshold(LABELS, SCORES, fp_cost=1, fn_cost=10)
    assert costly["fn"] <= 1
    curve = precision_recall_curve(LABELS, SCORES)
    assert curve[0][0] == min(SCORES)


def test_cli(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    data.write_text(
        "\n".join(json.dumps({"label": y, "score": s}) for y, s in zip(LABELS, SCORES, strict=True))
    )
    assert main([str(data), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "fbeta" in payload and "cost" in payload
