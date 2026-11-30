"""Tests for v4 finalization, without reading or decoding any test videos."""
import csv
import json

import numpy as np
import pytest

from v4 import final_eval as fe


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_crossfit_never_uses_same_source_groups():
    y = np.asarray([0, 1] * 10)
    g = np.asarray([f"source_{i // 2}" for i in range(20)])
    p = np.asarray([0.15, 0.85] * 10)
    m, thresholds = fe._crossfit(y, g, p)
    assert len(thresholds) == 5
    assert m["tn"] == 10 and m["tp"] == 10
    assert m["fp"] == 0 and m["fn"] == 0
    assert all(0.15 < t < 0.85 for t in thresholds)


def test_group_bootstrap_perfect_binary_classification():
    y = np.asarray([0, 1] * 10)
    g = np.asarray([f"source_{i // 2}" for i in range(20)])
    p = np.asarray([.15, .85] * 10)
    ci = fe._group_bootstrap(y, g, p, (p >= .5).astype(int), 100)
    assert ci["roc_auc"] == [1.0, 1.0]
    assert ci["accuracy"] == [1.0, 1.0]
    assert ci["recall_fake"] == [1.0, 1.0]


def test_validation_and_test_predictions_must_be_complete(tmp_path):
    manifest = tmp_path / "manifest.csv"
    records = []
    for split in ("train", "val", "test"):
        for i in range(74):
            for label in (0, 1):
                for twin in (0, 1):
                    records.append({
                        "path": "placeholder", "video_id": f"{split}_{i}_{label}_{twin}",
                        "source_group": f"{split}_{i}", "split": split, "label": label,
                        "manipulation": "synthetic"
                    })
    _csv(manifest, records)
    ids, y, groups = fe._source(manifest, "val")
    assert len(ids) == 296
    assert sum(y) == 148 and len(set(groups)) == 74
    root = tmp_path / "p"
    for seed in fe.SEEDS:
        predictions = [{
            "video_id": r["video_id"], "label": r["label"],
            "probability_fake": .8 if r["label"] else .2,
            "clips": 4
        } for r in records if r["split"] == "val"]
        if seed == 44:
            predictions[0]["clips"] = 2
        _csv(root / f"fusion_s{seed}" / "predictions.csv", predictions)
    with pytest.raises(ValueError, match="wrong label or clip"):
        fe._mean_scores(manifest, root, "val")


def test_dry_run_never_executes_inference(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "freeze.json"
    lock.write_text(json.dumps(dict(schema=1, status="frozen_val_only_no_test_access",
                                    threshold=.54)), encoding="utf8")
    monkeypatch.setattr(fe, "preflight", lambda _: True)
    assert fe.final_test(lock, tmp_path / "out", run_test=False) is None
    assert not (tmp_path / "out").exists()
    output = json.loads(capsys.readouterr().out)
    assert output["test_touched"] is False
    assert output["mode"] == "DRY_RUN"
    assert output["threshold"] == .54
    assert output["output"] == str(tmp_path / "out")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        fe.final_test(lock, tmp_path / "out", run_test=True)


def test_frozen_inputs_must_match_prior_experiment(tmp_path):
    manifest = tmp_path / "manifest.csv"
    index = tmp_path / "index.json"
    manifest.write_text("wrong")
    index.write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        fe._input_check(manifest, index)


def test_freeze_does_not_overwrite_prior_lock(tmp_path):
    out = tmp_path / "freeze.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError, match="already exists"):
        fe.freeze("missing", "missing", "missing", "missing",
                  ["a", "b", "c"], out)
