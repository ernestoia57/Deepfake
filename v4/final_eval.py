"""Lock the selected 3-seed v4.9 fusion ensemble on VAL, then evaluate TEST once.

Trusted local PyTorch checkpoints only; no training or post-test selection.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold

from .decision_eval import _confusion_metrics, _select_threshold
from .manifest import read_manifest
from .paired_stats import _read_predictions
from .window_index import load_index, sha256_file

SEEDS = (42, 43, 44)
MANIFEST_SHA = "a0a1eff7dfe120da715a6a04d02d955d32d9bc1910aafbf0e1066cedad128b48"
INDEX_SHA = "83508a7bdf64e62e37eacb2c83ddd4ea8e4b6eea7ac82d07f3fb8304ec497d78"
CHECKPOINTS = [f"runs/v4_3_fusion_15ep_s{s}/best.pt" for s in SEEDS]
CODE_FILES = ("v4/final_eval.py", "v4/pipeline.py", "v4/dataset.py",
              "v4/frequency.py", "v4/models.py", "v4/window_index.py",
              "v4/decision_eval.py", "v4/paired_stats.py")


def _absolute(path):
    return str(Path(path).resolve())


def _fingerprints():
    return {path: sha256_file(path) for path in CODE_FILES}


def _input_check(manifest, index):
    if sha256_file(manifest) != MANIFEST_SHA or sha256_file(index) != INDEX_SHA:
        raise ValueError("Manifest or 4-window index SHA256 differs from recorded v4.9 experiment")
    windows = load_index(index, manifest, frames=16, size=64, face="haar")
    for rec in read_manifest(manifest):
        if rec["split"] in ("val", "test") and len(windows[rec["video_id"]]) < 4:
            raise ValueError(f"Missing 4 valid indexed windows: {rec['video_id']}")


def _source(manifest, split):
    rows = [r for r in read_manifest(manifest) if r["split"] == split]
    by_id = {r["video_id"]: r for r in rows}
    if len(rows) != len(by_id) or len(rows) != 296:
        raise ValueError(f"{split}: unexpected video count/duplicates")
    ids = sorted(by_id)
    y = np.asarray([int(by_id[vid]["label"]) for vid in ids], dtype=int)
    groups = np.asarray([by_id[vid]["source_group"] for vid in ids])
    if (y == 0).sum() != 148 or (y == 1).sum() != 148 or len(set(groups)) != 74:
        raise ValueError(f"{split}: unexpected class balance or source groups")
    return ids, y, groups


def _mean_scores(manifest, root, split):
    ids, y, groups = _source(manifest, split)
    all_scores = []
    for seed in SEEDS:
        csv_path = Path(root) / f"fusion_s{seed}" / "predictions.csv"
        records = _read_predictions(csv_path)
        if set(records) != set(ids):
            raise ValueError(f"{csv_path}: unexpected {split} IDs")
        for i, vid in enumerate(ids):
            label, prob, clips = records[vid]
            if label != y[i] or clips != 4:
                raise ValueError(f"{csv_path}: wrong label or clip count for {vid}")
        all_scores.append(np.asarray([records[vid][1] for vid in ids]))
    return ids, y, groups, np.mean(all_scores, axis=0)


def _crossfit(y, groups, p):
    predictions = np.zeros(len(y), dtype=int)
    thresholds = []
    for train, held in GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups):
        if set(groups[train]) & set(groups[held]) or set(y[train]) != {0, 1}:
            raise ValueError("Invalid source-group crossfit")
        threshold = _select_threshold(y[train], p[train], "balanced_accuracy")
        predictions[held] = (p[held] >= threshold).astype(int)
        thresholds.append(float(threshold))
    return _confusion_metrics(y, predictions), thresholds


def freeze(manifest, index, baseline_index, predictions_root, checkpoints, out):
    if Path(out).exists():
        raise FileExistsError(f"Frozen protocol already exists: {out}")
    if len(checkpoints) != 3:
        raise ValueError("Three checkpoints ordered by seed 42, 43, 44 are required")
    _input_check(manifest, index)
    ckpt_data, pred_data = [], []
    for seed, path in zip(SEEDS, checkpoints):
        # Only load checkpoints created locally by this research project.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = payload["config"]
        required = dict(mode="fusion", frames=16, size=64, face="haar",
                        frequency="fft", filter_mode="median", temporal="gru",
                        seed=seed)
        for key, value in required.items():
            if config.get(key) != value:
                raise ValueError(f"{path}: unexpected {key}")
        if config.get("fft_control", "original") != "original":
            raise ValueError(f"{path}: altered frequency control")
        if _absolute(config["manifest"]) != _absolute(manifest):
            raise ValueError(f"{path}: wrong original manifest")
        if _absolute(config["window_index"]) != _absolute(baseline_index):
            raise ValueError(f"{path}: wrong v4.3 training index")
        config_file = Path(path).with_name("config.json")
        meta = json.loads(config_file.read_text(encoding="utf8"))
        if meta.get("train", {}).get("epochs") != 15 or meta.get("config") != config:
            raise ValueError(f"{path}: wrong training budget or mismatched metadata")
        ckpt = dict(seed=seed, path=_absolute(path), sha256=sha256_file(path),
                    config_sha256=sha256_file(config_file), best_epoch=int(payload["epoch"]))
        ckpt_data.append(ckpt)
        folder = Path(predictions_root) / f"fusion_s{seed}"
        csv_file, meta_file = folder / "predictions.csv", folder / "experiment_meta.json"
        saved = json.loads(meta_file.read_text(encoding="utf8"))
        expected = dict(candidate=f"fusion_s{seed}", split="val", clips=4,
                        checkpoint_path=_absolute(path),
                        checkpoint_sha256=ckpt["sha256"],
                        manifest_sha256=sha256_file(manifest), index_sha256=sha256_file(index))
        if saved != expected:
            raise ValueError(f"{meta_file}: mismatched multiclip provenance")
        pred_data.append(dict(seed=seed, path=_absolute(csv_file),
                              sha256=sha256_file(csv_file),
                              metadata_path=_absolute(meta_file),
                              metadata_sha256=sha256_file(meta_file)))
    ids, y, groups, p = _mean_scores(manifest, predictions_root, "val")
    crossfit, thresholds = _crossfit(y, groups, p)
    auc = float(roc_auc_score(y, p))
    if tuple(crossfit[k] for k in ("tn", "fp", "fn", "tp")) != (143, 5, 9, 139):
        raise ValueError("Four-clip validation confusion does not reproduce v4.9")
    if abs(auc - 0.985436449963477) > 1e-8:
        raise ValueError("Four-clip validation AUC does not reproduce v4.9")
    threshold = float(_select_threshold(y, p, "balanced_accuracy"))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid selected threshold")
    lock = dict(
        schema=1, status="frozen_val_only_no_test_access",
        model="fusion_mean_s42_s43_s44_c4",
        manifest=dict(path=_absolute(manifest), sha256=sha256_file(manifest)),
        index=dict(path=_absolute(index), sha256=sha256_file(index)),
        baseline_index=dict(path=_absolute(baseline_index),
                            sha256=sha256_file(baseline_index)),
        checkpoints=ckpt_data, predictions=pred_data,
        threshold=threshold, threshold_objective="balanced_accuracy",
        validation=dict(videos=len(ids), source_groups=len(set(groups)),
                        auc=auc, crossfit_metrics=crossfit,
                        crossfit_thresholds=thresholds),
        code_sha256=_fingerprints(),
        limitations=[
            "Validation post-checkpoint-selection metrics are exploratory.",
            "Fold-specific crossfit thresholds are not the final operating threshold.",
            "The frozen threshold is fitted on full validation, never on test.",
            "FF++ RAW YouTube/Deepfakes test does not establish cross-method robustness."])
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8") as f:
        json.dump(lock, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(freeze=str(out), val_auc=auc,
                          crossfit=crossfit, frozen_threshold=threshold,
                          test_touched=False), indent=2))
    return lock


def preflight(lock):
    if lock.get("schema") != 1 or lock.get("status") != "frozen_val_only_no_test_access":
        raise ValueError("Invalid frozen protocol")
    if lock["manifest"]["sha256"] != MANIFEST_SHA or lock["index"]["sha256"] != INDEX_SHA:
        raise ValueError("Unexpected research dataset")
    inputs = [lock["manifest"], lock["index"], lock["baseline_index"]]
    inputs += lock["checkpoints"] + lock["predictions"]
    for record in inputs:
        if sha256_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Frozen artifact changed: {record['path']}")
    for checkpoint in lock["checkpoints"]:
        if sha256_file(Path(checkpoint["path"]).with_name("config.json")) != checkpoint["config_sha256"]:
            raise ValueError("Checkpoint training metadata changed")
    for prediction in lock["predictions"]:
        if sha256_file(prediction["metadata_path"]) != prediction["metadata_sha256"]:
            raise ValueError("Validation prediction metadata changed")
    if [c["seed"] for c in lock["checkpoints"]] != list(SEEDS):
        raise ValueError("Changed checkpoint selection")
    if _fingerprints() != lock["code_sha256"]:
        raise ValueError("Inference code changed after freeze")
    if not np.isfinite(lock["threshold"]) or not 0 <= lock["threshold"] <= 1:
        raise ValueError("Invalid threshold")
    if lock["threshold_objective"] != "balanced_accuracy":
        raise ValueError("Changed threshold objective")
    _input_check(lock["manifest"]["path"], lock["index"]["path"])
    return True


def _group_bootstrap(y, groups, p, binary, draws):
    if draws < 100:
        raise ValueError("Bootstrap draws must be >=100")
    unique, inv = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(inv == i) for i in range(len(unique))]
    rng = np.random.default_rng(2026)
    names = ("accuracy", "precision_fake", "recall_fake",
             "f1_fake", "specificity_real", "roc_auc")
    sims = {name: [] for name in names}
    for _ in range(draws):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        ii = np.concatenate([blocks[i] for i in chosen])
        if set(y[ii]) != {0, 1}:
            continue
        m = _confusion_metrics(y[ii], binary[ii])
        for name in names[:-1]:
            sims[name].append(m[name])
        sims["roc_auc"].append(float(roc_auc_score(y[ii], p[ii])))
    if len(sims["roc_auc"]) < 100:
        raise ValueError("Too few valid grouped bootstrap samples")
    return {k: [float(v) for v in np.quantile(vals, (0.025, 0.975))]
            for k, vals in sims.items()}


def final_test(lock_file, out, batch=4, workers=0, bootstrap=2000, run_test=False):
    lock = json.loads(Path(lock_file).read_text(encoding="utf8"))
    preflight(lock)
    if batch < 1 or workers < 0 or bootstrap < 100:
        raise ValueError("Invalid batch, workers or bootstrap")
    if Path(out).exists():
        raise FileExistsError(f"Test output already exists; refusing overwrite: {out}")
    if not run_test:
        print(json.dumps(dict(mode="DRY_RUN", test_touched=False,
                              threshold=lock["threshold"], output=str(out)), indent=2))
        return None
    # A single user-authorized test evaluation. Do not retune after the report.
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    for checkpoint in lock["checkpoints"]:
        seed = checkpoint["seed"]
        dest = root / "individual_models" / f"fusion_s{seed}"
        command = [sys.executable, "-m", "v4.pipeline", "evaluate",
                   "--checkpoint", checkpoint["path"],
                   "--manifest", lock["manifest"]["path"],
                   "--window-index", lock["index"]["path"],
                   "--split", "test", "--clips", "4", "--batch", str(batch),
                   "--workers", str(workers), "--bootstrap", "0", "--out", str(dest)]
        print(f"[final test] fusion_s{seed}", flush=True)
        subprocess.run(command, check=True)
    ids, y, groups, p = _mean_scores(lock["manifest"]["path"],
                                      root / "individual_models", "test")
    binary = (p >= lock["threshold"]).astype(int)
    m = _confusion_metrics(y, binary)
    m.update(roc_auc=float(roc_auc_score(y, p)),
             average_precision_fake=float(average_precision_score(y, p)),
             brier_score=float(brier_score_loss(y, p)))
    ci = _group_bootstrap(y, groups, p, binary, bootstrap)
    predictions = root / "ensemble_test_predictions.csv"
    with predictions.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(("video_id", "label", "source_group", "probability_fake",
                         "decision_fake", "clips"))
        writer.writerows((vid, int(label), group, float(prob), int(pred), 4)
                         for vid, label, group, prob, pred
                         in zip(ids, y, groups, p, binary))
    report = dict(status="final_frozen_holdout_evaluation", model=lock["model"],
                  freeze_sha256=sha256_file(lock_file), test_videos=len(y),
                  test_source_groups=len(set(groups)),
                  fixed_val_threshold=lock["threshold"], metrics=m,
                  grouped_bootstrap_ci95_conditional=ci,
                  bootstrap_draws=bootstrap, bootstrap_seed=2026,
                  ensemble_csv_sha256=sha256_file(predictions),
                  limitation="Single FF++ RAW/Deepfakes holdout; no post-test selection")
    report_path = root / "final_test_report.json"
    with report_path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(report=str(report_path), metrics=m, ci95=ci), indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Frozen v4.9 ensemble final protocol")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze", help="Freeze only from validation")
    p.add_argument("--manifest", default="manifests/ffpp_v4_youtube_pairs.csv")
    p.add_argument("--index", default="runs/v4_9_windows_f16_s64_eval4.json")
    p.add_argument("--baseline-index", default="runs/v4_3_windows_f16_s64_eval2.json")
    p.add_argument("--predictions-root", default="runs/v4_9_multiclip_val/c4")
    p.add_argument("--checkpoints", nargs=3, default=CHECKPOINTS)
    p.add_argument("--out", default="runs/v4_final/freeze.json")
    q = sub.add_parser("test", help="Only preflight unless --run-test is supplied")
    q.add_argument("--lock", default="runs/v4_final/freeze.json")
    q.add_argument("--out", default="runs/v4_final/test_once")
    q.add_argument("--batch", type=int, default=4)
    q.add_argument("--workers", type=int, default=0)
    q.add_argument("--bootstrap", type=int, default=2000)
    q.add_argument("--run-test", action="store_true",
                   help="Explicit user authorization: run final holdout once")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.manifest, args.index, args.baseline_index,
               args.predictions_root, args.checkpoints, args.out)
    else:
        final_test(args.lock, args.out, batch=args.batch,
                   workers=args.workers, bootstrap=args.bootstrap,
                   run_test=args.run_test)


if __name__ == "__main__":
    main()
