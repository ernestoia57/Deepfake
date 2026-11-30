"""Reproduce the exploratory v4.10 A-D training history figures.

No model checkpoint loading, retraining, test access or test predictions.
Requires matplotlib (not needed for the model environment itself):
    python -m pip install "matplotlib>=3.8,<4"
Usage from repo root:
    python docs/scripts/plot_v410_histories.py --root . --out docs/figures/v4_10
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

RUNS = {
    "A": "runs/v4_10_fusion_A_15ep_s42/history.json",
    "B": "runs/v4_10_fusion_B_30ep_s42/history.json",
    "C": "runs/v4_10_fusion_C_cosine_s42/history.json",
    "D": "runs/v4_10_fusion_D_cosine_ema_s42/history.json",
}
PLOTS = (
    ("video_auc", "ROC-AUC de validación por época", "ROC-AUC", "01_auc_validacion.png"),
    ("balanced_accuracy_at_0_5", "Balanced accuracy (umbral 0,5)", "Balanced accuracy",
     "02_accuracy_validacion.png"),
    ("train_loss", "Pérdida de entrenamiento por época", "Train loss",
     "03_perdida_entrenamiento.png"),
    ("learning_rate", "Learning rate por época", "Learning rate",
     "04_learning_rate.png"),
)
NAMES = {
    "A": "A · 15 épocas / LR constante",
    "B": "B · 30 épocas / LR constante",
    "C": "C · Cosine + warmup",
    "D": "D · Cosine + warmup + EMA",
}


def _read(path, expected_epochs):
    records = json.loads(path.read_text(encoding="utf8"))
    if len(records) != expected_epochs:
        raise ValueError(f"{path}: expected {expected_epochs} epochs")
    if [r["epoch"] for r in records] != list(range(1, expected_epochs + 1)):
        raise ValueError(f"{path}: missing or duplicate epoch")
    for item in records:
        if item["videos"] != 296:
            raise ValueError(f"{path}: unexpected validation size")
        for metric in ("train_loss", "learning_rate", "video_auc",
                       "balanced_accuracy_at_0_5", "eer_approx"):
            value = item[metric]
            if not isinstance(value, (int, float)) or not float("-inf") < value < float("inf"):
                raise ValueError(f"{path}: non-finite {metric}")
    return records


def build(root, out):
    # Local import: matplotlib is only required when creating publication figures.
    import matplotlib.pyplot as plt

    paths = {name: root / relative for name, relative in RUNS.items()}
    histories = {name: _read(path, 15 if name == "A" else 30)
                 for name, path in paths.items()}
    if histories["A"] != histories["B"][:15]:
        raise ValueError("A and B are not the same first-15-epoch trajectory")
    for field in ("train_loss", "learning_rate"):
        if any(c[field] != d[field]
               for c, d in zip(histories["C"], histories["D"])):
            raise ValueError(f"C and D unexpectedly have different {field}")

    out.mkdir(parents=True, exist_ok=True)
    for field, title, ylabel, filename in PLOTS:
        fig = plt.figure(figsize=(10, 5.6))
        ax = fig.add_subplot(111)
        for name, records in histories.items():
            if field in ("train_loss", "learning_rate") and name == "D":
                continue  # The underlying optimization trajectory is identical to C.
            label = ("C y D · misma trayectoria" if name == "C" and
                     field in ("train_loss", "learning_rate") else NAMES[name])
            ax.plot([r["epoch"] for r in records], [r[field] for r in records],
                    linewidth=2, linestyle="--" if name == "D" else "-",
                    label=label)
            if field == "video_auc":
                best = max(records, key=lambda r: r[field])
                ax.scatter([best["epoch"]], [best[field]], s=45, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Época")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        if field == "video_auc":
            ax.set_ylim(0.68, 1)
        elif field == "balanced_accuracy_at_0_5":
            ax.set_ylim(0.60, 1)
        elif field == "learning_rate":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9, loc="lower right" if field in (
            "video_auc", "balanced_accuracy_at_0_5") else "upper right")
        fig.tight_layout()
        fig.savefig(out / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)

    summary = []
    for name, records in histories.items():
        best = max(records, key=lambda r: r["video_auc"])
        best_accuracy = max(records, key=lambda r: r["balanced_accuracy_at_0_5"])
        summary.append({
            "experiment": name,
            "epochs": len(records),
            "best_auc_epoch": best["epoch"],
            "best_auc": best["video_auc"],
            "accuracy_at_best_auc_checkpoint": best["balanced_accuracy_at_0_5"],
            "best_accuracy_epoch_not_selected": best_accuracy["epoch"],
            "best_accuracy_not_selected": best_accuracy["balanced_accuracy_at_0_5"],
            "first_train_loss": records[0]["train_loss"],
            "last_train_loss": records[-1]["train_loss"],
            "validation_weights": best["validation_weights"],
            "file_sha256": hashlib.sha256(paths[name].read_bytes()).hexdigest(),
        })
    with (out / "resumen_experimentos_AD.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps({"plots": [name for *_, name in PLOTS],
                      "summary": str(out / "resumen_experimentos_AD.csv"),
                      "best_auc": {r["experiment"]: r["best_auc"] for r in summary}},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Repository directory containing runs/")
    parser.add_argument("--out", type=Path, default=Path("docs/figures/v4_10"))
    args = parser.parse_args()
    build(args.root, args.out)


if __name__ == "__main__":
    main()
