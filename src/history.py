# #### Epoch history, learning curves, and cross-validation summaries.
from pathlib import Path

import pandas as pd

METRICS = ("loss", "iou", "dice", "precision", "recall", "background_iou", "miou")


def record_epoch(path, epoch, train_results, valid_results, seconds, threshold):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"epoch": epoch, "seconds": seconds, "threshold": threshold}
    for split, results in (("train", train_results), ("valid", valid_results)):
        row.update({f"{split}_{key}": results[key] for key in METRICS})
    history = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not history.empty:
        # Discard any rows beyond the checkpoint from which this run resumed.
        history = history.loc[history["epoch"] < epoch]
    history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    consecutive = history["epoch"].diff().eq(1)
    for split in ("train", "valid"):
        for metric in METRICS:
            column = f"{split}_{metric}"
            change = history[column].diff().where(consecutive)
            suffix = "drop" if metric == "loss" else "change"
            history[f"{column}_{suffix}"] = -change if metric == "loss" else change
    temporary = path.with_name(path.name + ".tmp")
    history.to_csv(temporary, index=False)
    temporary.replace(path)


def plot_history(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    history = pd.read_csv(path)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ("loss", "iou", "dice")):
        for split in ("train", "valid"):
            ax.plot(history["epoch"], history[f"{split}_{metric}"], label=split)
        ax.set(xlabel="Epoch", ylabel=metric, title=metric)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path.with_name("learning_curves.png"), dpi=160)
    plt.close(fig)


def summarize_folds(run_dir, n_folds):
    rows = []
    for fold in range(1, n_folds + 1):
        history = pd.read_csv(Path(run_dir) / f"fold_{fold}" / "history.csv")
        if not history["valid_iou"].notna().any():
            raise ValueError(f"Fold {fold} has no defined validation lake IoU")
        best = history.loc[history["valid_iou"].idxmax()]
        rows.append({"fold": fold, "epoch": int(best["epoch"]), **{
            key: best[f"valid_{key}"] for key in METRICS
        }})
    scores = pd.DataFrame(rows)
    scores.to_csv(Path(run_dir) / "fold_scores.csv", index=False)
    summary = scores[list(METRICS)].agg(["mean", "std", "count"])
    summary.to_csv(Path(run_dir) / "cv_summary.csv", index_label="statistic")
    print("\nFold-selected validation scores (not independent test scores):")
    print(summary.to_string())
