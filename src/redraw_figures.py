import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_numeric_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {}
    if not rows:
        return data
    for key in rows[0].keys():
        values = []
        numeric = True
        for row in rows:
            value = row[key]
            if value == "":
                values.append(np.nan)
                continue
            try:
                values.append(float(value))
            except ValueError:
                numeric = False
                break
        if numeric:
            data[key] = np.asarray(values, dtype=float)
        else:
            data[key] = [row[key] for row in rows]
    return data


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass
    return plt


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt = fig.axes[0].figure.canvas.manager
    del plt


def plot_loss_curve(history, figures_dir, plt):
    epochs = history["epoch"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="best")

    axes[1].plot(epochs, history["train_mse_loss"], label="Train MSE Component", linewidth=1.8)
    axes[1].plot(epochs, history["val_mse_loss"], label="Validation MSE Component", linewidth=1.8)
    axes[1].plot(epochs, history["train_rank_loss"], label="Train Rank Loss Component", linewidth=1.5)
    axes[1].plot(epochs, history["val_rank_loss"], label="Validation Rank Loss Component", linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss Component")
    axes[1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "loss_curve.png", dpi=180)
    plt.close(fig)


def plot_validation_metrics(history, figures_dir, plt):
    epochs = history["epoch"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(epochs, history["val_mae"], label="Validation MAE", linewidth=2)
    axes[0].plot(epochs, history["val_rmse"], label="Validation RMSE", linewidth=2)
    axes[0].set_title("Validation Error Metrics")
    axes[0].set_ylabel("Error")
    axes[0].legend(loc="best")

    axes[1].plot(epochs, history["val_ic"], label="Validation Pearson IC", linewidth=2)
    axes[1].plot(epochs, history["val_rank_ic"], label="Validation Spearman RankIC", linewidth=2)
    axes[1].axhline(0.0, color="black", linewidth=1, linestyle="--", label="Zero Reference")
    axes[1].set_title("Validation Cross-sectional Correlation")
    axes[1].set_ylabel("Correlation")
    axes[1].legend(loc="best")

    axes[2].plot(epochs, history["val_directional_accuracy"], label="Validation Directional Accuracy", linewidth=2)
    axes[2].axhline(0.5, color="black", linewidth=1, linestyle="--", label="Random Direction Baseline")
    axes[2].set_title("Validation Directional Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "validation_metrics.png", dpi=180)
    plt.close(fig)


def read_prediction_aggregates(path):
    by_offset = defaultdict(lambda: {"target_sum": 0.0, "pred_sum": 0.0, "count": 0})
    actual = []
    pred = []
    residual = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            valid = float(row["valid_mask"]) > 0.5
            if not valid:
                continue
            target = float(row["target"])
            prediction = float(row["prediction"])
            offset = int(float(row["offset"]))
            by_offset[offset]["target_sum"] += target
            by_offset[offset]["pred_sum"] += prediction
            by_offset[offset]["count"] += 1
            actual.append(target)
            pred.append(prediction)
            residual.append(prediction - target)

    offsets = np.asarray(sorted(by_offset.keys()), dtype=int)
    target_mean = np.asarray([by_offset[o]["target_sum"] / by_offset[o]["count"] for o in offsets], dtype=float)
    pred_mean = np.asarray([by_offset[o]["pred_sum"] / by_offset[o]["count"] for o in offsets], dtype=float)
    return offsets, target_mean, pred_mean, np.asarray(actual), np.asarray(pred), np.asarray(residual)


def plot_prediction_vs_actual(offsets, target_mean, pred_mean, figures_dir, plt):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(offsets, target_mean, label="Actual Cross-sectional Mean", linewidth=2)
    ax.plot(offsets, pred_mean, label="Predicted Cross-sectional Mean", linewidth=2)
    ax.axhline(0.0, color="black", linewidth=1, linestyle="--", label="Zero Return")
    ax.set_title("Prediction vs Actual Cross-sectional Mean Return")
    ax.set_xlabel("Offset")
    ax.set_ylabel("Mean Return")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "prediction_vs_actual.png", dpi=180)
    plt.close(fig)


def corrcoef_safe(x, y):
    if x.size < 2:
        return np.nan
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if denom <= 1e-12:
        return np.nan
    return float(np.sum(x * y) / denom)


def plot_prediction_scatter(actual, pred, figures_dir, plt):
    rng = np.random.default_rng(42)
    sample_size = min(50000, actual.size)
    if actual.size > sample_size:
        indices = rng.choice(actual.size, size=sample_size, replace=False)
        actual_plot = actual[indices]
        pred_plot = pred[indices]
    else:
        actual_plot = actual
        pred_plot = pred
    corr = corrcoef_safe(actual, pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual_plot, pred_plot, s=5, alpha=0.25, label=f"Valid Samples (shown={sample_size}, total={actual.size})")
    lo = float(min(np.min(actual), np.min(pred)))
    hi = float(max(np.max(actual), np.max(pred)))
    ax.plot([lo, hi], [lo, hi], color="red", linewidth=1.5, label="Ideal: prediction = actual")
    ax.set_title(f"Prediction Scatter (Pearson corr={corr:.4f})")
    ax.set_xlabel("Actual Return")
    ax.set_ylabel("Predicted Return")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "prediction_scatter.png", dpi=180)
    plt.close(fig)


def plot_residual_distribution(residual, figures_dir, plt):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(residual, bins=100, alpha=0.75, label="Prediction Residuals")
    ax.axvline(0.0, color="black", linewidth=1.2, linestyle="--", label="Zero Error")
    ax.axvline(float(np.mean(residual)), color="red", linewidth=1.5, label=f"Mean Error = {np.mean(residual):.6f}")
    ax.set_title("Residual Distribution")
    ax.set_xlabel("Prediction - Actual")
    ax.set_ylabel("Count")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "residual_distribution.png", dpi=180)
    plt.close(fig)


def plot_graph_statistics(run_dir, figures_dir, plt):
    graph_path = run_dir / "graph_cache" / "graphs.pt"
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    if not graph_path.exists():
        axes[0].text(0.5, 0.5, "No graph cache found", ha="center", va="center")
        axes[0].legend(["Graph cache missing"], loc="best")
        axes[1].axis("off")
    else:
        import torch
        graphs = torch.load(graph_path, map_location="cpu", weights_only=False)
        keys = np.asarray(sorted(graphs.keys()), dtype=int)
        pos_edges = np.asarray([graphs[int(k)]["stats"]["num_positive_edges"] for k in keys], dtype=float)
        neg_edges = np.asarray([graphs[int(k)]["stats"]["num_negative_edges"] for k in keys], dtype=float)
        isolated = np.asarray([graphs[int(k)]["stats"]["isolated_node_ratio"] for k in keys], dtype=float)
        pos_weight = np.asarray([graphs[int(k)]["stats"]["avg_positive_weight"] for k in keys], dtype=float)
        neg_weight = np.asarray([graphs[int(k)]["stats"]["avg_negative_abs_weight"] for k in keys], dtype=float)

        axes[0].plot(keys, pos_edges, label="Positive Edge Count", linewidth=2)
        axes[0].plot(keys, neg_edges, label="Negative Edge Count", linewidth=2)
        axes[0].set_title("Dynamic Signed Graph Edge Counts")
        axes[0].set_ylabel("Edges")
        axes[0].legend(loc="best")

        axes[1].plot(keys, pos_weight, label="Average Positive Edge Weight", linewidth=2)
        axes[1].plot(keys, neg_weight, label="Average Negative Edge |Weight|", linewidth=2)
        axes[1].plot(keys, isolated, label="Isolated Node Ratio", linewidth=1.8)
        axes[1].set_title("Dynamic Signed Graph Weights and Isolation")
        axes[1].set_xlabel("Graph Cache Offset")
        axes[1].set_ylabel("Value")
        axes[1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "graph_statistics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Redraw Signed StockMixer figures with matplotlib legends.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    figures_dir = run_dir / "figures"
    tables_dir = run_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt = setup_matplotlib()
    history = read_numeric_csv(tables_dir / "history.csv")
    plot_loss_curve(history, figures_dir, plt)
    plot_validation_metrics(history, figures_dir, plt)

    offsets, target_mean, pred_mean, actual, pred, residual = read_prediction_aggregates(tables_dir / "predictions.csv")
    plot_prediction_vs_actual(offsets, target_mean, pred_mean, figures_dir, plt)
    plot_prediction_scatter(actual, pred, figures_dir, plt)
    plot_residual_distribution(residual, figures_dir, plt)
    plot_graph_statistics(run_dir, figures_dir, plt)
    print(f"Redrew figures in: {figures_dir}")


if __name__ == "__main__":
    main()
