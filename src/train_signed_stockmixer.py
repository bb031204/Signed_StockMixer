import argparse
import contextlib
import csv
import io
import json
import os
import pickle
import random
import struct
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from graph_utils import RollingSignedGraphProvider
from model import SignedStockMixer, StockMixer, get_loss


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class SimpleProgress:
    def __init__(self, iterable, total=None, desc="", log_every=10):
        self.iterable = iterable
        self.total = total if total is not None else len(iterable)
        self.desc = desc
        self.log_every = max(1, log_every)
        self.start_time = None
        self.postfix = ""
        self.last_line_len = 0

    def set_postfix(self, **kwargs):
        if not kwargs:
            self.postfix = ""
            return
        self.postfix = " | " + ", ".join(f"{key}={value}" for key, value in kwargs.items())

    @staticmethod
    def make_bar(current, total, width=30):
        ratio = current / max(1, total)
        filled = int(round(ratio * width))
        return "=" * filled + "-" * (width - filled)

    def __iter__(self):
        self.start_time = time.time()
        for index, item in enumerate(self.iterable, start=1):
            yield item
            if index == 1 or index == self.total or index % self.log_every == 0:
                self.render(index)
        if self.total == 0:
            self.render(0)
        self.finish_line()

    def render(self, index):
        elapsed = time.time() - self.start_time
        rate = elapsed / max(1, index)
        remaining = rate * max(0, self.total - index)
        pct = index / max(1, self.total) * 100.0
        bar = self.make_bar(index, self.total)
        line = (
            f"{self.desc}: {pct:6.2f}% [{bar}] {index}/{self.total} "
            f"[elapsed {format_duration(elapsed)}, ETA {format_duration(remaining)}]{self.postfix}"
        )
        padding = " " * max(0, self.last_line_len - len(line))
        stream = sys.__stdout__
        stream.write("\r" + line + padding)
        stream.flush()
        self.last_line_len = len(line)

    def finish_line(self):
        if self.last_line_len:
            sys.__stdout__.write("\n")
            sys.__stdout__.flush()


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def format_number(value, digits=8):
    if value is None:
        return "N/A"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return "N/A"
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return text


def progress_iter(iterable, total=None, desc="", leave=False):
    total = total if total is not None else len(iterable)
    log_every = max(1, total // 100)
    return SimpleProgress(iterable, total=total, desc=desc, log_every=log_every)


def parse_args():
    parser = argparse.ArgumentParser(description="Train StockMixer or Signed StockMixer.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"), help="YAML config path.")
    parser.add_argument("--model-name", choices=["stockmixer", "signed_stockmixer"], default=None)
    parser.add_argument("--market-name", choices=["NASDAQ", "NYSE", "SP500"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lookback-length", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--valid-index", type=int, default=None)
    parser.add_argument("--test-index", type=int, default=None)
    parser.add_argument("--market-hidden-dim", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--graph-window", type=int, default=None)
    parser.add_argument("--graph-update-interval", type=int, default=None)
    parser.add_argument("--pos-threshold", type=float, default=None)
    parser.add_argument("--neg-threshold", type=float, default=None)
    parser.add_argument("--topk-positive", type=int, default=None)
    parser.add_argument("--topk-negative", type=int, default=None)
    parser.add_argument("--min-overlap", type=int, default=None)
    parser.add_argument("--graph-variant", choices=["signed", "positive_only"], default=None)
    parser.add_argument("--binary-graph", dest="binary_graph", action="store_true", default=None)
    parser.add_argument("--no-binary-graph", dest="binary_graph", action="store_false")
    parser.add_argument("--use-edge-weight", dest="use_edge_weight", action="store_true", default=None)
    parser.add_argument("--no-edge-weight", dest="use_edge_weight", action="store_false")
    parser.add_argument("--shuffle-train-offsets", dest="shuffle_train_offsets", action="store_true", default=None)
    parser.add_argument("--no-shuffle-train-offsets", dest="shuffle_train_offsets", action="store_false")
    parser.add_argument("--max-train-offsets", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--max-eval-offsets", type=int, default=None, help="Optional smoke-test limit.")
    return parser.parse_args()


def default_config():
    config = {
        "model": {
            "name": "signed_stockmixer",
            "dropout": 0.1,
            "market_hidden_dim": 20,
        },
        "data": {
            "market_name": "NASDAQ",
            "dataset_path": "dataset/NASDAQ",
            "lookback_length": 16,
            "steps": 1,
            "valid_index": 756,
            "test_index": 1008,
        },
        "graph": {
            "mode": "dynamic_rolling_graph",
            "variant": "signed",
            "graph_window": 20,
            "graph_update_interval": 5,
            "pos_threshold": 0.3,
            "neg_threshold": 0.3,
            "topk_positive": 5,
            "topk_negative": 5,
            "min_overlap": 10,
            "use_edge_weight": True,
            "binary_graph": False,
        },
        "training": {
            "seed": 42,
            "epochs": 100,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "patience": 15,
            "shuffle_train_offsets": True,
            "device": "auto",
            "alpha": 0.1,
            "max_train_offsets": None,
            "max_eval_offsets": None,
            "neutralize_market": False,
        },
        "loss": {
            "use_original_stockmixer_loss": True,
            "rank_loss_alpha": 0.1,
            "definition": "MSE(return_ratio, gt) + alpha * pairwise ranking loss",
        },
    }
    return config


def deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config_file(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return loaded


def set_if_provided(config, section, key, value):
    if value is not None:
        config[section][key] = value


def make_config(args):
    config = default_config()
    deep_update(config, load_config_file(args.config))

    set_if_provided(config, "model", "name", args.model_name)
    set_if_provided(config, "model", "dropout", args.dropout)
    set_if_provided(config, "model", "market_hidden_dim", args.market_hidden_dim)

    set_if_provided(config, "data", "market_name", args.market_name)
    set_if_provided(config, "data", "lookback_length", args.lookback_length)
    set_if_provided(config, "data", "steps", args.steps)
    set_if_provided(config, "data", "valid_index", args.valid_index)
    set_if_provided(config, "data", "test_index", args.test_index)

    set_if_provided(config, "graph", "variant", args.graph_variant)
    set_if_provided(config, "graph", "graph_window", args.graph_window)
    set_if_provided(config, "graph", "graph_update_interval", args.graph_update_interval)
    set_if_provided(config, "graph", "pos_threshold", args.pos_threshold)
    set_if_provided(config, "graph", "neg_threshold", args.neg_threshold)
    set_if_provided(config, "graph", "topk_positive", args.topk_positive)
    set_if_provided(config, "graph", "topk_negative", args.topk_negative)
    set_if_provided(config, "graph", "min_overlap", args.min_overlap)
    set_if_provided(config, "graph", "use_edge_weight", args.use_edge_weight)
    set_if_provided(config, "graph", "binary_graph", args.binary_graph)

    set_if_provided(config, "training", "seed", args.seed)
    set_if_provided(config, "training", "epochs", args.epochs)
    set_if_provided(config, "training", "learning_rate", args.learning_rate)
    set_if_provided(config, "training", "weight_decay", args.weight_decay)
    set_if_provided(config, "training", "patience", args.patience)
    set_if_provided(config, "training", "device", args.device)
    set_if_provided(config, "training", "alpha", args.alpha)
    set_if_provided(config, "training", "shuffle_train_offsets", args.shuffle_train_offsets)
    set_if_provided(config, "training", "max_train_offsets", args.max_train_offsets)
    set_if_provided(config, "training", "max_eval_offsets", args.max_eval_offsets)

    market_name = config["data"]["market_name"]
    config["data"]["dataset_path"] = str((PROJECT_ROOT / "dataset" / market_name).relative_to(PROJECT_ROOT))
    config["loss"]["rank_loss_alpha"] = config["training"]["alpha"]
    config["loss"]["use_original_stockmixer_loss"] = True
    config["loss"]["definition"] = "MSE(return_ratio, gt) + alpha * pairwise ranking loss"
    config["config_path"] = str(Path(args.config).resolve() if Path(args.config).is_absolute() else (PROJECT_ROOT / args.config).resolve())
    return config


def create_run_dir(market_name):
    outputs_root = PROJECT_ROOT / "outputs"
    now = datetime.now()
    safe_market = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(market_name)).upper()
    base = outputs_root / f"{now.strftime('%Y%m%d_%H%M%S')}_{safe_market}"
    run_dir = base
    suffix = 1
    while run_dir.exists():
        run_dir = base.with_name(f"{base.name}_{suffix:02d}")
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    for dirname in ["logs", "configs", "checkpoints", "tables", "figures", "graph_cache"]:
        (run_dir / dirname).mkdir()
    return run_dir


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_market_data(market_name, steps):
    dataset_root = PROJECT_ROOT / "dataset"
    if market_name == "SP500":
        data = np.load(dataset_root / "SP500" / "SP500.npy")
        data = data[:, 915:, :]
        price_data = data[:, :, -1]
        mask_data = np.ones((data.shape[0], data.shape[1]), dtype=np.float32)
        eod_data = data.astype(np.float32)
        gt_data = np.zeros((data.shape[0], data.shape[1]), dtype=np.float32)
        for stock in range(data.shape[0]):
            for row in range(steps, data.shape[1]):
                gt_data[stock, row] = (data[stock, row, -1] - data[stock, row - steps, -1]) / data[stock, row - steps, -1]
    else:
        dataset_path = dataset_root / market_name
        with open(dataset_path / "eod_data.pkl", "rb") as f:
            eod_data = pickle.load(f)
        with open(dataset_path / "mask_data.pkl", "rb") as f:
            mask_data = pickle.load(f)
        with open(dataset_path / "gt_data.pkl", "rb") as f:
            gt_data = pickle.load(f)
        with open(dataset_path / "price_data.pkl", "rb") as f:
            price_data = pickle.load(f)
    eod_data = np.asarray(eod_data, dtype=np.float32)
    mask_data = np.asarray(mask_data, dtype=np.float32)
    gt_data = np.asarray(gt_data, dtype=np.float32)
    price_data = np.asarray(price_data, dtype=np.float32)
    assert eod_data.ndim == 3
    assert mask_data.shape == gt_data.shape == price_data.shape == eod_data.shape[:2]
    assert not np.isnan(eod_data).any()
    assert not np.isnan(mask_data).any()
    assert not np.isnan(gt_data).any()
    assert not np.isnan(price_data).any()
    stock_ids = [f"stock_{i}" for i in range(eod_data.shape[0])]
    return eod_data, mask_data, gt_data, price_data, stock_ids


def get_batch(offset, eod_data, mask_data, gt_data, price_data, seq_len, steps):
    input_start_idx = int(offset)
    input_end_idx = input_start_idx + seq_len - 1
    target_idx = input_start_idx + seq_len + steps - 1
    graph_end_idx = input_end_idx
    assert graph_end_idx == input_end_idx
    assert graph_end_idx < target_idx

    mask_window = mask_data[:, input_start_idx: input_start_idx + seq_len + steps]
    target_valid_mask = np.min(mask_window, axis=1)
    return (
        eod_data[:, input_start_idx:input_start_idx + seq_len, :],
        np.expand_dims(target_valid_mask, axis=1),
        np.expand_dims(price_data[:, input_end_idx], axis=1),
        np.expand_dims(gt_data[:, target_idx], axis=1),
    )


def to_device_batch(batch, device):
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in batch)


def move_graph_to_device(graph, device):
    return {
        "pos_edge_index": graph.pos_edge_index.to(device),
        "pos_edge_weight": graph.pos_edge_weight.to(device),
        "neg_edge_index": graph.neg_edge_index.to(device),
        "neg_edge_weight": graph.neg_edge_weight.to(device),
    }


def build_model(config, stock_num, seq_len, feature_num, device):
    if config["model"]["name"] == "stockmixer":
        model = StockMixer(
            stocks=stock_num,
            time_steps=seq_len,
            channels=feature_num,
            market=config["model"]["market_hidden_dim"],
            scale=3,
        )
    else:
        model = SignedStockMixer(
            stocks=stock_num,
            time_steps=seq_len,
            channels=feature_num,
            market=config["model"]["market_hidden_dim"],
            scale=3,
            dropout=config["model"]["dropout"],
        )
    return model.to(device)


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def rankdata_average(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.shape[0]:
        end = start + 1
        while end < values.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def safe_corr(x, y, method="pearson"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 2:
        return np.nan
    if method == "spearman":
        x = rankdata_average(x)
        y = rankdata_average(y)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if denom <= 1e-12:
        return np.nan
    return float(np.sum(x * y) / denom)


def compute_metrics(prediction, ground_truth, mask):
    valid = mask > 0.5
    if not np.any(valid):
        return {"mae": np.nan, "mse": np.nan, "rmse": np.nan, "directional_accuracy": np.nan,
                "IC": np.nan, "RankIC": np.nan, "IC_std": np.nan, "ICIR": np.nan,
                "RankIC_std": np.nan, "RankICIR": np.nan}
    err = (prediction - ground_truth)[valid]
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    da = float(np.mean(np.sign(prediction[valid]) == np.sign(ground_truth[valid])))
    ic_values = []
    rank_ic_values = []
    for col in range(prediction.shape[1]):
        day_valid = valid[:, col]
        if np.sum(day_valid) < 2:
            continue
        ic = safe_corr(prediction[day_valid, col], ground_truth[day_valid, col], "pearson")
        ric = safe_corr(prediction[day_valid, col], ground_truth[day_valid, col], "spearman")
        if np.isfinite(ic):
            ic_values.append(ic)
        if np.isfinite(ric):
            rank_ic_values.append(ric)
    ic_arr = np.asarray(ic_values, dtype=float)
    ric_arr = np.asarray(rank_ic_values, dtype=float)
    metrics = {
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "directional_accuracy": da,
        "IC": float(np.mean(ic_arr)) if ic_arr.size else np.nan,
        "RankIC": float(np.mean(ric_arr)) if ric_arr.size else np.nan,
        "IC_std": float(np.std(ic_arr)) if ic_arr.size else np.nan,
        "RankIC_std": float(np.std(ric_arr)) if ric_arr.size else np.nan,
    }
    metrics["ICIR"] = float(metrics["IC"] / metrics["IC_std"]) if metrics["IC_std"] and np.isfinite(metrics["IC_std"]) else np.nan
    metrics["RankICIR"] = float(metrics["RankIC"] / metrics["RankIC_std"]) if metrics["RankIC_std"] and np.isfinite(metrics["RankIC_std"]) else np.nan
    try:
        from evaluator import evaluate as original_evaluate
        original = original_evaluate(prediction, ground_truth, mask)
        metrics.update({f"original_{k}": float(v) for k, v in original.items()})
    except Exception as exc:
        metrics["original_evaluate_error"] = str(exc)
    return metrics


def evaluate_offsets(model, offsets, arrays, config, device, graph_provider=None, collect_predictions=False, progress_desc="Eval"):
    eod_data, mask_data, gt_data, price_data, stock_ids = arrays
    stock_num = eod_data.shape[0]
    seq_len = config["data"]["lookback_length"]
    steps = config["data"]["steps"]
    alpha = config["training"]["alpha"]
    max_eval_offsets = config["training"].get("max_eval_offsets")
    if max_eval_offsets is not None:
        offsets = offsets[:max_eval_offsets]

    prediction_mat = np.zeros((stock_num, len(offsets)), dtype=np.float32)
    gt_mat = np.zeros((stock_num, len(offsets)), dtype=np.float32)
    mask_mat = np.zeros((stock_num, len(offsets)), dtype=np.float32)
    rows = []
    loss_sum = 0.0
    reg_sum = 0.0
    rank_sum = 0.0
    model.eval()
    stage_start = time.time()
    with torch.no_grad():
        for col, offset in enumerate(progress_iter(offsets, total=len(offsets), desc=progress_desc, leave=False)):
            batch = get_batch(offset, eod_data, mask_data, gt_data, price_data, seq_len, steps)
            data_batch, mask_batch, price_batch, gt_batch = to_device_batch(batch, device)
            if config["model"]["name"] == "stockmixer":
                prediction = model(data_batch)
            else:
                graph = graph_provider.get_graph(offset)
                graph_tensors = move_graph_to_device(graph, device)
                prediction = model(data_batch, node_mask=mask_batch, **graph_tensors)
            cur_loss, cur_reg_loss, cur_rank_loss, cur_rr = get_loss(
                prediction, gt_batch, price_batch, mask_batch, stock_num, alpha
            )
            loss_sum += cur_loss.item()
            reg_sum += cur_reg_loss.item()
            rank_sum += cur_rank_loss.item()
            pred_np = cur_rr[:, 0].detach().cpu().numpy()
            gt_np = gt_batch[:, 0].detach().cpu().numpy()
            mask_np = mask_batch[:, 0].detach().cpu().numpy()
            prediction_mat[:, col] = pred_np
            gt_mat[:, col] = gt_np
            mask_mat[:, col] = mask_np
            if collect_predictions:
                target_idx = int(offset) + seq_len + steps - 1
                for stock_idx, stock_id in enumerate(stock_ids):
                    target = float(gt_np[stock_idx])
                    pred = float(pred_np[stock_idx])
                    valid = float(mask_np[stock_idx])
                    rows.append({
                        "date": target_idx,
                        "offset": int(offset),
                        "stock_id": stock_id,
                        "target": target,
                        "prediction": pred,
                        "error": pred - target,
                        "abs_error": abs(pred - target),
                        "direction_correct": int(np.sign(pred) == np.sign(target)) if valid > 0.5 else "",
                        "valid_mask": valid,
                    })
    denom = max(1, len(offsets))
    metrics = compute_metrics(prediction_mat, gt_mat, mask_mat)
    print(f"{progress_desc} finished in {format_duration(time.time() - stage_start)}")
    return {
        "loss": loss_sum / denom,
        "mse_loss_component": reg_sum / denom,
        "rank_loss_component": rank_sum / denom,
        "metrics": metrics,
        "prediction": prediction_mat,
        "ground_truth": gt_mat,
        "mask": mask_mat,
        "prediction_rows": rows,
    }


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, config, stock_ids, feature_list, graph_provider):
    graph_hash = graph_provider.metadata["graph_config_hash"] if graph_provider is not None else None
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config,
        "stock_order": stock_ids,
        "feature_list": feature_list,
        "seq_len": config["data"]["lookback_length"],
        "steps": config["data"]["steps"],
        "graph_params": config["graph"],
        "graph_cache_config_hash": graph_hash,
    }, path)


def write_environment(run_dir):
    lines = [
        f"python: {sys.version}",
        f"torch: {torch.__version__}",
        f"cuda_available: {torch.cuda.is_available()}",
        f"cuda_device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}",
        f"cwd: {PROJECT_ROOT}",
    ]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.STDOUT).strip()
        lines.append(f"git_commit: {commit}")
    except Exception as exc:
        lines.append(f"git_commit: N/A ({exc})")
    (run_dir / "environment.txt").write_text("\n".join(lines), encoding="utf-8")


def save_predictions(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_history(path, history):
    if not history:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def history_values(history, key):
    return np.asarray([row.get(key, np.nan) for row in history], dtype=float)


def write_png(path, image):
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].astype(np.uint8).tobytes() for row in range(height))

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def draw_line(image, x0, y0, x1, y1, color):
    x0, y0, x1, y1 = map(int, [x0, y0, x1, y1])
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    height, width, _ = image.shape
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            image[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def draw_axes(image):
    height, width, _ = image.shape
    draw_line(image, 50, height - 40, width - 20, height - 40, (30, 30, 30))
    draw_line(image, 50, 20, 50, height - 40, (30, 30, 30))


def map_points(values, width, height):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if np.sum(valid) == 0:
        values = np.zeros_like(values, dtype=float)
        valid = np.ones_like(values, dtype=bool)
    ymin = float(np.nanmin(values[valid]))
    ymax = float(np.nanmax(values[valid]))
    if abs(ymax - ymin) < 1e-12:
        ymax = ymin + 1.0
    xs = np.linspace(55, width - 25, len(values))
    ys = (height - 45) - (values - ymin) / (ymax - ymin) * (height - 70)
    return xs, ys


def fallback_line_plot(path, series_list):
    image = np.full((450, 850, 3), 255, dtype=np.uint8)
    draw_axes(image)
    colors = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189)]
    for idx, values in enumerate(series_list):
        if len(values) == 0:
            continue
        xs, ys = map_points(values, image.shape[1], image.shape[0])
        for i in range(1, len(xs)):
            if np.isfinite(ys[i - 1]) and np.isfinite(ys[i]):
                draw_line(image, xs[i - 1], ys[i - 1], xs[i], ys[i], colors[idx % len(colors)])
    write_png(path, image)


def fallback_scatter(path, x, y):
    image = np.full((550, 550, 3), 255, dtype=np.uint8)
    draw_axes(image)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size:
        if x.size > 5000:
            take = np.linspace(0, x.size - 1, 5000).astype(int)
            x = x[take]
            y = y[take]
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        if abs(xmax - xmin) < 1e-12:
            xmax = xmin + 1.0
        if abs(ymax - ymin) < 1e-12:
            ymax = ymin + 1.0
        xs = 55 + (x - xmin) / (xmax - xmin) * (image.shape[1] - 80)
        ys = (image.shape[0] - 45) - (y - ymin) / (ymax - ymin) * (image.shape[0] - 70)
        for px, py in zip(xs.astype(int), ys.astype(int)):
            if 0 <= px < image.shape[1] and 0 <= py < image.shape[0]:
                image[py, px] = (31, 119, 180)
        lo = min(xmin, ymin)
        hi = max(xmax, ymax)
        x0 = 55 + (lo - xmin) / (xmax - xmin) * (image.shape[1] - 80)
        y0 = (image.shape[0] - 45) - (lo - ymin) / (ymax - ymin) * (image.shape[0] - 70)
        x1 = 55 + (hi - xmin) / (xmax - xmin) * (image.shape[1] - 80)
        y1 = (image.shape[0] - 45) - (hi - ymin) / (ymax - ymin) * (image.shape[0] - 70)
        draw_line(image, x0, y0, x1, y1, (214, 39, 40))
    write_png(path, image)


def fallback_hist(path, values, bins=60):
    image = np.full((450, 850, 3), 255, dtype=np.uint8)
    draw_axes(image)
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size:
        counts, _ = np.histogram(values, bins=bins)
        max_count = max(1, int(counts.max()))
        width = image.shape[1] - 80
        bar_w = max(1, width // bins)
        for i, count in enumerate(counts):
            x0 = 55 + i * width / bins
            x1 = x0 + bar_w
            y1 = image.shape[0] - 41
            y0 = y1 - (count / max_count) * (image.shape[0] - 70)
            image[int(y0):int(y1), int(x0):int(x1)] = (31, 119, 180)
    write_png(path, image)


def plot_outputs_fallback(run_dir, history, test_result, graph_provider):
    print("可视化降级: 当前解释器缺少 matplotlib，已使用纯 PNG fallback 生成基础图片。")
    figures = run_dir / "figures"
    fallback_line_plot(figures / "loss_curve.png", [history_values(history, "train_loss"), history_values(history, "val_loss")])
    fallback_line_plot(
        figures / "validation_metrics.png",
        [
            history_values(history, "val_mae"),
            history_values(history, "val_rank_ic"),
            history_values(history, "val_directional_accuracy"),
        ],
    )
    pred = test_result["prediction"]
    gt = test_result["ground_truth"]
    mask = test_result["mask"]
    valid = mask > 0.5
    pred_mean = np.divide((pred * mask).sum(axis=0), np.maximum(mask.sum(axis=0), 1))
    gt_mean = np.divide((gt * mask).sum(axis=0), np.maximum(mask.sum(axis=0), 1))
    fallback_line_plot(figures / "prediction_vs_actual.png", [gt_mean, pred_mean])
    fallback_scatter(figures / "prediction_scatter.png", gt[valid], pred[valid])
    fallback_hist(figures / "residual_distribution.png", pred[valid] - gt[valid])
    if graph_provider is not None and graph_provider.graphs:
        keys = sorted(graph_provider.graphs)
        pos_edges = [graph_provider.graphs[k]["stats"]["num_positive_edges"] for k in keys]
        neg_edges = [graph_provider.graphs[k]["stats"]["num_negative_edges"] for k in keys]
        fallback_line_plot(figures / "graph_statistics.png", [pos_edges, neg_edges])
    else:
        fallback_line_plot(figures / "graph_statistics.png", [[]])


def plot_outputs(run_dir, history, test_result, graph_provider):
    try:
        matplotlib_import_stderr = io.StringIO()
        with contextlib.redirect_stderr(matplotlib_import_stderr):
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"可视化降级原因: matplotlib 导入失败：{exc}")
        plot_outputs_fallback(run_dir, history, test_result, graph_provider)
        return

    figures = run_dir / "figures"
    epochs = history_values(history, "epoch")

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history_values(history, "train_loss"), label="Train Loss")
    plt.plot(epochs, history_values(history, "val_loss"), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history_values(history, "val_mae"), label="Validation MAE")
    plt.plot(epochs, history_values(history, "val_rank_ic"), label="Validation RankIC")
    plt.plot(epochs, history_values(history, "val_directional_accuracy"), label="Validation DA")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "validation_metrics.png", dpi=150)
    plt.close()

    pred = test_result["prediction"]
    gt = test_result["ground_truth"]
    mask = test_result["mask"]
    valid = mask > 0.5
    pred_mean = np.divide((pred * mask).sum(axis=0), np.maximum(mask.sum(axis=0), 1))
    gt_mean = np.divide((gt * mask).sum(axis=0), np.maximum(mask.sum(axis=0), 1))
    plt.figure(figsize=(9, 4))
    plt.plot(gt_mean, label="Actual mean")
    plt.plot(pred_mean, label="Prediction mean")
    plt.xlabel("Test offset order")
    plt.ylabel("Cross-sectional mean return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / "prediction_vs_actual.png", dpi=150)
    plt.close()

    actual_flat = gt[valid]
    pred_flat = pred[valid]
    corr = safe_corr(actual_flat, pred_flat)
    plt.figure(figsize=(5, 5))
    plt.scatter(actual_flat, pred_flat, s=4, alpha=0.35)
    if actual_flat.size:
        lo = float(min(actual_flat.min(), pred_flat.min()))
        hi = float(max(actual_flat.max(), pred_flat.max()))
        plt.plot([lo, hi], [lo, hi], color="red", linewidth=1)
    plt.xlabel("Actual")
    plt.ylabel("Prediction")
    plt.title(f"N={actual_flat.size}, corr={corr:.4f}" if np.isfinite(corr) else f"N={actual_flat.size}, corr=N/A")
    plt.tight_layout()
    plt.savefig(figures / "prediction_scatter.png", dpi=150)
    plt.close()

    residual = pred_flat - actual_flat
    plt.figure(figsize=(7, 4))
    plt.hist(residual, bins=80)
    plt.xlabel("Prediction residual")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(figures / "residual_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    if graph_provider is not None and graph_provider.graphs:
        keys = sorted(graph_provider.graphs)
        pos_edges = [graph_provider.graphs[k]["stats"]["num_positive_edges"] for k in keys]
        neg_edges = [graph_provider.graphs[k]["stats"]["num_negative_edges"] for k in keys]
        plt.plot(keys, pos_edges, label="Positive edges")
        plt.plot(keys, neg_edges, label="Negative edges")
        plt.xlabel("Graph cache offset")
        plt.ylabel("Edge count")
        plt.legend()
    else:
        plt.text(0.5, 0.5, "No graph statistics for StockMixer baseline", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(figures / "graph_statistics.png", dpi=150)
    plt.close()


def metric_value(metrics, key):
    value = metrics.get(key, np.nan)
    return value if np.isfinite(value) else np.nan


def main():
    args = parse_args()
    config = make_config(args)
    run_dir = create_run_dir(config["data"]["market_name"])
    logs_dir = run_dir / "logs"
    configs_dir = run_dir / "configs"
    checkpoints_dir = run_dir / "checkpoints"
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    graph_cache_dir = run_dir / "graph_cache"

    log_file = open(logs_dir / "train.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    start_time = time.time()

    print(f"实验目录: {run_dir}")
    print(f"运行时间: {datetime.now().isoformat(timespec='seconds')}")
    set_seed(config["training"]["seed"])
    device = select_device(config["training"]["device"])
    print(f"随机种子: {config['training']['seed']}")
    print(f"Python 版本: {sys.version.split()[0]}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    print(f"GPU 名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    with open(configs_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    write_environment(configs_dir)

    arrays = load_market_data(config["data"]["market_name"], config["data"]["steps"])
    eod_data, mask_data, gt_data, price_data, stock_ids = arrays
    stock_num, trade_dates, feature_num = eod_data.shape
    seq_len = config["data"]["lookback_length"]
    steps = config["data"]["steps"]
    valid_index = config["data"]["valid_index"]
    test_index = config["data"]["test_index"]
    assert 0 < valid_index < test_index < trade_dates
    assert np.all(np.diff(np.arange(trade_dates)) > 0)
    print(f"数据集路径: {PROJECT_ROOT / 'dataset' / config['data']['market_name']}")
    print(f"训练/验证/测试时间范围: train target [0,{valid_index - 1}], val target [{valid_index},{test_index - 1}], test target [{test_index},{trade_dates - 1}]")

    train_offsets = np.arange(0, valid_index - seq_len - steps + 1, dtype=int)
    val_offsets = np.arange(valid_index - seq_len - steps + 1, test_index - seq_len - steps + 1, dtype=int)
    test_offsets = np.arange(test_index - seq_len - steps + 1, trade_dates - seq_len - steps + 1, dtype=int)
    print(f"训练 offset 数: {len(train_offsets)}")
    print(f"验证 offset 数: {len(val_offsets)}")
    print(f"测试 offset 数: {len(test_offsets)}")
    print(f"股票数量: {stock_num}")
    print(f"特征数量: {feature_num}")
    print(f"seq_len: {seq_len}")
    print(f"steps: {steps}")
    print(f"graph_window: {config['graph']['graph_window']}")
    print(f"图更新间隔: {config['graph']['graph_update_interval']}")
    print(f"正负阈值: {config['graph']['pos_threshold']} / {config['graph']['neg_threshold']}")
    print(f"正负 top-k: {config['graph']['topk_positive']} / {config['graph']['topk_negative']}")
    print(f"min_overlap: {config['graph']['min_overlap']}")
    print(f"原损失函数说明: {config['loss']['definition']}")
    print(f"rank loss alpha: {config['loss']['rank_loss_alpha']}")

    graph_provider = None
    if config["model"]["name"] != "stockmixer":
        graph_provider = RollingSignedGraphProvider(
            gt_data=gt_data,
            mask_data=mask_data,
            seq_len=seq_len,
            steps=steps,
            config=config["graph"],
            cache_dir=graph_cache_dir,
            stock_ids=stock_ids,
        )

    model = build_model(config, stock_num, seq_len, feature_num, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
    scheduler = None
    total_params, trainable_params = parameter_counts(model)
    print(f"模型参数量: {total_params}")
    print(f"可训练参数量: {trainable_params}")
    (configs_dir / "model_summary.txt").write_text(str(model), encoding="utf-8")

    best_valid_loss = np.inf
    best_epoch = 0
    early_stop_counter = 0
    history = []
    epoch_times = []
    feature_list = [f"feature_{i}" for i in range(feature_num)]

    for epoch in range(1, config["training"]["epochs"] + 1):
        epoch_start = time.time()
        model.train()
        offsets = train_offsets.copy()
        if config["training"]["shuffle_train_offsets"]:
            np.random.shuffle(offsets)
        if config["training"]["max_train_offsets"] is not None:
            offsets = offsets[:config["training"]["max_train_offsets"]]
        train_loss = train_reg = train_rank = 0.0
        train_stage_start = time.time()
        train_bar = progress_iter(offsets, total=len(offsets), desc=f"Epoch {epoch:03d} Train", leave=False)
        for step_idx, offset in enumerate(train_bar, start=1):
            batch = get_batch(offset, eod_data, mask_data, gt_data, price_data, seq_len, steps)
            data_batch, mask_batch, price_batch, gt_batch = to_device_batch(batch, device)
            optimizer.zero_grad()
            if config["model"]["name"] == "stockmixer":
                prediction = model(data_batch)
            else:
                graph = graph_provider.get_graph(offset)
                graph_tensors = move_graph_to_device(graph, device)
                prediction = model(data_batch, node_mask=mask_batch, **graph_tensors)
            cur_loss, cur_reg_loss, cur_rank_loss, _ = get_loss(
                prediction, gt_batch, price_batch, mask_batch, stock_num, config["training"]["alpha"]
            )
            cur_loss.backward()
            optimizer.step()
            train_loss += cur_loss.item()
            train_reg += cur_reg_loss.item()
            train_rank += cur_rank_loss.item()
            if hasattr(train_bar, "set_postfix"):
                train_bar.set_postfix(
                    loss=format_number(train_loss / step_idx),
                    rank=format_number(train_rank / step_idx),
                )
        print(f"Epoch {epoch:03d} Train finished in {format_duration(time.time() - train_stage_start)}")

        denom = max(1, len(offsets))
        train_loss /= denom
        train_reg /= denom
        train_rank /= denom
        val_result = evaluate_offsets(
            model,
            val_offsets,
            arrays,
            config,
            device,
            graph_provider,
            progress_desc=f"Epoch {epoch:03d} Val",
        )
        val_metrics = val_result["metrics"]
        lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_epoch_so_far = float(np.mean(epoch_times))
        estimated_remaining = avg_epoch_so_far * max(0, config["training"]["epochs"] - epoch)
        elapsed_total = time.time() - start_time

        if val_result["loss"] < best_valid_loss:
            best_valid_loss = val_result["loss"]
            best_epoch = epoch
            early_stop_counter = 0
            save_checkpoint(checkpoints_dir / "best_model.pt", model, optimizer, scheduler, epoch, best_valid_loss, config, stock_ids, feature_list, graph_provider)
        else:
            early_stop_counter += 1

        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mse_loss": train_reg,
            "train_rank_loss": train_rank,
            "val_loss": val_result["loss"],
            "val_mse_loss": val_result["mse_loss_component"],
            "val_rank_loss": val_result["rank_loss_component"],
            "val_mae": metric_value(val_metrics, "mae"),
            "val_mse": metric_value(val_metrics, "mse"),
            "val_rmse": metric_value(val_metrics, "rmse"),
            "val_directional_accuracy": metric_value(val_metrics, "directional_accuracy"),
            "val_ic": metric_value(val_metrics, "IC"),
            "val_rank_ic": metric_value(val_metrics, "RankIC"),
            "learning_rate": lr,
            "epoch_time_sec": epoch_time,
        }
        history.append(history_row)

        print(f"Epoch {epoch:03d}/{config['training']['epochs']}")
        print(f"Train Loss: {format_number(train_loss)}")
        print(f"Train MSE Component: {format_number(train_reg)}")
        print(f"Train Rank Loss Component: {format_number(train_rank)}")
        print(f"Val Loss: {format_number(val_result['loss'])}")
        print(f"Val MSE Component: {format_number(val_result['mse_loss_component'])}")
        print(f"Val Rank Loss Component: {format_number(val_result['rank_loss_component'])}")
        print(f"Val MAE: {format_number(history_row['val_mae'])}")
        print(f"Val RMSE: {format_number(history_row['val_rmse'])}")
        print(f"Val Directional Accuracy: {format_number(history_row['val_directional_accuracy'])}")
        print(f"Val IC: {format_number(history_row['val_ic'])}")
        print(f"Val RankIC: {format_number(history_row['val_rank_ic'])}")
        print(f"Learning Rate: {format_number(lr)}")
        print(f"Epoch Time: {epoch_time:.2f}s")
        print(f"Elapsed Total Time: {format_duration(elapsed_total)}")
        print(f"Estimated Remaining Time: {format_duration(estimated_remaining)}")
        print(f"Best Epoch: {best_epoch}")
        print(f"Early Stop Counter: {early_stop_counter}\n")

        if early_stop_counter >= config["training"]["patience"]:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    save_checkpoint(checkpoints_dir / "last_model.pt", model, optimizer, scheduler, history[-1]["epoch"], best_valid_loss, config, stock_ids, feature_list, graph_provider)
    save_history(tables_dir / "history.csv", history)

    best_ckpt = torch.load(checkpoints_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_result = evaluate_offsets(
        model,
        test_offsets,
        arrays,
        config,
        device,
        graph_provider,
        collect_predictions=True,
        progress_desc="Final Test",
    )
    save_predictions(tables_dir / "predictions.csv", test_result["prediction_rows"])

    metrics = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_valid_loss,
        "test_loss": test_result["loss"],
        "test_mse_loss_component": test_result["mse_loss_component"],
        "test_rank_loss_component": test_result["rank_loss_component"],
        "test_metrics": test_result["metrics"],
    }
    (tables_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    graph_statistics = graph_provider.summarize_statistics() if graph_provider is not None else {
        "num_nodes": stock_num,
        "num_graphs": 0,
        "message": "StockMixer baseline does not build signed graphs.",
    }
    (tables_dir / "graph_statistics.json").write_text(json.dumps(graph_statistics, indent=2, ensure_ascii=False), encoding="utf-8")
    if graph_provider is not None:
        graph_provider.save_cache()
    plot_outputs(run_dir, history, test_result, graph_provider)

    total_time = time.time() - start_time
    avg_epoch_time = float(np.mean(epoch_times)) if epoch_times else np.nan
    test_metrics = test_result["metrics"]
    print("Final Test")
    print(f"Best Epoch: {best_epoch}")
    print(f"Test Loss: {format_number(test_result['loss'])}")
    print(f"Test MSE Component: {format_number(test_result['mse_loss_component'])}")
    print(f"Test Rank Loss Component: {format_number(test_result['rank_loss_component'])}")
    print(f"Test MAE: {format_number(metric_value(test_metrics, 'mae'))}")
    print(f"Test MSE: {format_number(metric_value(test_metrics, 'mse'))}")
    print(f"Test RMSE: {format_number(metric_value(test_metrics, 'rmse'))}")
    print(f"Test Directional Accuracy: {format_number(metric_value(test_metrics, 'directional_accuracy'))}")
    print(f"Test Pearson IC: {format_number(metric_value(test_metrics, 'IC'))}")
    print(f"Test Spearman RankIC: {format_number(metric_value(test_metrics, 'RankIC'))}")
    print(f"总训练时间: {total_time:.2f}s")
    print(f"平均每轮时间: {avg_epoch_time:.2f}s")
    print(f"最佳模型路径: {checkpoints_dir / 'best_model.pt'}")
    print(f"预测结果路径: {tables_dir / 'predictions.csv'}")
    print(f"图像目录: {figures_dir}")
    print("NaN 检查: " + ("通过" if not np.isnan(test_result["prediction"]).any() else "发现 NaN"))
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()


if __name__ == "__main__":
    main()
