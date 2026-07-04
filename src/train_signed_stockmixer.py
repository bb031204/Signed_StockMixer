import argparse
import contextlib
import csv
import io
import json
import os
import pickle
import random
import re
import shutil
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
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            output = data if getattr(stream, "isatty", lambda: False)() else ANSI_RE.sub("", data)
            stream.write(output)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class SimpleProgress:
    def __init__(self, iterable, total=None, desc="", log_every=10, leave=False, min_interval=0.15):
        self.iterable = iterable
        self.total = total if total is not None else len(iterable)
        self.desc = desc
        self.log_every = max(1, log_every)
        self.leave = leave
        self.min_interval = min_interval
        self.start_time = None
        self.postfix = ""
        self.last_line_len = 0
        self.last_render_time = 0.0
        self.stream = sys.__stdout__
        self.enabled = bool(getattr(self.stream, "isatty", lambda: False)())

    def set_postfix(self, **kwargs):
        if not kwargs:
            self.postfix = ""
            return
        self.postfix = " " + " ".join(f"{key}={value}" for key, value in kwargs.items())

    @staticmethod
    def is_encodable(text, stream):
        encoding = getattr(stream, "encoding", None) or sys.getdefaultencoding()
        try:
            text.encode(encoding)
        except UnicodeEncodeError:
            return False
        return True

    @classmethod
    def make_bar(cls, current, total, width=28):
        ratio = current / max(1, total)
        filled = int(round(ratio * width))
        stream = sys.__stdout__
        fill, empty = ("█", "─")
        if not cls.is_encodable(fill + empty, stream):
            fill, empty = ("=", "-")
        return fill * filled + empty * (width - filled)

    @staticmethod
    def compact_desc(desc):
        return desc.replace("Epoch", "Ep").replace("Train", "Trn").replace("Final Test", "Test")

    def terminal_columns(self):
        return max(64, shutil.get_terminal_size(fallback=(100, 20)).columns)

    def __iter__(self):
        self.start_time = time.time()
        for index, item in enumerate(self.iterable, start=1):
            yield item
            now = time.time()
            should_render = (
                index == 1
                or index == self.total
                or (index % self.log_every == 0 and now - self.last_render_time >= self.min_interval)
            )
            if should_render:
                self.render(index)
        if self.total == 0:
            self.render(0)
        self.finish_line()

    def render(self, index):
        if not self.enabled:
            return
        elapsed = time.time() - self.start_time
        rate = elapsed / max(1, index)
        remaining = rate * max(0, self.total - index)
        pct = index / max(1, self.total) * 100.0
        columns = self.terminal_columns()
        desc = self.compact_desc(self.desc)
        counter_width = len(str(max(1, self.total)))
        pct_text = f"{pct:5.1f}%"
        counter = f"{index:>{counter_width}}/{self.total}"
        timing = f"{format_duration(elapsed)}<{format_duration(remaining)}"
        fixed = f"{desc:<11} {pct_text} || {counter} {timing}{self.postfix}"
        bar_width = max(10, min(28, columns - len(fixed) - 2))
        bar = self.make_bar(index, self.total, width=bar_width)
        line = (
            f"{desc:<11} {pct_text} |{bar}| "
            f"{counter} {timing}{self.postfix}"
        )
        max_len = max(1, columns - 1)
        if len(line) > max_len:
            line = line[:max_len]
        stream = self.stream
        stream.write("\r\x1b[2K" + line)
        stream.flush()
        self.last_line_len = len(line)
        self.last_render_time = time.time()

    def finish_line(self):
        if not self.enabled:
            return
        if not self.last_line_len:
            return
        if self.leave:
            sys.__stdout__.write("\n")
            sys.__stdout__.flush()
            return
        sys.__stdout__.write("\r\x1b[2K")
        sys.__stdout__.flush()
        self.last_line_len = 0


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


def format_short(value, digits=3):
    text = format_number(value, digits)
    if text.startswith("0."):
        return text[1:]
    if text.startswith("-0."):
        return "-" + text[2:]
    return text


def color_text(text, color):
    stream = sys.__stdout__
    if not getattr(stream, "isatty", lambda: False)():
        return text
    colors = {
        "green": "32",
        "bright_green": "92",
    }
    code = colors.get(color)
    if not code:
        return text
    return f"\033[{code}m{text}\033[0m"


def display_path(path):
    path = Path(path)
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def progress_iter(iterable, total=None, desc="", leave=False):
    total = total if total is not None else len(iterable)
    log_every = max(1, total // 100)
    return SimpleProgress(iterable, total=total, desc=desc, log_every=log_every, leave=leave)


def print_header(title):
    print("\n" + terminal_rule("="))
    print(title)
    print(terminal_rule("="))


def terminal_rule(char="-"):
    width = min(100, max(80, shutil.get_terminal_size(fallback=(100, 20)).columns))
    return char * width


def print_kv_line(title, items):
    title_map = {
        "运行": "RUN",
        "环境": "ENV",
        "种子": "SEED",
        "数据": "DATA",
        "划分": "SPLIT",
        "窗口": "WINDOW",
        "训练": "TRAIN",
        "图配置": "GRAPH",
        "损失": "LOSS",
        "参数": "PARAM",
        "产物": "OUTPUT",
    }
    label = title_map.get(title, str(title).upper())
    formatted = "  ".join(f"{key}={value}" for key, value in items)
    print(f"[{label:<6}] {formatted}")


def compact_epoch_summary(epoch, total_epochs, train_loss, val_loss, metrics, lr, epoch_time,
                          elapsed_total, estimated_remaining, best_epoch, early_stop_counter, patience):
    best_marker = color_text("BEST MODEL", "bright_green") if epoch == best_epoch else "          "
    return (
        f"{best_marker} "
        f"Epoch={epoch:03d}/{total_epochs} "
        f"TrainLoss={format_short(train_loss)} "
        f"ValLoss={format_short(val_loss)} "
        f"IC={format_short(metrics['val_ic'])} "
        f"RIC={format_short(metrics['val_ric'])} "
        f"Prec@10={format_short(metrics['val_prec_10'])} "
        f"SR={format_short(metrics['val_sharpe5'])} "
        f"EpochTime={format_duration(epoch_time)} "
        f"ETA={format_duration(estimated_remaining)} "
        f"BestEpoch={best_epoch:03d} "
        f"EarlyStop={early_stop_counter}/{patience}"
    )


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
    parser.add_argument("--numpy-seed", type=int, default=None)
    parser.add_argument("--torch-seed", type=int, default=None)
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
            "seed": 123456789,
            "numpy_seed": 123456789,
            "torch_seed": 12345678,
            "epochs": 100,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "patience": 15,
            "shuffle_train_offsets": True,
            "offset_sampling": "original_stockmixer",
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
    set_if_provided(config, "training", "numpy_seed", args.numpy_seed)
    set_if_provided(config, "training", "torch_seed", args.torch_seed)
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


def set_seed(training_config):
    seed = int(training_config.get("seed", 123456789))
    numpy_seed = int(training_config.get("numpy_seed", seed))
    torch_seed = int(training_config.get("torch_seed", seed))
    random.seed(seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed, numpy_seed, torch_seed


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


def original_stockmixer_metrics(prediction, ground_truth, mask):
    assert ground_truth.shape == prediction.shape, "shape mis-match"
    performance = {}
    mask_sum = np.sum(mask)
    performance["mse"] = float(np.linalg.norm((prediction - ground_truth) * mask) ** 2 / mask_sum) if mask_sum > 0 else np.nan

    masked_prediction = prediction * mask
    masked_ground_truth = ground_truth * mask
    ic = []
    sharpe_li5 = []
    prec_10 = []

    for col in range(prediction.shape[1]):
        ic.append(safe_corr(masked_prediction[:, col], masked_ground_truth[:, col], "pearson"))

        rank_pre = np.argsort(prediction[:, col])
        pre_top5 = []
        pre_top10 = []
        for rank_pos in range(1, prediction.shape[0] + 1):
            cur_rank = rank_pre[-1 * rank_pos]
            if mask[cur_rank][col] < 0.5:
                continue
            if len(pre_top5) < 5:
                pre_top5.append(cur_rank)
            if len(pre_top10) < 10:
                pre_top10.append(cur_rank)
            if len(pre_top5) >= 5 and len(pre_top10) >= 10:
                break

        if len(pre_top5) == 5:
            sharpe_li5.append(float(np.sum(ground_truth[pre_top5, col]) / 5.0))
        if len(pre_top10) == 10:
            prec_10.append(float(np.mean(ground_truth[pre_top10, col] >= 0)))

    ic_arr = np.asarray(ic, dtype=float)
    sharpe_arr = np.asarray(sharpe_li5, dtype=float)
    performance["IC"] = float(np.mean(ic_arr))
    performance["RIC"] = float(np.mean(ic_arr) / np.std(ic_arr)) if np.std(ic_arr) > 0 else np.nan
    performance["prec_10"] = float(np.mean(prec_10)) if prec_10 else np.nan
    performance["sharpe5"] = float((np.mean(sharpe_arr) / np.std(sharpe_arr)) * 15.87) if sharpe_arr.size and np.std(sharpe_arr) > 0 else np.nan
    return performance


def compute_metrics(prediction, ground_truth, mask):
    valid = mask > 0.5
    if not np.any(valid):
        return {"mae": np.nan, "mse": np.nan, "rmse": np.nan, "directional_accuracy": np.nan,
                "IC": np.nan, "RIC": np.nan, "prec_10": np.nan, "sharpe5": np.nan,
                "RankIC": np.nan, "RankIC_std": np.nan, "RankICIR": np.nan}
    err = (prediction - ground_truth)[valid]
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    da = float(np.mean(np.sign(prediction[valid]) == np.sign(ground_truth[valid])))
    rank_ic_values = []
    for col in range(prediction.shape[1]):
        day_valid = valid[:, col]
        if np.sum(day_valid) < 2:
            continue
        ric = safe_corr(prediction[day_valid, col], ground_truth[day_valid, col], "spearman")
        if np.isfinite(ric):
            rank_ic_values.append(ric)
    ric_arr = np.asarray(rank_ic_values, dtype=float)
    original = original_stockmixer_metrics(prediction, ground_truth, mask)
    metrics = {
        "mae": mae,
        "mse": original["mse"],
        "flat_valid_mse": mse,
        "rmse": float(np.sqrt(mse)),
        "directional_accuracy": da,
        "IC": original["IC"],
        "RIC": original["RIC"],
        "prec_10": original["prec_10"],
        "sharpe5": original["sharpe5"],
        "RankIC": float(np.mean(ric_arr)) if ric_arr.size else np.nan,
        "RankIC_std": float(np.std(ric_arr)) if ric_arr.size else np.nan,
    }
    metrics["RankICIR"] = float(metrics["RankIC"] / metrics["RankIC_std"]) if metrics["RankIC_std"] and np.isfinite(metrics["RankIC_std"]) else np.nan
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

    print_header("Signed StockMixer 训练任务")
    print_kv_line("运行", [
        ("时间", datetime.now().isoformat(timespec="seconds")),
        ("输出目录", display_path(run_dir)),
    ])
    python_seed, numpy_seed, torch_seed = set_seed(config["training"])
    device = select_device(config["training"]["device"])
    print_kv_line("环境", [
        ("Python", sys.version.split()[0]),
        ("PyTorch", torch.__version__),
        ("CUDA", torch.cuda.is_available()),
        ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"),
    ])
    print_kv_line("种子", [
        ("python", python_seed),
        ("numpy", numpy_seed),
        ("torch", torch_seed),
    ])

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
    print_kv_line("数据", [
        ("市场", config["data"]["market_name"]),
        ("路径", display_path(PROJECT_ROOT / "dataset" / config["data"]["market_name"])),
        ("股票", stock_num),
        ("特征", feature_num),
        ("交易日", trade_dates),
    ])
    print_kv_line("划分", [
        ("train target", f"0-{valid_index - 1}"),
        ("val target", f"{valid_index}-{test_index - 1}"),
        ("test target", f"{test_index}-{trade_dates - 1}"),
    ])

    train_steps_per_epoch = valid_index - seq_len - steps + 1
    if config["training"].get("offset_sampling", "original_stockmixer") == "original_stockmixer":
        train_offsets = np.arange(start=0, stop=valid_index, dtype=int)
    else:
        train_offsets = np.arange(0, train_steps_per_epoch, dtype=int)
    val_offsets = np.arange(valid_index - seq_len - steps + 1, test_index - seq_len - steps + 1, dtype=int)
    test_offsets = np.arange(test_index - seq_len - steps + 1, trade_dates - seq_len - steps + 1, dtype=int)
    print_kv_line("窗口", [
        ("lookback", seq_len),
        ("steps", steps),
        ("训练候选offset", len(train_offsets)),
        ("每轮训练offset", train_steps_per_epoch),
        ("验证offset", len(val_offsets)),
        ("测试offset", len(test_offsets)),
    ])
    print_kv_line("训练", [
        ("模型", config["model"]["name"]),
        ("epoch", config["training"]["epochs"]),
        ("lr", format_number(config["training"]["learning_rate"])),
        ("weight_decay", format_number(config["training"]["weight_decay"])),
        ("alpha", format_number(config["training"]["alpha"])),
        ("offset采样", config["training"].get("offset_sampling", "original_stockmixer")),
    ])
    if config["model"]["name"] != "stockmixer":
        print_kv_line("图配置", [
            ("variant", config["graph"]["variant"]),
            ("window", config["graph"]["graph_window"]),
            ("update", config["graph"]["graph_update_interval"]),
            ("阈值", f"{config['graph']['pos_threshold']} / {config['graph']['neg_threshold']}"),
            ("top-k", f"{config['graph']['topk_positive']} / {config['graph']['topk_negative']}"),
            ("min_overlap", config["graph"]["min_overlap"]),
        ])
    print_kv_line("损失", [
        ("definition", config["loss"]["definition"]),
        ("rank_alpha", config["loss"]["rank_loss_alpha"]),
    ])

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
    print_kv_line("参数", [
        ("total", total_params),
        ("trainable", trainable_params),
    ])
    print(terminal_rule("-"))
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
        if config["training"].get("offset_sampling", "original_stockmixer") == "original_stockmixer":
            offsets = offsets[:train_steps_per_epoch]
        if config["training"]["max_train_offsets"] is not None:
            offsets = offsets[:config["training"]["max_train_offsets"]]
        train_loss = train_reg = train_rank = 0.0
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
            "val_ric": metric_value(val_metrics, "RIC"),
            "val_rank_ic": metric_value(val_metrics, "RankIC"),
            "val_prec_10": metric_value(val_metrics, "prec_10"),
            "val_sharpe5": metric_value(val_metrics, "sharpe5"),
            "learning_rate": lr,
            "epoch_time_sec": epoch_time,
        }
        history.append(history_row)

        print(compact_epoch_summary(
            epoch=epoch,
            total_epochs=config["training"]["epochs"],
            train_loss=train_loss,
            val_loss=val_result["loss"],
            metrics=history_row,
            lr=lr,
            epoch_time=epoch_time,
            elapsed_total=elapsed_total,
            estimated_remaining=estimated_remaining,
            best_epoch=best_epoch,
            early_stop_counter=early_stop_counter,
            patience=config["training"]["patience"],
        ))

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
    print(terminal_rule("-"))
    print(
        f"Final Test  best={best_epoch:03d} "
        f"loss={format_short(test_result['loss'])} "
        f"mse={format_short(test_result['mse_loss_component'])} "
        f"rank={format_short(test_result['rank_loss_component'])}"
    )
    print(
        f"Metrics     IC={format_short(metric_value(test_metrics, 'IC'))} "
        f"RIC={format_short(metric_value(test_metrics, 'RIC'))} "
        f"RankIC={format_short(metric_value(test_metrics, 'RankIC'))} "
        f"P10={format_short(metric_value(test_metrics, 'prec_10'))} "
        f"SR={format_short(metric_value(test_metrics, 'sharpe5'))}"
    )
    print(
        f"Errors      MAE={format_short(metric_value(test_metrics, 'mae'))} "
        f"MSE={format_short(metric_value(test_metrics, 'mse'))} "
        f"RMSE={format_short(metric_value(test_metrics, 'rmse'))} "
        f"DA={format_short(metric_value(test_metrics, 'directional_accuracy'))}"
    )
    print_kv_line("产物", [
        ("总训练时间", format_duration(total_time)),
        ("平均每轮", format_duration(avg_epoch_time) if np.isfinite(avg_epoch_time) else "N/A"),
        ("NaN", "通过" if not np.isnan(test_result["prediction"]).any() else "发现 NaN"),
    ])
    print(f"[FILE  ] best_model={display_path(checkpoints_dir / 'best_model.pt')}")
    print(f"[FILE  ] predictions={display_path(tables_dir / 'predictions.csv')}")
    print(f"[FILE  ] figures={display_path(figures_dir)}")
    print(terminal_rule("="))
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()


if __name__ == "__main__":
    main()
