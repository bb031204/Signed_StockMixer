import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class GraphData:
    offset: int
    input_end_idx: int
    graph_start_idx: int
    graph_end_idx: int
    pos_edge_index: torch.Tensor
    pos_edge_weight: torch.Tensor
    neg_edge_index: torch.Tensor
    neg_edge_weight: torch.Tensor
    node_mask: torch.Tensor
    stats: dict


def stable_hash(payload):
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_stock_order_hash(stock_ids):
    return stable_hash([str(x) for x in stock_ids])


class RollingSignedGraphProvider:
    """Builds sparse dynamic signed graphs for one full-stock offset at a time.

    gt_data: [num_stocks, trade_dates], simple returns.
    mask_data: [num_stocks, trade_dates], 1 when the stock/date is valid.
    Graph windows end at input_end_idx and never include target_idx.
    """

    def __init__(
        self,
        gt_data,
        mask_data,
        seq_len,
        steps,
        config,
        cache_dir,
        stock_ids=None,
        trade_dates=None,
    ):
        self.gt_data = np.asarray(gt_data, dtype=np.float32)
        self.mask_data = np.asarray(mask_data, dtype=np.float32)
        self.seq_len = int(seq_len)
        self.steps = int(steps)
        self.config = dict(config)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_stocks, self.num_dates = self.gt_data.shape
        self.stock_ids = list(stock_ids) if stock_ids is not None else list(range(self.num_stocks))
        self.trade_dates = trade_dates
        self.graphs = {}
        self.metadata = self._make_metadata()
        self.metadata_path = self.cache_dir / "metadata.json"
        self.graphs_path = self.cache_dir / "graphs.pt"
        self._load_if_compatible()

    def _make_metadata(self):
        graph_config = {
            "mode": self.config.get("mode", "dynamic_rolling_graph"),
            "variant": self.config.get("variant", "signed"),
            "graph_window": int(self.config.get("graph_window", 20)),
            "graph_update_interval": int(self.config.get("graph_update_interval", 5)),
            "pos_threshold": float(self.config.get("pos_threshold", 0.3)),
            "neg_threshold": float(self.config.get("neg_threshold", 0.3)),
            "topk_positive": int(self.config.get("topk_positive", 5)),
            "topk_negative": int(self.config.get("topk_negative", 5)),
            "min_overlap": int(self.config.get("min_overlap", 10)),
            "use_edge_weight": bool(self.config.get("use_edge_weight", True)),
            "binary_graph": bool(self.config.get("binary_graph", False)),
        }
        stock_order_hash = make_stock_order_hash(self.stock_ids)
        metadata = {
            **graph_config,
            "num_stocks": self.num_stocks,
            "num_dates": self.num_dates,
            "seq_len": self.seq_len,
            "steps": self.steps,
            "stock_order_hash": stock_order_hash,
        }
        metadata["graph_config_hash"] = stable_hash(metadata)
        return metadata

    def _load_if_compatible(self):
        if not self.metadata_path.exists() or not self.graphs_path.exists():
            return
        try:
            old_metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if old_metadata.get("graph_config_hash") != self.metadata["graph_config_hash"]:
                return
            self.graphs = torch.load(self.graphs_path, map_location="cpu")
        except Exception:
            self.graphs = {}

    def save_cache(self):
        self.metadata_path.write_text(
            json.dumps(self.metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        torch.save(self.graphs, self.graphs_path)

    def _cache_key(self, offset):
        interval = max(1, int(self.config.get("graph_update_interval", 5)))
        return int(offset) - (int(offset) % interval)

    def get_graph(self, offset):
        key = self._cache_key(offset)
        if key not in self.graphs:
            self.graphs[key] = self._build_graph(key)
        raw = self.graphs[key]
        return GraphData(**raw)

    def _build_graph(self, offset):
        input_start_idx = int(offset)
        input_end_idx = input_start_idx + self.seq_len - 1
        target_idx = input_start_idx + self.seq_len + self.steps - 1
        graph_end_idx = input_end_idx
        graph_window = int(self.config.get("graph_window", 20))
        graph_start_idx = max(0, graph_end_idx - graph_window + 1)
        assert graph_end_idx == input_end_idx
        assert graph_end_idx < target_idx
        assert graph_start_idx <= graph_end_idx

        returns = self.gt_data[:, graph_start_idx:graph_end_idx + 1]
        valid = self.mask_data[:, graph_start_idx:graph_end_idx + 1] > 0.5
        corr, overlap, filtered_pairs = self._masked_corrcoef(returns, valid)
        pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight = self._corr_to_edges(corr, overlap)

        node_mask = torch.from_numpy((self.mask_data[:, input_end_idx] > 0.5).astype(np.float32))
        stats = self._make_stats(
            pos_edge_index,
            pos_edge_weight,
            neg_edge_index,
            neg_edge_weight,
            filtered_pairs,
        )
        self._validate_edges(pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight)
        return {
            "offset": int(offset),
            "input_end_idx": int(input_end_idx),
            "graph_start_idx": int(graph_start_idx),
            "graph_end_idx": int(graph_end_idx),
            "pos_edge_index": pos_edge_index,
            "pos_edge_weight": pos_edge_weight,
            "neg_edge_index": neg_edge_index,
            "neg_edge_weight": neg_edge_weight,
            "node_mask": node_mask,
            "stats": stats,
        }

    def _masked_corrcoef(self, returns, valid):
        r = np.where(valid, returns, 0.0).astype(np.float64, copy=False)
        v = valid.astype(np.float64, copy=False)
        overlap = v @ v.T
        min_overlap = int(self.config.get("min_overlap", 10))
        filtered_pairs = int(np.sum((overlap < min_overlap) & (~np.eye(self.num_stocks, dtype=bool))))

        sum_i = r @ v.T
        sum_j = sum_i.T
        sum_prod = r @ r.T
        sum_sq_i = (r * r) @ v.T
        sum_sq_j = sum_sq_i.T

        with np.errstate(divide="ignore", invalid="ignore"):
            numerator = sum_prod - (sum_i * sum_j / overlap)
            var_i = sum_sq_i - (sum_i * sum_i / overlap)
            var_j = sum_sq_j - (sum_j * sum_j / overlap)
            denom = np.sqrt(np.maximum(var_i, 0.0) * np.maximum(var_j, 0.0))
            corr = numerator / denom
        corr[(overlap < min_overlap) | ~np.isfinite(corr)] = 0.0
        np.fill_diagonal(corr, 0.0)
        return corr.astype(np.float32), overlap.astype(np.int32), filtered_pairs

    def _corr_to_edges(self, corr, overlap):
        pos_threshold = float(self.config.get("pos_threshold", 0.3))
        neg_threshold = float(self.config.get("neg_threshold", 0.3))
        topk_positive = int(self.config.get("topk_positive", 5))
        topk_negative = int(self.config.get("topk_negative", 5))
        min_overlap = int(self.config.get("min_overlap", 10))
        use_edge_weight = bool(self.config.get("use_edge_weight", True))
        binary_graph = bool(self.config.get("binary_graph", False))
        variant = self.config.get("variant", "signed")

        pos_edges = []
        pos_weights = []
        neg_edges = []
        neg_weights = []
        for dst in range(self.num_stocks):
            valid_pos = np.where((corr[dst] >= pos_threshold) & (overlap[dst] >= min_overlap))[0]
            valid_pos = valid_pos[valid_pos != dst]
            if topk_positive > 0 and valid_pos.size > 0:
                order = np.argsort(corr[dst, valid_pos])[::-1][:topk_positive]
                for src in valid_pos[order]:
                    pos_edges.append((int(src), int(dst)))
                    weight = 1.0 if (binary_graph or not use_edge_weight) else float(corr[dst, src])
                    pos_weights.append(weight)

            if variant == "positive_only":
                continue
            valid_neg = np.where((corr[dst] <= -neg_threshold) & (overlap[dst] >= min_overlap))[0]
            valid_neg = valid_neg[valid_neg != dst]
            if topk_negative > 0 and valid_neg.size > 0:
                order = np.argsort(np.abs(corr[dst, valid_neg]))[::-1][:topk_negative]
                for src in valid_neg[order]:
                    neg_edges.append((int(src), int(dst)))
                    weight = 1.0 if (binary_graph or not use_edge_weight) else float(abs(corr[dst, src]))
                    neg_weights.append(weight)

        return (
            self._to_edge_index(pos_edges),
            torch.tensor(pos_weights, dtype=torch.float32),
            self._to_edge_index(neg_edges),
            torch.tensor(neg_weights, dtype=torch.float32),
        )

    @staticmethod
    def _to_edge_index(edges):
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _validate_edges(self, pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight):
        for name, edge_index, edge_weight in [
            ("positive", pos_edge_index, pos_edge_weight),
            ("negative", neg_edge_index, neg_edge_weight),
        ]:
            assert edge_index.shape[0] == 2, name
            assert edge_index.shape[1] == edge_weight.shape[0], name
            if edge_index.numel() > 0:
                assert int(edge_index.min()) >= 0, name
                assert int(edge_index.max()) < self.num_stocks, name
            assert torch.isfinite(edge_weight).all().item(), name

        pos_pairs = set(map(tuple, pos_edge_index.t().tolist()))
        neg_pairs = set(map(tuple, neg_edge_index.t().tolist()))
        assert len(pos_pairs.intersection(neg_pairs)) == 0

    def _make_stats(self, pos_edge_index, pos_edge_weight, neg_edge_index, neg_edge_weight, filtered_pairs):
        pos_edges = int(pos_edge_weight.numel())
        neg_edges = int(neg_edge_weight.numel())
        total_edges = pos_edges + neg_edges
        pos_degree = np.zeros(self.num_stocks, dtype=np.int32)
        neg_degree = np.zeros(self.num_stocks, dtype=np.int32)
        if pos_edge_index.numel() > 0:
            np.add.at(pos_degree, pos_edge_index[1].numpy(), 1)
        if neg_edge_index.numel() > 0:
            np.add.at(neg_degree, neg_edge_index[1].numpy(), 1)
        isolated = (pos_degree == 0) & (neg_degree == 0)
        return {
            "num_nodes": self.num_stocks,
            "num_positive_edges": pos_edges,
            "num_negative_edges": neg_edges,
            "positive_edge_ratio": float(pos_edges / total_edges) if total_edges else 0.0,
            "negative_edge_ratio": float(neg_edges / total_edges) if total_edges else 0.0,
            "avg_positive_neighbors": float(np.mean(pos_degree)),
            "avg_negative_neighbors": float(np.mean(neg_degree)),
            "no_positive_node_ratio": float(np.mean(pos_degree == 0)),
            "no_negative_node_ratio": float(np.mean(neg_degree == 0)),
            "isolated_node_ratio": float(np.mean(isolated)),
            "avg_positive_weight": float(pos_edge_weight.mean().item()) if pos_edges else 0.0,
            "avg_negative_abs_weight": float(neg_edge_weight.mean().item()) if neg_edges else 0.0,
            "min_overlap_filtered_pairs": int(filtered_pairs),
        }

    def summarize_statistics(self):
        if not self.graphs:
            return {
                "num_nodes": self.num_stocks,
                "num_graphs": 0,
                "message": "No graphs were built.",
            }
        stats = [g["stats"] for g in self.graphs.values()]
        keys = [
            "num_positive_edges",
            "num_negative_edges",
            "positive_edge_ratio",
            "negative_edge_ratio",
            "avg_positive_neighbors",
            "avg_negative_neighbors",
            "no_positive_node_ratio",
            "no_negative_node_ratio",
            "isolated_node_ratio",
            "avg_positive_weight",
            "avg_negative_abs_weight",
            "min_overlap_filtered_pairs",
        ]
        summary = {
            "num_nodes": self.num_stocks,
            "num_graphs": len(stats),
            "num_graphs_without_negative_edges": int(sum(s["num_negative_edges"] == 0 for s in stats)),
        }
        for key in keys:
            summary["mean_" + key] = float(np.mean([s[key] for s in stats]))
        return summary
