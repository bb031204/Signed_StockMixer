# Signed StockMixer

本工程在原始 StockMixer 基础上新增了第一版 Dynamic Signed StockMixer。原 `src/train.py` 和 `StockMixer` 类保留，可继续作为基线；新增入口为 `src/train_signed_stockmixer.py`。

## 实现内容

- 保留原始 Indicator Mixing、Time Mixing、Prediction Head。
- 将原股票维度 `NoGraphMixer` 替换为一层 `SignedGraphMixer`。
- 每次前向仍处理一个时间 `offset` 上的完整股票横截面，输入形状为 `[num_stocks, seq_len, num_features]`，不使用传统 batch size。
- 继续复用原始 `get_loss()`：`MSE(return_ratio, ground_truth) + alpha * ranking loss`。
- 使用 `gt_data` 中的简单收益率和 `mask_data` 构建动态滚动有符号图。
- 图缓存为稀疏 COO：`pos_edge_index/weight` 与 `neg_edge_index/weight`。
- 图由训练循环显式传入模型，模型内部不读磁盘、不根据 offset 查缓存。

## 关键文件

- `src/model.py`：新增 `SignedGraphMixer`、`SignedStockMixer`，保留原 `StockMixer`。
- `src/graph_utils.py`：动态有符号图构建、共同有效日期过滤、top-k 稀疏化、图缓存与统计。
- `src/train_signed_stockmixer.py`：训练、验证、最终测试、日志、checkpoint、CSV、图统计和可视化输出。
- `config.yaml`：默认调参入口，日常实验优先修改这里。
- `readme.md`：本说明文件。

## 默认构图规则

对于样本 `offset`：

```text
input_start_idx = offset
input_end_idx   = offset + seq_len - 1
target_idx      = offset + seq_len + steps - 1
graph_end_idx   = input_end_idx
graph_start_idx = graph_end_idx - graph_window + 1
```

图只使用 `[graph_start_idx, graph_end_idx]` 的历史收益率，且断言 `graph_end_idx < target_idx`。股票对只在共同有效日期数不少于 `min_overlap` 时计算 Pearson 相关。正边满足 `rho >= pos_threshold`，负边满足 `rho <= -neg_threshold`，每个目标节点最多保留 `topk_positive` 条正边和 `topk_negative` 条负边。

## 运行命令

使用指定解释器：

```powershell
cd D:\finance\model\Signed_StockMixer
& 'C:\Users\marti\anaconda3\envs\finance\python.exe' .\src\train_signed_stockmixer.py
```

默认会读取项目根目录的 `config.yaml`。建议把正式调参都放在这里完成，训练启动后会把实际生效配置复制到本次实验目录的 `config.yaml` 中，方便复现实验。

指定其他配置文件：

```powershell
& 'C:\Users\marti\anaconda3\envs\finance\python.exe' .\src\train_signed_stockmixer.py --config .\config.yaml
```

查看参数：

```powershell
& 'C:\Users\marti\anaconda3\envs\finance\python.exe' .\src\train_signed_stockmixer.py --help
```

临时覆盖少量参数：

```powershell
& 'C:\Users\marti\anaconda3\envs\finance\python.exe' .\src\train_signed_stockmixer.py `
  --epochs 100 `
  --learning-rate 0.001 `
  --graph-window 20 `
  --graph-update-interval 5 `
  --topk-positive 5 `
  --topk-negative 5 `
  --min-overlap 10 `
  --device auto
```

命令行参数只有显式写出时才会覆盖 `config.yaml`，不会再用命令行默认值偷偷覆盖 YAML。

基线与消融：

```powershell
# 原 StockMixer 基线
model:
  name: stockmixer

# Positive-only graph
graph:
  variant: positive_only

# Binary Signed Graph
graph:
  binary_graph: true
```

## 输出目录

每次运行自动写入：

```text
outputs/YYYYMMDD_HHMMSS_MARKET/
├─ logs/
│  └─ train.log
├─ configs/
│  ├─ config.yaml
│  ├─ environment.txt
│  └─ model_summary.txt
├─ checkpoints/
│  ├─ best_model.pt
│  └─ last_model.pt
├─ tables/
│  ├─ metrics.json
│  ├─ history.csv
│  ├─ predictions.csv
│  └─ graph_statistics.json
├─ graph_cache/
│  ├─ metadata.json
│  └─ graphs.pt
└─ figures/
   ├─ loss_curve.png
   ├─ validation_metrics.png
   ├─ prediction_vs_actual.png
   ├─ prediction_scatter.png
   ├─ residual_distribution.png
   └─ graph_statistics.png
```

例如：

```text
outputs/20260311_103322_NASDAQ/
```

## 可视化说明

训练脚本会优先使用 `matplotlib` 生成标准图片。如果当前解释器缺失 `matplotlib`，脚本会自动使用内置纯 PNG fallback 生成基础图片，并在日志中记录降级原因。
