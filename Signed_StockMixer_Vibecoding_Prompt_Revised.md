# Signed StockMixer 第一版工程实现提示词（修订版）

你是一名熟悉金融时间序列预测、PyTorch、图神经网络和科研代码复现的高级算法工程师。请直接在本地工程中完成 **Signed StockMixer** 的设计、实现、训练、验证、测试、日志记录和可视化。不要只给出伪代码或修改建议，必须先仔细阅读原始 StockMixer 代码，再完成可运行实现。

---

## 1. 项目目录与硬性约束

所有读取、修改、新建和输出操作都必须限制在以下目录内：

```text
D:\finance\model\Signed_StockMixer
```

当前目录约定如下：

```text
D:\finance\model\Signed_StockMixer
├─ dataset\          # 已有数据集，不允许移动、删除或覆盖原始数据
├─ src\              # 原始 StockMixer 源码，在此基础上修改
└─ outputs\          # 当前可能不存在，需要自动创建
```

硬性要求：

1. 不得在 `D:\finance\model\Signed_StockMixer` 之外创建、移动或修改任何文件。
2. 不得破坏或覆盖 `dataset` 中的原始数据。
3. 必须在原 StockMixer 代码基础上修改，尽量复用原有：
   - 数据处理；
   - Indicator Mixing；
   - Time Mixing；
   - Prediction Head；
   - 损失函数；
   - 训练、验证与测试流程；
   - 评价指标。
4. 核心改动仅为：

```text
原 Stock Mixing
→
Signed Graph Mixing
```

5. 原 StockMixer 必须保留，继续作为基线模型运行。
6. Signed StockMixer 第一版必须保持简洁：
   - 只使用 1 层 Signed Graph Mixer；
   - 不加入 Transformer、ODE、课程学习、多层注意力或复杂多任务模块；
   - 不实现市场中性化，只预留后续扩展说明。
7. 所有路径优先使用项目根目录相对路径，并使用 `pathlib.Path`。
8. 所有新增代码必须兼容 Windows。
9. 所有新增关键代码必须注明张量形状、股票维度、时间维度和特征维度。
10. 不得伪造训练结果、测试指标、输出文件或可视化图片。

---

## 2. 第一版必须严格兼容原 StockMixer 训练方式

原 StockMixer 的训练方式是：

- 每次根据一个时间窗口 `offset` 取样；
- 一次前向传播包含同一预测日期上的全部股票；
- 股票维度不是传统 batch 维度；
- 不使用传统 mini-batch。

典型输入形式为：

```python
eod_data[:, offset:offset + seq_len, :]
```

形状类似：

```text
[num_stocks, seq_len, num_features]
```

例如：

```text
[1026, 16, 5]
```

因此第一版必须采用：

```text
X: [num_stocks, seq_len, num_features]
H: [num_stocks, hidden_dim]
```

不得擅自改为：

```text
[batch_size, num_stocks, hidden_dim]
```

也不得在第一版引入传统：

```yaml
batch_size: 32
```

训练单位必须保持为：

```text
一个时间 offset
×
该日期完整股票横截面
```

允许每个 epoch 打乱训练集内的 offset 顺序，但：

- 每个 offset 必须仍包含完整股票横截面；
- 验证集和测试集应按时间顺序处理；
- 不得随机拆分训练、验证、测试时间。

---

## 3. 总体模型目标

实现一个用于多股票联合预测的轻量级 **Dynamic Signed StockMixer**：

```text
多股票历史输入
    ↓
Indicator Mixing（保留原 StockMixer）
    ↓
Time Mixing（保留原 StockMixer）
    ↓
Dynamic Signed Graph Mixing（替换原 Stock Mixing）
    ↓
Prediction Head（尽量保留原实现）
    ↓
预测每只股票下一交易日收益率或原项目定义的预测目标
```

核心思想：

- 每只股票是一个节点；
- 正边表示历史窗口内稳定的同向关系；
- 负边表示历史窗口内稳定的反向关系；
- Signed Graph 只负责股票间信息交互；
- Indicator Mixing 和 Time Mixing 继续负责单股票内部特征与时间建模；
- 图只能由当前预测时点及其之前的数据构建；
- 不得使用未来标签构图。

---

## 4. 编码前必须完成的项目审查

开始修改前，请先完整检查 `src`，确认以下内容：

1. 原 StockMixer 主模型文件和类名；
2. 原训练入口文件；
3. `get_batch(offset)` 的具体实现；
4. Indicator Mixing、Time Mixing、Stock Mixing 的类名与调用顺序；
5. 输入张量形状；
6. Stock Mixing 输入输出形状；
7. Prediction Head 的输入输出形状；
8. `mask_data`、`price_data`、`gt_data` 的含义和索引方式；
9. `seq_len`、`steps`、训练区间、验证区间、测试区间；
10. 原始损失函数 `get_loss()` 的实现；
11. 原模型是否使用：

```text
MSE loss + alpha × ranking loss
```

12. 原项目已有的评价指标；
13. 原优化器、学习率调度和早停逻辑；
14. 数据中的股票顺序是否固定；
15. 缺失股票、停牌和上市时间不同的处理方式。

不得根据文件名或经验盲目重写。

如果原项目确实采用：

```text
MSE + ranking loss
```

第一版 Signed StockMixer 必须完整保留该损失函数及其默认超参数，不得简化为纯 MSE。

---

## 5. 模型结构替换要求

### 5.1 原结构

```text
Indicator Mixer
→ Time Mixer
→ Stock Mixer
→ Prediction Head
```

### 5.2 替换后结构

```text
Indicator Mixer
→ Time Mixer
→ Signed Graph Mixer
→ Prediction Head
```

### 5.3 必须保持一致的内容

为了保证公平对比，除 Stock Mixing 外，以下部分应尽量与原模型一致：

- 输入数据；
- 数据划分；
- Indicator Mixing；
- Time Mixing；
- Prediction Head；
- 损失函数；
- rank loss 系数；
- 优化器；
- 学习率调度；
- epoch 数；
- 随机种子；
- 评价指标；
- mask 处理；
- 训练与测试流程。

不得同时修改多个核心模块，否则无法判断性能变化是否来自 Signed Graph。

---

## 6. 动态带符号图构建

### 6.1 第一版构图方式

第一版使用：

```text
滚动历史简单收益率
+
Pearson 相关系数
+
阈值
+
正负 top-k 稀疏化
```

优先复用原项目中与预测目标一致的历史简单收益率：

\[
r_{i,t}
=
\frac{P_{i,t}-P_{i,t-1}}{P_{i,t-1}}
\]

如果 `gt_data` 中存储的是该收益率，可以复用，但必须先确认：

1. `gt_data[:, t]` 的真实含义；
2. 是否做过归一化、截断或其他加工；
3. 是否存在标签位移；
4. 是否适合提取历史关系；
5. 构图切片是否严格截止于当前输入窗口最后一天。

如果 `gt_data` 不适合构图，再从原始价格数据计算简单收益率。

第一版不要混用对数收益率和简单收益率。

---

## 7. 时间索引必须明确分离

对于一个训练样本 `offset`，必须显式定义：

```python
input_start_idx = offset
input_end_idx = offset + seq_len - 1
target_idx = offset + seq_len + steps - 1
graph_end_idx = input_end_idx
graph_start_idx = graph_end_idx - graph_window + 1
```

必须满足：

```text
graph_end_idx == input_end_idx
graph_end_idx < target_idx
```

图构建绝不能使用：

```text
target_idx
```

或任何晚于 `input_end_idx` 的数据。

若：

```text
graph_window > seq_len
```

允许图窗口向输入窗口之前延伸，但不得向未来延伸。

如果早期样本历史不足 `graph_window`：

- 可使用现有历史；
- 但必须满足最小历史长度；
- 不满足时应跳过该 offset 或明确使用降级策略；
- 不得使用未来数据补齐。

---

## 8. 正负边定义

对于预测时点 `t`，只使用：

```text
[graph_start_idx, graph_end_idx]
```

内的历史有效收益率计算：

\[
\rho_{ij,t}
=
Corr(r_i, r_j)
\]

定义：

```text
正边：rho_ij >= pos_threshold
负边：rho_ij <= -neg_threshold
无边：其余情况
```

默认参数建议：

```yaml
graph:
  graph_window: 20
  graph_update_interval: 5
  pos_threshold: 0.3
  neg_threshold: 0.3
  topk_positive: 5
  topk_negative: 5
  min_overlap: 10
  use_edge_weight: true
  binary_graph: false
  variant: signed
  mode: dynamic_rolling_graph
```

其中：

- 每个节点最多保留 `topk_positive` 条最强正边；
- 每个节点最多保留 `topk_negative` 条绝对值最大的负边；
- 自环不参与 top-k；
- 节点自身信息通过模型残差保留；
- 正边权重默认使用 `rho_ij`；
- 负边权重默认使用 `abs(rho_ij)`。

所有参数必须可配置，不能写死。

---

## 9. mask 与图构建的交互

这是第一版的关键要求。

原 StockMixer 中存在：

```text
mask_batch: [num_stocks, 1]
```

Signed Graph 引入后，必须区分：

```text
history_valid_mask
target_valid_mask
```

### 9.1 构图阶段

不能把缺失收益率直接填 0 后计算相关系数。

对股票 \(i,j\)，仅使用两者同时有效的日期：

\[
T_{ij}
=
\{t \mid mask_{i,t}=1 \land mask_{j,t}=1\}
\]

只有满足：

\[
|T_{ij}| \ge min\_overlap
\]

才计算相关系数。

否则：

```text
i 和 j 不连边
```

需要正确处理：

- 停牌；
- 尚未上市；
- 退市；
- 数据缺失；
- 无足够历史。

### 9.2 图传播阶段

当前预测时点无效的节点不能向其他股票传播信息。

传播前可以：

```python
x = x * node_mask
```

并过滤边：

```python
valid_edge = node_mask[src] & node_mask[dst]
```

只保留源节点和目标节点都有效的边。

### 9.3 损失阶段

损失只能在有效标签节点上计算：

```python
loss = get_loss(pred[target_mask], target[target_mask], ...)
```

必须继续沿用原项目的 mask 规则和 ranking loss 规则。

### 9.4 孤立节点

对于没有正边和负边的股票，模型仍必须通过自身残差完成预测：

\[
H_i'
=
LayerNorm
\left(
H_i + \phi(H_iW_{self})
\right)
\]

不得因无邻居产生：

- NaN；
- 除零；
- 全零输出；
- 程序崩溃。

---

## 10. 图更新策略

第一版默认使用：

```text
dynamic_rolling_graph
```

图每隔：

```text
graph_update_interval
```

个交易日更新一次，其余 offset 复用最近一次图。

示例：

```text
offset 0  构图
offset 1  复用
offset 2  复用
offset 3  复用
offset 4  复用
offset 5  重新构图
```

验证集和测试集构图时：

- 可以使用该日期之前的训练期历史；
- 可以使用已发生的验证期或测试期历史；
- 不得使用预测日期之后的数据。

---

## 11. 图缓存必须使用稀疏表示

禁止长期缓存：

```text
[num_stocks, num_stocks]
```

的稠密正负邻接矩阵。

NASDAQ 等数据中股票数量可能超过 1000，稠密缓存会造成数 GB 甚至更大的存储占用。

必须使用稀疏 COO 结构，例如：

```text
pos_edge_index: [2, num_pos_edges]
pos_edge_weight: [num_pos_edges]

neg_edge_index: [2, num_neg_edges]
neg_edge_weight: [num_neg_edges]
```

推荐缓存内容：

```python
{
    "offset": ...,
    "date": ...,
    "pos_edge_index": ...,
    "pos_edge_weight": ...,
    "neg_edge_index": ...,
    "neg_edge_weight": ...,
    "node_mask": ...,
}
```

推荐输出结构：

```text
graph_cache/
├─ metadata.json
└─ graphs.pt
```

`metadata.json` 至少记录：

```text
graph_window
graph_update_interval
pos_threshold
neg_threshold
topk_positive
topk_negative
min_overlap
use_edge_weight
binary_graph
股票数量
股票顺序哈希
构图配置哈希
```

当构图参数、股票顺序或数据划分变化时，必须自动重新构图，不能误用旧缓存。

构图计算过程中可以短暂使用稠密相关矩阵，但保存时必须转换为稀疏格式。

---

## 12. 图在训练循环中的注入路径

必须采用：

```text
训练脚本显式获取图
→
显式传入 model.forward()
```

推荐逻辑：

```python
data_batch, mask_batch, price_batch, gt_batch = get_batch(offset)

graph = graph_provider.get_graph(
    offset=offset,
    input_end_idx=input_end_idx,
)

prediction = model(
    data_batch,
    pos_edge_index=graph.pos_edge_index,
    pos_edge_weight=graph.pos_edge_weight,
    neg_edge_index=graph.neg_edge_index,
    neg_edge_weight=graph.neg_edge_weight,
    node_mask=mask_batch,
)
```

模型接口示例：

```python
def forward(
    self,
    x,
    pos_edge_index,
    pos_edge_weight,
    neg_edge_index,
    neg_edge_weight,
    node_mask=None,
):
    ...
```

不得：

1. 在模型 `forward()` 内读取磁盘图文件；
2. 在模型内部根据 offset 自行查缓存；
3. 将文件路径写入模型；
4. 为加入图而强行重写成复杂 Dataset/DataLoader 框架。

推荐职责划分：

```text
get_batch(offset)
    → 获取特征、标签、价格、mask

graph_provider.get_graph(offset)
    → 获取当前 offset 对应稀疏正负图

model.forward(...)
    → 仅执行神经网络计算
```

---

## 13. 轻量 Signed Graph Mixer

实现一个独立模块，例如：

```python
class SignedGraphMixer(nn.Module):
    ...
```

输入：

```text
x: [num_stocks, hidden_dim]

pos_edge_index: [2, num_pos_edges]
pos_edge_weight: [num_pos_edges]

neg_edge_index: [2, num_neg_edges]
neg_edge_weight: [num_neg_edges]

node_mask: [num_stocks] 或 [num_stocks, 1]
```

第一版不支持多日期图 batch。

### 13.1 正负关系独立传播

推荐数学形式：

\[
M^+
=
Aggregate^+
\left(
H W_{pos}
\right)
\]

\[
M^-
=
Aggregate^-
\left(
H W_{neg}
\right)
\]

\[
H'
=
LayerNorm
\left[
H
+
Dropout
\left(
\phi
\left(
HW_{self}
+
M^+
+
M^-
\right)
\right)
\right]
\]

要求：

1. 使用独立参数：
   - `W_self`
   - `W_pos`
   - `W_neg`
2. 不要简单将负邻居特征乘以 `-1`。
3. 对正负边分别进行归一化。
4. 无邻居节点必须安全处理。
5. 保留残差连接。
6. 使用 `LayerNorm`。
7. 默认使用 1 层。
8. 激活函数优先沿用原 StockMixer；否则使用 GELU。
9. 支持 dropout。
10. 输出维度与输入维度保持一致。

### 13.2 稀疏聚合

优先使用原生 PyTorch 的：

```text
index_add_
scatter_add_
```

或项目已有的 PyTorch Geometric。

不要为第一版额外引入大型第三方 Signed GNN 库。

需要按目标节点进行加权聚合，并按正边、负边分别计算节点度归一化。

### 13.3 边权模式

支持：

```yaml
use_edge_weight: true
binary_graph: false
```

当：

```yaml
binary_graph: true
```

时，所有保留边权重设为 1，用于消融。

---

## 14. Signed StockMixer 模型类

新增模型类，例如：

```python
class SignedStockMixer(nn.Module):
    ...
```

但实际文件名和代码结构应遵循原项目风格。

模型必须：

1. 调用原 Indicator Mixing；
2. 调用原 Time Mixing；
3. 不调用原 Stock Mixing；
4. 调用新的 Signed Graph Mixer；
5. 调用原 Prediction Head；
6. 输出与原 StockMixer 相同形状的预测结果；
7. 支持原 `get_loss()`；
8. 支持原 mask 逻辑；
9. 支持原训练、验证和测试流程。

---

## 15. 损失函数要求

第一版必须优先复用原 StockMixer 的损失函数。

如果原项目为：

\[
L
=
L_{MSE}
+
\alpha L_{rank}
\]

则 Signed StockMixer 必须使用完全相同的：

- MSE 定义；
- ranking loss 定义；
- `alpha`；
- mask；
- 标签；
- 归一化方式。

不得出现：

```text
StockMixer 使用 MSE + rank loss
Signed StockMixer 使用纯 MSE
```

否则对比不公平。

配置应类似：

```yaml
loss:
  use_original_stockmixer_loss: true
  rank_loss_alpha: 保持原默认值
```

如果原损失函数与模型类无关，应直接复用。

如果存在轻微接口不匹配，只允许做必要适配，不得改变损失逻辑。

---

## 16. 第一版配置建议

不要设置传统 batch size。

建议配置：

```yaml
model:
  name: signed_stockmixer
  hidden_dim: 64
  dropout: 0.1

graph:
  mode: dynamic_rolling_graph
  variant: signed
  graph_window: 20
  graph_update_interval: 5
  pos_threshold: 0.3
  neg_threshold: 0.3
  topk_positive: 5
  topk_negative: 5
  min_overlap: 10
  use_edge_weight: true
  binary_graph: false

training:
  seed: 42
  epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
  patience: 15
  shuffle_train_offsets: true
  device: auto
```

第一版明确不实现：

```yaml
neutralize_market: false
```

不要加入额外市场指数数据源。

可以在 README 或注释中说明该功能是后续扩展方向，但不要写空实现增加调试负担。

---

## 17. 训练、验证与测试入口

请在 `src` 中新增清晰入口，例如：

```text
src/train_signed_stockmixer.py
```

该脚本必须完成：

1. 读取配置；
2. 读取命令行参数；
3. 设置随机种子；
4. 自动选择 CPU 或 CUDA；
5. 加载原 StockMixer 数据；
6. 验证股票顺序；
7. 检查时间索引；
8. 构建或加载稀疏图缓存；
9. 初始化 Signed StockMixer；
10. 逐 epoch 训练；
11. 每个 epoch 后验证；
12. 使用原损失函数；
13. 早停；
14. 保存最佳模型；
15. 保存最后模型；
16. 训练结束后重新加载最佳模型；
17. 最终测试一次；
18. 保存预测结果；
19. 保存图统计；
20. 绘制可视化；
21. 将全部终端输出同步保存到日志。

允许新增必要文件，例如：

```text
src/models/signed_graph_mixer.py
src/models/signed_stockmixer.py
src/utils/graph_builder.py
src/utils/graph_cache.py
src/utils/experiment_logger.py
src/utils/visualization.py
```

但不要过度拆分。

---

## 18. 输出目录

`outputs` 不存在时自动创建。

必须按以下多级目录保存：

```text
outputs/
└─ YYYY/
   └─ MM/
      └─ DD/
         └─ HH/
            └─ MM/
```

例如：

```text
outputs/2026/07/03/14/25/
```

如果同一分钟启动多个实验，为避免覆盖，自动使用：

```text
outputs/2026/07/03/14/25_01/
```

可选新增：

```text
outputs/latest_run.txt
```

用于记录最近一次实验目录。

本次实验目录至少包含：

```text
outputs/YYYY/MM/DD/HH/MM/
├─ train.log
├─ config.yaml
├─ environment.txt
├─ model_summary.txt
├─ best_model.pt
├─ last_model.pt
├─ metrics.json
├─ history.csv
├─ predictions.csv
├─ graph_statistics.json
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

---

## 19. 终端输出与日志

训练信息必须同时：

```text
实时输出到终端
+
完整写入 train.log
```

### 19.1 启动信息

至少输出：

```text
实验目录
运行时间
随机种子
Python 版本
PyTorch 版本
CUDA 是否可用
GPU 名称
数据集路径
训练/验证/测试时间范围
训练 offset 数
验证 offset 数
测试 offset 数
股票数量
特征数量
seq_len
steps
graph_window
图更新间隔
正负阈值
正负 top-k
min_overlap
模型参数量
可训练参数量
原损失函数说明
rank loss alpha
```

### 19.2 每轮训练输出

每个 epoch 至少输出：

```text
Epoch 001/100
Train Loss
Train MSE Component
Train Rank Loss Component
Val Loss
Val MSE Component
Val Rank Loss Component
Val MAE
Val RMSE
Val Directional Accuracy
Val IC
Val RankIC
Learning Rate
Epoch Time
Best Epoch
Early Stop Counter
```

若原项目已有其他指标，继续保留。

### 19.3 最终测试输出

最终测试必须仅在最佳模型确定后执行一次，并输出：

```text
Best Epoch
Test Loss
Test MSE Component
Test Rank Loss Component
Test MAE
Test MSE
Test RMSE
Test Directional Accuracy
Test Pearson IC
Test Spearman RankIC
总训练时间
平均每轮时间
最佳模型路径
预测结果路径
图像目录
```

无法计算的指标必须输出：

```text
N/A + 具体原因
```

不得静默跳过。

---

## 20. 评价指标

保留原 StockMixer 指标，并尽量统一计算：

### 回归指标

- MSE
- RMSE
- MAE

### 方向指标

\[
DA
=
mean(sign(\hat y)=sign(y))
\]

如果标签不是收益率，需要先判断该指标是否有金融意义。

### 横截面金融指标

必须按交易日，在股票横截面上计算：

- Pearson IC；
- Spearman RankIC。

不能把所有日期和股票扁平化后计算一个总相关系数。

最终至少报告：

```text
Mean IC
Mean RankIC
```

如样本允许，可以附：

```text
IC Std
ICIR
RankIC Std
RankICIR
```

---

## 21. 模型保存

必须保存：

```text
best_model.pt
last_model.pt
```

checkpoint 至少包含：

```text
model_state_dict
optimizer_state_dict
scheduler_state_dict
epoch
best_metric
完整配置
股票顺序
特征列表
seq_len
steps
图构建参数
图缓存配置哈希
```

最终测试前必须重新加载：

```text
best_model.pt
```

不得直接使用最后一轮权重测试。

---

## 22. history.csv

每个 epoch 一行，至少包含：

```text
epoch
train_loss
train_mse_loss
train_rank_loss
val_loss
val_mse_loss
val_rank_loss
val_mae
val_mse
val_rmse
val_directional_accuracy
val_ic
val_rank_ic
learning_rate
epoch_time_sec
```

---

## 23. predictions.csv

至少包含：

```text
date
offset
stock_id
target
prediction
error
abs_error
direction_correct
valid_mask
```

如果存在原始未标准化目标，建议同时保存：

```text
target_raw
prediction_raw
```

---

## 24. graph_statistics.json

至少记录：

```text
股票节点数
构图数量
平均正边数
平均负边数
正边占比
负边占比
平均正邻居数
平均负邻居数
无正边节点比例
无负边节点比例
完全孤立节点比例
正边平均权重
负边平均绝对权重
无负边图数量
因 min_overlap 被过滤的股票对数量
```

---

## 25. 可视化

所有图片保存到：

```text
figures/
```

要求：

- 至少 150 dpi；
- 使用 `Agg` 后端；
- 不调用阻塞式 `plt.show()`；
- 使用 `tight_layout()`；
- 绘制后关闭 figure。

### 25.1 loss_curve.png

绘制：

- Train Loss；
- Validation Loss。

如方便，可同时单独绘制：

- MSE component；
- Rank loss component。

### 25.2 validation_metrics.png

绘制最重要的验证指标，例如：

- Validation MAE；
- Validation RankIC；
- Directional Accuracy。

不要在一张图中混合过多不同量纲。

### 25.3 prediction_vs_actual.png

如果股票数量较多：

- 选择 3 至 5 支测试样本完整的代表性股票；
- 或绘制每日横截面平均真实值与预测值。

选择规则必须写入日志。

### 25.4 prediction_scatter.png

绘制：

```text
x = actual
y = prediction
```

添加：

```text
y = x
```

参考线，并标注样本数和相关系数。

### 25.5 residual_distribution.png

绘制预测残差分布。

### 25.6 graph_statistics.png

优先绘制：

- 正边数与负边数随图更新时间变化；
- 或正负节点度分布；
- 或正负边权重分布。

不要默认绘制完整股票网络图。

---

## 26. 命令行接口

必须支持：

```powershell
cd D:\finance\model\Signed_StockMixer
python src\train_signed_stockmixer.py
```

支持：

```powershell
python src\train_signed_stockmixer.py --help
```

支持常用参数覆盖，例如：

```powershell
python src\train_signed_stockmixer.py `
  --epochs 100 `
  --learning-rate 0.001 `
  --graph-window 20 `
  --graph-update-interval 5 `
  --topk-positive 5 `
  --topk-negative 5 `
  --min-overlap 10 `
  --device auto
```

不要提供 `--batch-size`。

如果原项目已有 YAML 配置系统，命令行参数优先级高于配置文件。

---

## 27. 数据与张量完整性检查

必须加入明确断言：

1. 日期单调递增；
2. 股票 ID 不为空；
3. 股票顺序固定；
4. 图节点顺序与模型股票顺序一致；
5. `input_end_idx < target_idx`；
6. `graph_end_idx == input_end_idx`；
7. 图构建未读取未来数据；
8. `pos_edge_index` 与 `neg_edge_index` 无越界；
9. 同一股票对不能同时存在正边和负边；
10. 边权不含 NaN 或 Inf；
11. 输入特征不含未处理 NaN；
12. 标签 mask 正确；
13. 当前无效节点不参与图传播；
14. 损失只在有效标签上计算；
15. 无邻居节点不会产生除零；
16. 图缓存配置与当前实验一致。

---

## 28. 可复现性

要求：

1. 设置 Python、NumPy、PyTorch、CUDA 随机种子；
2. 记录随机种子；
3. 在合理范围启用确定性；
4. 保存完整配置；
5. 保存环境信息；
6. 记录训练、验证、测试时间范围；
7. 记录股票顺序；
8. 输出参数量；
9. 如果当前目录是 Git 仓库，记录 commit；
10. 若不是 Git 仓库，日志中明确说明。

---

## 29. 最小消融接口

代码必须支持：

```yaml
model:
  name: stockmixer
```

以及：

```yaml
model:
  name: signed_stockmixer
```

图配置至少支持：

```yaml
graph:
  variant: positive_only
```

和：

```yaml
graph:
  variant: signed
```

以及：

```yaml
graph:
  binary_graph: true
```

和：

```yaml
graph:
  binary_graph: false
```

至少保证以下实验无需重新修改代码：

1. 原 StockMixer；
2. Positive Graph StockMixer；
3. Signed StockMixer；
4. Binary Signed StockMixer；
5. Weighted Signed StockMixer。

第一版不要求自动批量运行这些消融，但接口必须可用。

---

## 30. 实施顺序

### 阶段一：原项目审查

- 找到训练入口；
- 找到 `get_batch(offset)`；
- 找到原 Stock Mixing；
- 确认张量形状；
- 确认损失函数；
- 确认 mask；
- 确认时间索引。

### 阶段二：图构建

- 实现历史简单收益率；
- 实现共同有效日期过滤；
- 实现 Pearson 相关；
- 实现阈值；
- 实现正负 top-k；
- 实现稀疏 COO；
- 实现图缓存；
- 实现图统计；
- 验证无未来泄漏。

### 阶段三：模型替换

- 实现 SignedGraphMixer；
- 实现 SignedStockMixer；
- 保留原 StockMixer；
- 确保维度完全对齐；
- 确保孤立节点可运行。

### 阶段四：训练集成

- 在训练循环中按 offset 获取图；
- 显式传入 forward；
- 保留原 get_loss；
- 保留 rank loss；
- 保留 mask；
- 实现日志和 checkpoint。

### 阶段五：结果与可视化

- 保存 history；
- 保存 predictions；
- 保存 graph statistics；
- 保存 metrics；
- 绘制必要图片。

### 阶段六：运行验证

至少完成：

1. 导入测试；
2. `--help` 测试；
3. 图构建 smoke test；
4. 单次 forward 测试；
5. 1 至 3 个 epoch 的小规模训练；
6. 验证集评估；
7. 最佳模型重新加载；
8. 最终测试；
9. 输出目录检查；
10. 图片生成检查；
11. NaN 与未来泄漏检查。

---

## 31. 验收标准

只有同时满足以下条件才算完成：

- [ ] 所有操作均位于 `D:\finance\model\Signed_StockMixer`。
- [ ] `dataset` 原始数据未被修改。
- [ ] 原 StockMixer 仍可运行。
- [ ] Signed StockMixer 只替换原 Stock Mixing。
- [ ] Indicator Mixing 保留。
- [ ] Time Mixing 保留。
- [ ] Prediction Head 尽量保留。
- [ ] 原 MSE + rank loss 保留。
- [ ] 没有传统 batch_size。
- [ ] 每次前向传播处理一个 offset 的完整股票横截面。
- [ ] 图通过训练循环显式传入模型。
- [ ] 图缓存使用稀疏 COO，而非稠密矩阵。
- [ ] 图构建严格截止于 input_end_idx。
- [ ] target_idx 未参与构图。
- [ ] mask 正确作用于构图、传播和损失。
- [ ] 正边与负边使用独立参数。
- [ ] 孤立节点可通过自身残差预测。
- [ ] 默认只使用一层 Signed Graph。
- [ ] 每轮训练与验证输出到终端。
- [ ] 终端日志完整保存。
- [ ] 最佳模型与最后模型均保存。
- [ ] 最终测试前重新加载最佳模型。
- [ ] 输出目录按 `outputs/YYYY/MM/DD/HH/MM/` 创建。
- [ ] history、predictions、metrics 和 graph statistics 均保存。
- [ ] 必要可视化自动生成。
- [ ] 至少完成一次 smoke test。
- [ ] 最终提供修改文件列表与运行命令。

---

## 32. 最终回复格式

完成后请按以下结构汇报：

```markdown
# 实现结果

## 1. 原项目审查结论
- 原训练入口：
- get_batch(offset)：
- 原 Stock Mixing：
- 输入形状：
- Stock Mixing 输入输出形状：
- 预测目标：
- mask 含义：
- 原损失函数：
- rank loss alpha：
- seq_len：
- steps：

## 2. 实际修改文件
- 文件路径：作用
- 文件路径：作用

## 3. Signed StockMixer 实际结构
- 保留模块：
- 替换模块：
- Signed Graph 输入输出：
- 正负聚合方式：
- mask 处理：
- 孤立节点处理：

## 4. 图构建与时间对齐
- 收益率来源：
- graph_start_idx：
- graph_end_idx：
- target_idx：
- 是否存在未来数据泄漏：
- 图缓存格式：
- 图更新间隔：

## 5. 运行命令
```powershell
...
```

## 6. 输出目录
```text
...
```

## 7. Smoke Test 结果
- 是否成功：
- 训练 epoch：
- 训练损失：
- 验证损失：
- 是否包含 rank loss：
- 是否生成最佳模型：
- 是否生成日志：
- 是否生成图片：
- 是否发现 NaN：

## 8. 当前限制
- 数据字段适配：
- 负边数量情况：
- 缺失节点情况：
- 后续可做的消融：
```

若存在无法完成的部分，必须明确说明：

1. 出错文件和行号；
2. 根本原因；
3. 已完成修复；
4. 尚未完成内容；
5. 可直接执行的下一步。

不得伪造运行结果。
