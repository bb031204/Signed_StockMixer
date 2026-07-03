import torch
import torch.nn as nn
import torch.nn.functional as F

acv = nn.GELU()

def get_loss(prediction, ground_truth, base_price, mask, batch_size, alpha):
    device = prediction.device
    all_one = torch.ones(batch_size, 1, dtype=torch.float32).to(device)
    return_ratio = torch.div(torch.sub(prediction, base_price), base_price)
    reg_loss = F.mse_loss(return_ratio * mask, ground_truth * mask)
    pre_pw_dif = torch.sub(
        return_ratio @ all_one.t(),
        all_one @ return_ratio.t()
    )
    gt_pw_dif = torch.sub(
        all_one @ ground_truth.t(),
        ground_truth @ all_one.t()
    )
    mask_pw = mask @ mask.t()
    rank_loss = torch.mean(
        F.relu(pre_pw_dif * gt_pw_dif * mask_pw)
    )
    loss = reg_loss + alpha * rank_loss
    return loss, reg_loss, rank_loss, return_ratio


class MixerBlock(nn.Module):
    def __init__(self, mlp_dim, hidden_dim, dropout=0.0):
        super(MixerBlock, self).__init__()
        self.mlp_dim = mlp_dim
        self.dropout = dropout

        self.dense_1 = nn.Linear(mlp_dim, hidden_dim)
        self.LN = acv
        self.dense_2 = nn.Linear(hidden_dim, mlp_dim)

    def forward(self, x):
        x = self.dense_1(x)
        x = self.LN(x)
        if self.dropout != 0.0:
            x = F.dropout(x, p=self.dropout)
        x = self.dense_2(x)
        if self.dropout != 0.0:
            x = F.dropout(x, p=self.dropout)
        return x


class Mixer2d(nn.Module):
    def __init__(self, time_steps, channels):
        super(Mixer2d, self).__init__()
        self.LN_1 = nn.LayerNorm([time_steps, channels])
        self.LN_2 = nn.LayerNorm([time_steps, channels])
        self.timeMixer = MixerBlock(time_steps, time_steps)
        self.channelMixer = MixerBlock(channels, channels)

    def forward(self, inputs):
        x = self.LN_1(inputs)
        x = x.permute(0, 2, 1)
        x = self.timeMixer(x)
        x = x.permute(0, 2, 1)

        x = self.LN_2(x + inputs)
        y = self.channelMixer(x)
        return x + y


class TriU(nn.Module):
    def __init__(self, time_step):
        super(TriU, self).__init__()
        self.time_step = time_step
        self.triU = nn.ParameterList(
            [
                nn.Linear(i + 1, 1)
                for i in range(time_step)
            ]
        )

    def forward(self, inputs):
        x = self.triU[0](inputs[:, :, 0].unsqueeze(-1))
        for i in range(1, self.time_step):
            x = torch.cat([x, self.triU[i](inputs[:, :, 0:i + 1])], dim=-1)
        return x


class TimeMixerBlock(nn.Module):
    def __init__(self, time_step):
        super(TimeMixerBlock, self).__init__()
        self.time_step = time_step
        self.dense_1 = TriU(time_step)
        self.LN = acv
        self.dense_2 = TriU(time_step)

    def forward(self, x):
        x = self.dense_1(x)
        x = self.LN(x)
        x = self.dense_2(x)
        return x


class MultiScaleTimeMixer(nn.Module):
    def __init__(self, time_step, channel, scale_count=1):
        super(MultiScaleTimeMixer, self).__init__()
        self.time_step = time_step
        self.scale_count = scale_count
        self.mix_layer = nn.ParameterList([nn.Sequential(
            nn.Conv1d(in_channels=channel, out_channels=channel, kernel_size=2 ** i, stride=2 ** i),
            TriU(int(time_step / 2 ** i)),
            nn.Hardswish(),
            TriU(int(time_step / 2 ** i))
        ) for i in range(scale_count)])
        self.mix_layer[0] = nn.Sequential(
            nn.LayerNorm([time_step, channel]),
            TriU(int(time_step)),
            nn.Hardswish(),
            TriU(int(time_step))
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        y = self.mix_layer[0](x)
        for i in range(1, self.scale_count):
            y = torch.cat((y, self.mix_layer[i](x)), dim=-1)
        return y


class Mixer2dTriU(nn.Module):
    def __init__(self, time_steps, channels):
        super(Mixer2dTriU, self).__init__()
        self.LN_1 = nn.LayerNorm([time_steps, channels])
        self.LN_2 = nn.LayerNorm([time_steps, channels])
        self.timeMixer = TriU(time_steps)
        self.channelMixer = MixerBlock(channels, channels)

    def forward(self, inputs):
        x = self.LN_1(inputs)
        x = x.permute(0, 2, 1)
        x = self.timeMixer(x)
        x = x.permute(0, 2, 1)

        x = self.LN_2(x + inputs)
        y = self.channelMixer(x)
        return x + y


class MultTime2dMixer(nn.Module):
    def __init__(self, time_step, channel, scale_dim=8):
        super(MultTime2dMixer, self).__init__()
        self.mix_layer = Mixer2dTriU(time_step, channel)
        self.scale_mix_layer = Mixer2dTriU(scale_dim, channel)

    def forward(self, inputs, y):
        y = self.scale_mix_layer(y)
        x = self.mix_layer(inputs)
        return torch.cat([inputs, x, y], dim=1)


class NoGraphMixer(nn.Module):
    def __init__(self, stocks, hidden_dim=20):
        super(NoGraphMixer, self).__init__()
        self.dense1 = nn.Linear(stocks, hidden_dim)
        self.activation = nn.Hardswish()
        self.dense2 = nn.Linear(hidden_dim, stocks)
        self.layer_norm_stock = nn.LayerNorm(stocks)

    def forward(self, inputs):
        x = inputs
        x = x.permute(1, 0)
        x = self.layer_norm_stock(x)
        x = self.dense1(x)
        x = self.activation(x)
        x = self.dense2(x)
        x = x.permute(1, 0)
        return x


class SignedGraphMixer(nn.Module):
    """One-layer sparse signed graph mixer over the stock dimension.

    Input x shape: [num_stocks, hidden_dim]. The stock dimension is the
    cross-section for one offset, not a mini-batch dimension.
    Edge indices are COO tensors with shape [2, num_edges], where row 0 is
    source stock index and row 1 is target stock index.
    """

    def __init__(self, hidden_dim, dropout=0.1):
        super(SignedGraphMixer, self).__init__()
        self.self_fc = nn.Linear(hidden_dim, hidden_dim)
        self.pos_fc = nn.Linear(hidden_dim, hidden_dim)
        self.neg_fc = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _empty_edge_tensor(device):
        return torch.empty((2, 0), dtype=torch.long, device=device)

    @staticmethod
    def _empty_weight_tensor(device):
        return torch.empty((0,), dtype=torch.float32, device=device)

    def _aggregate(self, x, edge_index, edge_weight, linear, node_mask):
        # x: [num_stocks, hidden_dim], edge_index: [2, num_edges]
        num_stocks = x.shape[0]
        device = x.device
        if edge_index is None:
            edge_index = self._empty_edge_tensor(device)
        if edge_weight is None:
            edge_weight = self._empty_weight_tensor(device)
        edge_index = edge_index.to(device=device, dtype=torch.long)
        edge_weight = edge_weight.to(device=device, dtype=x.dtype)

        out = torch.zeros_like(x)
        if edge_index.numel() == 0:
            return out

        src = edge_index[0]
        dst = edge_index[1]
        valid = (src >= 0) & (src < num_stocks) & (dst >= 0) & (dst < num_stocks)
        if node_mask is not None:
            flat_mask = node_mask.view(-1).to(device=device, dtype=torch.bool)
            valid = valid & flat_mask[src] & flat_mask[dst]
        if not torch.any(valid):
            return out

        src = src[valid]
        dst = dst[valid]
        weights = edge_weight[valid].clamp_min(0).unsqueeze(-1)
        transformed = linear(x)
        messages = transformed[src] * weights
        out.index_add_(0, dst, messages)

        degree = torch.zeros(num_stocks, 1, dtype=x.dtype, device=device)
        degree.index_add_(0, dst, weights)
        out = out / degree.clamp_min(1e-12)
        return out

    def forward(
        self,
        x,
        pos_edge_index=None,
        pos_edge_weight=None,
        neg_edge_index=None,
        neg_edge_weight=None,
        node_mask=None,
    ):
        # x: [num_stocks, hidden_dim]; node_mask: [num_stocks] or [num_stocks, 1]
        if node_mask is not None:
            mask = node_mask.to(device=x.device, dtype=x.dtype).view(-1, 1)
            x_for_message = x * mask
        else:
            mask = None
            x_for_message = x

        pos_msg = self._aggregate(x_for_message, pos_edge_index, pos_edge_weight, self.pos_fc, node_mask)
        neg_msg = self._aggregate(x_for_message, neg_edge_index, neg_edge_weight, self.neg_fc, node_mask)
        mixed = self.self_fc(x_for_message) + pos_msg + neg_msg
        mixed = self.dropout(self.activation(mixed))
        out = self.layer_norm(x + mixed)
        if mask is not None:
            out = out * mask
        return out


class StockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(StockMixer, self).__init__()
        scale_dim = 8
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)
        self.stock_mixer = NoGraphMixer(stocks, market)
        self.time_fc_ = nn.Linear(time_steps * 2 + scale_dim, 1)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        y = self.channel_fc(y).squeeze(-1)

        z = self.stock_mixer(y)
        y = self.time_fc(y)
        z = self.time_fc_(z)
        return y + z


class SignedStockMixer(nn.Module):
    """StockMixer variant that replaces stock mixing with SignedGraphMixer.

    inputs: [num_stocks, time_steps, channels]
    graph mixer input/output: [num_stocks, time_steps * 2 + scale_dim]
    prediction output: [num_stocks, 1], identical to StockMixer.
    """

    def __init__(self, stocks, time_steps, channels, market, scale, dropout=0.1):
        super(SignedStockMixer, self).__init__()
        scale_dim = 8
        hidden_dim = time_steps * 2 + scale_dim
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(hidden_dim, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)
        self.signed_graph_mixer = SignedGraphMixer(hidden_dim=hidden_dim, dropout=dropout)
        self.time_fc_ = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        inputs,
        pos_edge_index=None,
        pos_edge_weight=None,
        neg_edge_index=None,
        neg_edge_weight=None,
        node_mask=None,
    ):
        # inputs: [num_stocks, seq_len, num_features]
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        y = self.channel_fc(y).squeeze(-1)

        z = self.signed_graph_mixer(
            y,
            pos_edge_index=pos_edge_index,
            pos_edge_weight=pos_edge_weight,
            neg_edge_index=neg_edge_index,
            neg_edge_weight=neg_edge_weight,
            node_mask=node_mask,
        )
        y = self.time_fc(y)
        z = self.time_fc_(z)
        return y + z
