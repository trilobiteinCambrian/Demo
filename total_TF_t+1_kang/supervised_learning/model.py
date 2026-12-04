import torch.nn as nn
import torch
from torch_geometric.nn import MessagePassing


# --------------------------------------------------------
# MLP 基础块
# --------------------------------------------------------
class MLP(nn.Module):
    def __init__(self,
                 input_dim: int = 15,
                 hidden_dims: list = [128, 128],
                 output_dim: int = 15,
                 dropout_rate: float = 0.2,
                 activation_fn=nn.ELU):
        """
        初始化MLP
        :param input_dim: 输入维度
        :param hidden_dims: 隐藏层维度
        :param output_dim: 输出维度
        :param dropout_rate: dropout率 (防止过拟合)
        :param activation_fn: 激活函数
        """
        super().__init__()
        layers = []
        in_dim = input_dim

        # 构建隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation_fn())  # 添加激活函数
            layers.append(nn.Dropout(p=dropout_rate))
            in_dim = hidden_dim

        # 添加输出层
        layers.append(nn.Linear(in_dim, output_dim))

        # 使用 nn.Sequential 将所有层组合
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# --------------------------------------------------------
# 边 MLP: 两个节点 + 边特征拼接
# --------------------------------------------------------
class MLPe(nn.Module):
    def __init__(self,
                 edge_input_dim: int = 4,
                 node_input_dim: int = 15,
                 hidden_dim: list = [128, 128],
                 output_dim: int = 18,
                 dropout_rate: float = 0.2,
                 activation_fn=nn.ELU):
        """
        初始化处理边的MLPe
        :param edge_input_dim: 输入边特征的维度
        :param node_input_dim: 输入节点特征的维度
        :param hidden_dim: 隐藏层维度
        :param output_dim: 输出维度
        :param dropout_rate: dropout率 (防止过拟合)
        :param activation_fn: 激活函数
        """
        super().__init__()
        self.mlp_e = MLP(input_dim=2 * node_input_dim + edge_input_dim,
                         hidden_dims=hidden_dim,
                         output_dim=output_dim,
                         dropout_rate=dropout_rate,
                         activation_fn=activation_fn)

    def forward(self, src, dst, edge_attr):
        # 按论文方法拼接输入特征
        out = torch.cat([src, src - dst, edge_attr], dim=-1)
        return self.mlp_e(out)


# --------------------------------------------------------
# 节点 MLP: 节点特征 + 聚合消息
# --------------------------------------------------------
class MLPv(nn.Module):
    def __init__(self,
                 edge_input_dim: int = 4,
                 node_input_dim: int = 15,
                 hidden_dim: list = [128, 128],
                 output_dim: int = 18,
                 dropout_rate: float = 0.2,
                 activation_fn=nn.ELU):
        """
        初始化处理节点的MLPv
        :param edge_input_dim: 输入边特征的维度
        :param node_input_dim: 输入节点特征的维度
        :param hidden_dim: 隐藏层维度
        :param output_dim: 输出维度
        :param dropout_rate: dropout率 (防止过拟合)
        :param activation_fn: 激活函数
        """
        super().__init__()
        self.mlp_v = MLP(input_dim=node_input_dim + edge_input_dim,
                         hidden_dims=hidden_dim,
                         output_dim=output_dim,
                         dropout_rate=dropout_rate,
                         activation_fn=activation_fn)

    def forward(self, node_attr, agg_msg):
        # 按论文方法拼接输入特征
        out = torch.cat([node_attr, agg_msg], dim=-1)
        return self.mlp_v(out)


# --------------------------------------------------------
# Processor Layer: 单层 GN Block
# --------------------------------------------------------
class ProcessorLayer(MessagePassing):
    def __init__(self,
                 edge_input_dim: int = 4,
                 node_input_dim: int = 15,
                 edge_hidden_dim: list = [128, 128],
                 node_hidden_dim: list = [128, 128],
                 edge_output_dim: int = 4,
                 dropout_rate: float = 0.2,
                 activation_fn=nn.ELU,
                 num_groups: int = 2,
                 aggr: str = 'add',
                 use_residual: bool = True):
        """
        初始化ProcessorLayer (包含一个MLPe和MLPv)
        :param edge_input_dim: 输入边特征的维度
        :param node_input_dim: 输入节点特征的维度
        :param edge_hidden_dim: MLPe隐藏层维度
        :param node_hidden_dim: MLPv隐藏层维度
        :param edge_output_dim: 输出边特征的维度
        :param dropout_rate: dropout率 (防止过拟合)
        :param activation_fn: 激活函数
        :param num_groups: 用于group_norm
        :param aggr: 聚合方式
        :param use_residual: 是否使用残差连接
        """
        super().__init__(aggr=aggr)  # 聚合方式
        self.mlp_e = MLPe(edge_input_dim=edge_input_dim,
                          node_input_dim=node_input_dim,
                          hidden_dim=edge_hidden_dim,
                          output_dim=edge_output_dim,
                          dropout_rate=dropout_rate,
                          activation_fn=activation_fn)

        self.mlp_v = MLPv(edge_input_dim=edge_output_dim,
                          node_input_dim=node_input_dim,
                          hidden_dim=node_hidden_dim,
                          output_dim=node_input_dim,
                          dropout_rate=dropout_rate,
                          activation_fn=activation_fn)

        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=node_input_dim)

        self.use_residual = use_residual

    def forward(self, x, edge_attr, edge_index):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.mlp_e(x_j, x_i, edge_attr)

    def update(self, aggr_out, x):
        out = self.mlp_v(x, aggr_out)           # [N, C]
        out = out.unsqueeze(0)                  # [1, N, C]
        out = out.transpose(1, 2)               # [1, C, N]
        out = self.norm(out)                    # [1, C, N]
        out = out.transpose(1, 2).squeeze(0)    # [N, C]

        if self.use_residual:
            return x + out
        else:
            return out


# --------------------------------------------------------
# SubsurfaceGNN: 完整 GN Block
# --------------------------------------------------------
class SubsurfaceGNN(nn.Module):
    def __init__(self,
                 node_input_dim: int = 15,
                 edge_input_dim: int = 4,
                 encoder_hidden_dim: list = [128, 128],
                 node_latent_dim: int = 15,
                 edge_latent_dim: int = 128,
                 edge_hidden_dim: list = [128, 128],
                 node_hidden_dim: list = [128, 128],
                 processor_layers: int = 2,
                 decoder_hidden_dim: list = [128, 128],
                 prod_output_dim: int = 2,
                 state_output_dim: int = 2,
                 num_groups: int = 2,
                 dropout_rate_encoder: float = 0.2,
                 dropout_rate_processor: float = 0.2,
                 dropout_rate_decoder: float = 0.2,
                 activation_fn=nn.ELU,
                 aggr: str = 'add',
                 use_residual: bool = True):
        """
        初始化SGNN (包含encoder-processor-decoder)
        :param node_input_dim: 输入节点特征的维度
        :param edge_input_dim: 输入边特征的维度
        :param encoder_hidden_dim: 编码器隐藏层维度
        :param node_latent_dim: 节点latent维度
        :param edge_latent_dim: 边latent维度
        :param edge_hidden_dim: MLPe隐藏层维度
        :param node_hidden_dim: MLPv隐藏层维度
        :param processor_layers: processor层数
        :param decoder_hidden_dim: 解码器隐藏层维度
        :param prod_output_dim: 产量头输出维度（t+1 产水、t+1 产油）
        :param state_output_dim: 状态头输出维度（t+1压力、t+1水饱和度）
        :param num_groups: 用于group_norm
        :param dropout_rate_encoder: encoder的dropout率 (防止过拟合)
        :param dropout_rate_processor: processor的dropout率 (防止过拟合)
        :param dropout_rate_decoder: decoder的dropout率 (防止过拟合)
        :param activation_fn: 激活函数
        :param aggr: 聚合方式
        """
        super().__init__()

        # 节点特征编码器：输入 → latent
        self.encoder = MLP(input_dim=node_input_dim,
                           hidden_dims=encoder_hidden_dim,
                           output_dim=node_latent_dim,
                           dropout_rate=dropout_rate_encoder,
                           activation_fn=activation_fn)

        # 多层 Processor 层
        self.processor = nn.ModuleList([
            ProcessorLayer(edge_input_dim=edge_input_dim,
                           node_input_dim=node_latent_dim,
                           edge_hidden_dim=edge_hidden_dim,
                           node_hidden_dim=node_hidden_dim,
                           edge_output_dim=edge_latent_dim,
                           dropout_rate=dropout_rate_processor,
                           activation_fn=activation_fn,
                           num_groups=num_groups,
                           aggr=aggr,
                           use_residual=use_residual)
            for _ in range(processor_layers)
        ])

        self.decoder_prod = MLP(input_dim=node_latent_dim,
                                hidden_dims=decoder_hidden_dim,
                                output_dim=prod_output_dim,
                                dropout_rate=dropout_rate_decoder,
                                activation_fn=activation_fn)
        self.decoder_state = MLP(input_dim=node_latent_dim,
                                 hidden_dims=decoder_hidden_dim,
                                 output_dim=state_output_dim,
                                 dropout_rate=dropout_rate_decoder,
                                 activation_fn=activation_fn)

    def forward(self, x, edge_attr, edge_index, prod_well_mask=None):
        x = self.encoder(x)
        for layer in self.processor:
            x = layer(x, edge_attr, edge_index)
        pred_prod = self.decoder_prod(x)
        pred_state = self.decoder_state(x)
        if prod_well_mask is not None:
            mask = prod_well_mask.to(dtype=pred_prod.dtype).reshape(-1, 1)
            pred_prod = pred_prod * mask
        return pred_prod, pred_state
