"""
Query-Driven Transformer 特征解耦模块

核心功能:
1. 将多期相潜在特征序列化
2. 通过密集查询(Dense Query) + Cross-Attention 机制提取解耦特征
3. 频域感知特征校准
4. 输出解剖特征F_ana和动力学特征F_dyn

优化设计:
  原始方案: 将 [Q_dyn, Q_ana, X_in] 拼接后做全局Self-Attention
            序列长度 L = 2*HW + N*HW, 复杂度 O(L^2)
            当 H=W=32, N=2 时, L=4096, 注意力矩阵 4096^2 ≈ 16.7M

  优化方案: 解耦为 "输入编码 → 交叉注意力提取 → 查询自注意力" 三阶段
            - 阶段1: 输入编码层, 仅对 X_in (N*HW) 做 Self-Attention
            - 阶段2: 解耦层, Q (2*HW) 做 Cross-Attention 从 X_in 提取 + Self-Attention 交互
            最大序列长度 max(N*HW, 2*HW), 复杂度显著降低
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .positional_encoding import SpatialPositionalEncoding, PhasePositionalEmbedding, TaskTypeEmbedding
from .frequency_calibration import FrequencyAwareCalibration


class SelfAttentionLayer(nn.Module):
    """
    标准Transformer Self-Attention 层
    Pre-Norm: LayerNorm → Multi-Head Self-Attention → Residual → LayerNorm → FFN → Residual
    """

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        Args:
            x: (B, L, C)
        Returns:
            x: (B, L, C)
        """
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttentionLayer(nn.Module):
    """
    Cross-Attention 层
    Pre-Norm: LayerNorm → Multi-Head Cross-Attention(Q=query, KV=context) → Residual → LayerNorm → FFN → Residual
    """

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query, context):
        """
        Args:
            query:   (B, L_q, C)  — 查询序列 (Q_dyn / Q_ana)
            context: (B, L_kv, C) — 键值序列 (X_in 编码后)
        Returns:
            query: (B, L_q, C)
        """
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(context)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        query = query + attn_out
        query = query + self.mlp(self.norm2(query))
        return query


class DecouplingBlock(nn.Module):
    """
    解耦块: Cross-Attention + Self-Attention

    1. Query 通过 Cross-Attention 从输入特征 X_in 中提取信息
       序列长度: Q=(2*HW), KV=(N*HW) → 注意力矩阵 (2*HW) × (N*HW)
    2. Query 之间通过 Self-Attention 进行交互 (dyn ↔ ana 信息交换)
       序列长度: 2*HW → 注意力矩阵 (2*HW)^2
    """

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.cross_attn_layer = CrossAttentionLayer(embed_dim, num_heads, mlp_ratio, dropout)
        self.self_attn_layer = SelfAttentionLayer(embed_dim, num_heads, mlp_ratio, dropout)

    def forward(self, queries, context):
        """
        Args:
            queries: (B, 2*HW, C) — [Q_dyn, Q_ana] 拼接
            context: (B, N*HW, C) — 编码后的输入特征
        Returns:
            queries: (B, 2*HW, C)
        """
        # 1. Cross-Attention: Query 从 X_in 提取信息
        queries = self.cross_attn_layer(queries, context)
        # 2. Self-Attention: Query 之间交互 (动力学 ↔ 解剖)
        queries = self.self_attn_layer(queries)
        return queries


class FeatureDecouplingTransformer(nn.Module):
    """
    基于查询驱动的特征解耦Transformer (Cross-Attention 优化版)

    架构:
        阶段1 — 输入编码 (num_encoder_layers 层 Self-Attention):
            对 X_in ∈ R^{B × (N·HW) × C} 做 Self-Attention
            让多期相输入特征充分融合, 序列长度仅为 N·HW

        阶段2 — 查询解耦 (num_decoder_layers 层 DecouplingBlock):
            Q = [Q_dyn, Q_ana] ∈ R^{B × 2HW × C}
            每层:
              - Cross-Attention(Q, X_in): Q 从编码后的输入中提取信息
              - Self-Attention(Q): Q_dyn 和 Q_ana 之间信息交互

    复杂度分析 (H=W=32, HW=1024, N=2):
        原始全局Self-Attention: O((2HW + N·HW)^2) = O(4096^2) ≈ 16.7M
        优化后:
          编码器: O((N·HW)^2) = O(2048^2) ≈ 4.2M
          解耦器每层: O(2HW × N·HW) + O((2HW)^2) = O(2048×2048) + O(2048^2) ≈ 8.4M
          总计显著低于原始方案, 且语义更清晰

    输入:
        - z_list: 潜在特征列表 [z_sp, z_phase1, ...], 各为 (B, C, H, W)
        - phase_indices: 期相索引列表 [0, 1, ...] (0=SP, 1=AP, 2=VP, 3=DP)

    输出:
        - F_dyn: (B, C, H, W) 动力学特征图
        - F_ana: (B, C, H, W) 解剖结构特征图
    """

    def __init__(
        self,
        in_channels,
        embed_dim,
        num_heads=8,
        num_encoder_layers=2,
        num_decoder_layers=4,
        # 兼容旧配置: 如果传入 num_layers 则自动拆分
        num_layers=None,
        mlp_ratio=4.0,
        dropout=0.0,
        latent_height=32,
        latent_width=32,
        num_phases=4,
        use_freq_calibration=True,
        use_ana_content_init=False,
        use_dyn_content_init=False,
    ):
        """
        Args:
            in_channels: 输入潜在特征的通道数 (VAE latent channels)
            embed_dim: Transformer嵌入维度
            num_heads: 注意力头数
            num_encoder_layers: 输入编码器层数 (Self-Attention on X_in)
            num_decoder_layers: 查询解耦器层数 (Cross-Attn + Self-Attn on Q)
            num_layers: [兼容] 如果指定, 自动拆分为 encoder=num_layers//3, decoder=num_layers-encoder
            mlp_ratio: FFN隐藏层倍数
            dropout: Dropout率
            latent_height: 潜在空间高度
            latent_width: 潜在空间宽度
            num_phases: 期相数量
            use_freq_calibration: 是否启用频域感知特征校准
            use_ana_content_init: 是否启用解剖查询内容初始化 (CAQI-Ana: Q_ana += proj(z_SP))
            use_dyn_content_init: 是否启用动力学查询内容初始化 (CAQI-Dyn: Q_dyn += proj(z_diff))
        """
        super().__init__()

        # 兼容旧配置: num_layers -> 自动拆分
        if num_layers is not None:
            num_encoder_layers = max(1, num_layers // 3)
            num_decoder_layers = num_layers - num_encoder_layers

        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.latent_height = latent_height
        self.latent_width = latent_width
        self.num_spatial_tokens = latent_height * latent_width  # HW
        self.use_freq_calibration = use_freq_calibration

        # 1. 输入投影: 将VAE潜在通道映射到Transformer嵌入维度
        self.input_proj = nn.Linear(in_channels, embed_dim)

        # 2. 位置编码
        # 2.1 固定的2D空间位置编码
        self.spatial_pe = SpatialPositionalEncoding(embed_dim, latent_height, latent_width)
        # 2.2 可学习的期相位置编码
        self.phase_pe = PhasePositionalEmbedding(embed_dim, num_phases)
        # 2.3 可学习的任务类型编码
        self.task_te = TaskTypeEmbedding(embed_dim)

        # 3. 可学习的密集查询 (Dense Query), 各为 (1, HW, embed_dim)
        self.query_dyn = nn.Parameter(torch.zeros(1, self.num_spatial_tokens, embed_dim))
        self.query_ana = nn.Parameter(torch.zeros(1, self.num_spatial_tokens, embed_dim))
        nn.init.normal_(self.query_dyn, std=0.02)
        nn.init.normal_(self.query_ana, std=0.02)

        # 4. 输入编码器: 对 X_in 做 Self-Attention (序列长度 N*HW)
        self.encoder_layers = nn.ModuleList([
            SelfAttentionLayer(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_encoder_layers)
        ])

        # 5. 查询解耦器: Cross-Attn(Q, X_in) + Self-Attn(Q) (序列长度 2*HW)
        self.decoder_layers = nn.ModuleList([
            DecouplingBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_decoder_layers)
        ])

        # 6. 输出层归一化
        self.norm_out = nn.LayerNorm(embed_dim)

        # 7. 输出投影: 动力学和解剖各自独立的投影层
        #    防止两个分支共享输出空间导致信息泄露
        self.output_proj_dyn = nn.Linear(embed_dim, in_channels)
        self.output_proj_ana = nn.Linear(embed_dim, in_channels)

        # 8. 频域感知特征校准模块
        if use_freq_calibration:
            self.freq_calibration = FrequencyAwareCalibration(
                channels=in_channels,
                height=latent_height,
                width=latent_width,
            )
        else:
            self.freq_calibration = None

        # 9. CAQI: 内容感知查询初始化 (Content-Aware Query Initialization)
        #    利用物理先验: SP=解剖结构, enhanced-SP=造影增强信号
        #    零初始化保证训练初期退化为原始行为
        self.use_ana_content_init = use_ana_content_init
        self.use_dyn_content_init = use_dyn_content_init

        if use_ana_content_init:
            self.ana_init_proj = nn.Linear(in_channels, embed_dim)
            nn.init.zeros_(self.ana_init_proj.weight)
            nn.init.zeros_(self.ana_init_proj.bias)

        if use_dyn_content_init:
            self.dyn_init_proj = nn.Linear(in_channels, embed_dim)
            nn.init.zeros_(self.dyn_init_proj.weight)
            nn.init.zeros_(self.dyn_init_proj.bias)

    def forward(self, z_list, phase_indices):
        """
        Args:
            z_list: list of (B, C, H, W) - 潜在特征列表 [z_sp, z_phase1, ...]
            phase_indices: list of int - 期相索引 [0, 1, ...]
                          0=SP, 1=AP, 2=VP, 3=DP

        Returns:
            F_dyn: (B, C, H, W) - 动力学特征图
            F_ana: (B, C, H, W) - 解剖结构特征图
        """
        B = z_list[0].shape[0]
        N = len(z_list)  # 输入期相数量
        device = z_list[0].device

        # ========== 1. 处理输入图像特征 ==========
        # 1.1 Flatten: (B, C, H, W) -> (B, HW, C) 并投影
        x_list = []
        for z in z_list:
            z_flat = rearrange(z, 'b c h w -> b (h w) c')  # (B, HW, C)
            x_list.append(self.input_proj(z_flat))  # (B, HW, embed_dim)

        # 1.2 添加空间位置编码 + 期相位置编码
        phase_embs = self.phase_pe(phase_indices)  # (N, embed_dim)
        for i, (x, phase_idx) in enumerate(zip(x_list, phase_indices)):
            x = self.spatial_pe(x)  # + 空间PE
            phase_emb = phase_embs[i:i+1]  # (1, embed_dim)
            x = x + phase_emb.unsqueeze(0)  # + 期相PE
            x_list[i] = x

        # 1.3 拼接所有期相: (B, N*HW, embed_dim)
        X_in = torch.cat(x_list, dim=1)

        # ========== 2. 阶段1: 输入编码 (Self-Attention on X_in) ==========
        # 序列长度: N*HW (远小于原来的 2*HW + N*HW)
        for layer in self.encoder_layers:
            X_in = layer(X_in)

        # ========== 3. 构建密集查询 ==========
        Q_dyn = self.query_dyn.expand(B, -1, -1)  # (B, HW, embed_dim)
        Q_ana = self.query_ana.expand(B, -1, -1)  # (B, HW, embed_dim)

        # CAQI: 内容感知查询初始化
        # 利用物理先验为查询提供内容相关的起点, 降低Cross-Attention的学习难度
        if self.use_ana_content_init:
            # z_list[0] 始终是 SP (random_select_phases 保证 phase_indices[0]==0)
            # SP = 纯解剖结构 (无造影剂), 是 F_ana 的天然初始估计
            z_sp_flat = rearrange(z_list[0], 'b c h w -> b (h w) c')  # (B, HW, C_in)
            Q_ana = Q_ana + self.ana_init_proj(z_sp_flat)              # (B, HW, embed_dim)

        if self.use_dyn_content_init:
            # 增强期相与SP的差值 = 造影增强信号, 是 F_dyn 的天然初始估计
            z_sp = z_list[0]
            z_diffs = [z_list[i] - z_sp for i in range(1, len(z_list))]
            z_diff = torch.stack(z_diffs, dim=0).mean(dim=0)           # (B, C, H, W)
            z_diff_flat = rearrange(z_diff, 'b c h w -> b (h w) c')   # (B, HW, C_in)
            Q_dyn = Q_dyn + self.dyn_init_proj(z_diff_flat)            # (B, HW, embed_dim)

        # 添加空间位置编码 + 任务类型编码
        Q_dyn = self.spatial_pe(Q_dyn) + self.task_te.get_dyn_embedding().unsqueeze(0)
        Q_ana = self.spatial_pe(Q_ana) + self.task_te.get_ana_embedding().unsqueeze(0)

        # 拼接: (B, 2*HW, embed_dim)
        Q = torch.cat([Q_dyn, Q_ana], dim=1)

        # ========== 4. 阶段2: 查询解耦 (Cross-Attn + Self-Attn) ==========
        # 每层: Q 从 X_in 提取信息, 再在 Q 内部交互
        for layer in self.decoder_layers:
            Q = layer(Q, X_in)

        # 输出归一化
        Q = self.norm_out(Q)

        # ========== 5. 提取输出特征 ==========
        Q_dyn_out = Q[:, :self.num_spatial_tokens, :]  # (B, HW, embed_dim)
        Q_ana_out = Q[:, self.num_spatial_tokens:, :]   # (B, HW, embed_dim)

        # 使用独立投影层: 防止动力学与解剖共享输出空间
        F_dyn_flat = self.output_proj_dyn(Q_dyn_out)  # (B, HW, C)
        F_ana_flat = self.output_proj_ana(Q_ana_out)  # (B, HW, C)

        F_dyn = rearrange(F_dyn_flat, 'b (h w) c -> b c h w',
                          h=self.latent_height, w=self.latent_width)
        F_ana = rearrange(F_ana_flat, 'b (h w) c -> b c h w',
                          h=self.latent_height, w=self.latent_width)

        # ========== 6. 频域感知特征校准 ==========
        if self.freq_calibration is not None:
            F_dyn, F_ana = self.freq_calibration(F_dyn, F_ana)

        return F_dyn, F_ana
