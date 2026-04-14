"""
位置编码模块
- SpatialPositionalEncoding: 2D正弦空间位置编码 (固定)
- PhasePositionalEmbedding: 可学习的期相位置编码 (PPE)
- TaskTypeEmbedding: 可学习的任务类型编码 (TTE)
"""

import torch
import torch.nn as nn
import math


class SpatialPositionalEncoding(nn.Module):
    """
    2D正弦空间位置编码 (固定，不可学习)
    
    为每个空间位置(x, y)生成固定的位置编码向量
    编码维度的一半用于x坐标，一半用于y坐标
    """
    
    def __init__(self, embed_dim, height, width, temperature=10000.0):
        """
        Args:
            embed_dim: 编码维度 (必须是偶数)
            height: 特征图高度
            width: 特征图宽度
            temperature: 温度参数，控制频率范围
        """
        super().__init__()
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D sinusoidal encoding"
        
        self.embed_dim = embed_dim
        self.height = height
        self.width = width
        
        # 生成位置编码并注册为buffer (不参与梯度计算)
        pe = self._make_positional_encoding(embed_dim, height, width, temperature)
        self.register_buffer('pe', pe)  # (1, HW, C)
    
    def _make_positional_encoding(self, embed_dim, height, width, temperature):
        """生成2D正弦位置编码"""
        # 每个维度使用embed_dim/4的频率
        dim_t = embed_dim // 4
        
        # 频率因子
        omega = torch.arange(dim_t, dtype=torch.float32)
        omega = 1.0 / (temperature ** (omega / dim_t))  # (dim_t,)
        
        # 生成坐标网格
        y_pos = torch.arange(height, dtype=torch.float32)  # (H,)
        x_pos = torch.arange(width, dtype=torch.float32)   # (W,)
        
        # 计算位置编码
        # y方向编码
        y_enc = y_pos.unsqueeze(1) * omega.unsqueeze(0)  # (H, dim_t)
        y_enc = torch.cat([y_enc.sin(), y_enc.cos()], dim=1)  # (H, dim_t*2)
        y_enc = y_enc.unsqueeze(1).repeat(1, width, 1)  # (H, W, dim_t*2)
        
        # x方向编码
        x_enc = x_pos.unsqueeze(1) * omega.unsqueeze(0)  # (W, dim_t)
        x_enc = torch.cat([x_enc.sin(), x_enc.cos()], dim=1)  # (W, dim_t*2)
        x_enc = x_enc.unsqueeze(0).repeat(height, 1, 1)  # (H, W, dim_t*2)
        
        # 拼接x和y编码
        pe = torch.cat([y_enc, x_enc], dim=2)  # (H, W, embed_dim)
        pe = pe.reshape(height * width, embed_dim)  # (HW, embed_dim)
        pe = pe.unsqueeze(0)  # (1, HW, embed_dim)
        
        return pe
    
    def forward(self, x):
        """
        Args:
            x: (B, N, HW, C) 或 (B, HW, C)
        Returns:
            x + pe: 添加空间位置编码后的特征
        """
        if x.dim() == 4:
            # (B, N, HW, C) - 多期相情况
            return x + self.pe.unsqueeze(1)  # (1, 1, HW, C) broadcast
        else:
            # (B, HW, C) - 单序列情况
            return x + self.pe  # (1, HW, C) broadcast


class PhasePositionalEmbedding(nn.Module):
    """
    可学习的期相位置编码 (Phase Positional Embedding, PPE)
    
    为4个期相(SP, AP, VP, DP)各自学习一个编码向量
    根据物理扫描时间区分不同期相:
    - SP: 0s (平扫)
    - AP: ~35s (动脉期)
    - VP: ~65s (门脉期)  
    - DP: ~180s (延迟期)
    """
    
    def __init__(self, embed_dim, num_phases=4):
        """
        Args:
            embed_dim: 编码维度
            num_phases: 期相数量 (默认4: SP, AP, VP, DP)
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_phases = num_phases
        
        # 可学习的期相编码 (4, C)
        self.phase_embeddings = nn.Parameter(torch.zeros(num_phases, embed_dim))
        
        # 初始化
        nn.init.normal_(self.phase_embeddings, std=0.02)
    
    def forward(self, phase_indices):
        """
        Args:
            phase_indices: 期相索引列表，如 [0, 2] 表示 [SP, VP]
                          0=SP, 1=AP, 2=VP, 3=DP
        Returns:
            phase_emb: (len(phase_indices), C) 对应的期相编码
        """
        # 获取指定期相的编码
        indices = torch.tensor(phase_indices, device=self.phase_embeddings.device)
        return self.phase_embeddings[indices]  # (N, C)


class TaskTypeEmbedding(nn.Module):
    """
    可学习的任务类型编码 (Task Type Embedding, TTE)
    
    为两种查询任务学习不同的编码:
    - Dynamic (动力学): 提取血流灌注信息
    - Anatomical (解剖): 提取静态几何结构
    """
    
    def __init__(self, embed_dim):
        """
        Args:
            embed_dim: 编码维度
        """
        super().__init__()
        self.embed_dim = embed_dim
        
        # 可学习的任务类型编码
        self.dyn_embedding = nn.Parameter(torch.zeros(1, embed_dim))   # 动力学任务
        self.ana_embedding = nn.Parameter(torch.zeros(1, embed_dim))   # 解剖任务
        
        # 初始化
        nn.init.normal_(self.dyn_embedding, std=0.02)
        nn.init.normal_(self.ana_embedding, std=0.02)
    
    def get_dyn_embedding(self):
        """获取动力学任务编码"""
        return self.dyn_embedding  # (1, C)
    
    def get_ana_embedding(self):
        """获取解剖任务编码"""
        return self.ana_embedding  # (1, C)
