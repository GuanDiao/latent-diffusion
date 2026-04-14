"""
SPADE (Spatially-Adaptive Normalization) 模块

用于将解剖特征F_ana注入到U-Net的去噪过程中
实现逐像素的空间调制，确保生成结果遵循解剖结构约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SPADE(nn.Module):
    """
    Spatially-Adaptive Normalization (SPADE)
    
    公式: h_out = γ(F_ana) * normalize(h_in) + β(F_ana)
    
    其中 γ 和 β 是从条件特征 F_ana 学习的逐像素仿射参数
    """
    
    def __init__(self, norm_channels, cond_channels, hidden_channels=128):
        """
        Args:
            norm_channels: 被归一化特征的通道数 (U-Net中间层通道数)
            cond_channels: 条件特征的通道数 (F_ana的通道数)
            hidden_channels: 隐藏层通道数
        """
        super().__init__()
        
        self.norm = nn.GroupNorm(32, norm_channels, affine=False)
        
        # 从条件特征学习仿射参数
        self.shared_conv = nn.Sequential(
            nn.Conv2d(cond_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # γ (scale) 分支
        self.gamma_conv = nn.Conv2d(hidden_channels, norm_channels, kernel_size=3, padding=1)
        
        # β (bias) 分支  
        self.beta_conv = nn.Conv2d(hidden_channels, norm_channels, kernel_size=3, padding=1)
        
        self._init_weights()
    
    def _init_weights(self):
        # γ初始化为恒等映射: weight=0使得输出不依赖输入特征, bias=1使gamma恒为1
        # β初始化为零映射: weight=0, bias=0使beta恒为0
        # 这样初始时 SPADE 退化为标准 GroupNorm: h_out = 1 * norm(h) + 0
        nn.init.zeros_(self.gamma_conv.weight.data)
        nn.init.ones_(self.gamma_conv.bias.data)
        nn.init.zeros_(self.beta_conv.weight.data)
        nn.init.zeros_(self.beta_conv.bias.data)
    
    def forward(self, h_in, F_ana):
        """
        Args:
            h_in: (B, C, H', W') U-Net中间层特征
            F_ana: (B, C_cond, H, W) 解剖条件特征
        
        Returns:
            h_out: (B, C, H', W') 调制后的特征
        """
        # 将条件特征插值到与h_in相同的空间尺寸
        if F_ana.shape[-2:] != h_in.shape[-2:]:
            F_ana = F.interpolate(F_ana, size=h_in.shape[-2:], mode='bilinear', align_corners=False)
        
        # 计算仿射参数
        shared_feat = self.shared_conv(F_ana)
        gamma = self.gamma_conv(shared_feat)  # (B, C, H', W')
        beta = self.beta_conv(shared_feat)    # (B, C, H', W')
        
        # 归一化并调制
        h_norm = self.norm(h_in)
        h_out = gamma * h_norm + beta
        
        return h_out


class SPADEResBlock(nn.Module):
    """
    带SPADE的残差块
    
    替代U-Net中的标准ResBlock，加入解剖条件调制
    """
    
    def __init__(self, in_channels, out_channels, cond_channels, hidden_channels=128, dropout=0.0):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            cond_channels: 条件特征通道数
            hidden_channels: SPADE隐藏层通道数
            dropout: Dropout率
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # SPADE归一化层
        self.spade1 = SPADE(in_channels, cond_channels, hidden_channels)
        self.spade2 = SPADE(out_channels, cond_channels, hidden_channels)
        
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        # 激活函数
        self.act = nn.SiLU(inplace=True)
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # 跳跃连接
        if in_channels != out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_conv = nn.Identity()
    
    def forward(self, x, F_ana):
        """
        Args:
            x: (B, C_in, H, W) 输入特征
            F_ana: (B, C_cond, H_cond, W_cond) 解剖条件特征
        
        Returns:
            out: (B, C_out, H, W) 输出特征
        """
        # 主路径
        h = self.spade1(x, F_ana)
        h = self.act(h)
        h = self.conv1(h)
        
        h = self.spade2(h, F_ana)
        h = self.act(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        # 跳跃连接
        skip = self.skip_conv(x)
        
        return h + skip


class SPADEModulatedBlock(nn.Module):
    """
    SPADE调制模块 (残差式)

    插入到现有U-Net ResBlock之后，以残差方式添加SPADE调制
    输出 = 原始特征 + SPADE调制量，保留ResBlock输出的幅度信息
    """

    def __init__(self, channels, cond_channels, hidden_channels=128):
        """
        Args:
            channels: 特征通道数
            cond_channels: 条件特征通道数
            hidden_channels: SPADE隐藏层通道数
        """
        super().__init__()

        self.spade = SPADE(channels, cond_channels, hidden_channels)

    def forward(self, h, F_ana):
        """
        Args:
            h: (B, C, H, W) 输入特征 (来自ResBlock的输出)
            F_ana: (B, C_cond, H_cond, W_cond) 解剖条件特征

        Returns:
            h_modulated: (B, C, H, W) SPADE调制后的特征
        """
        # 将条件特征插值到与h相同的空间尺寸
        if F_ana.shape[-2:] != h.shape[-2:]:
            F_ana = F.interpolate(F_ana, size=h.shape[-2:], mode='bilinear', align_corners=False)

        # 计算仿射参数
        shared_feat = self.spade.shared_conv(F_ana)
        gamma = self.spade.gamma_conv(shared_feat)  # (B, C, H', W')
        beta = self.spade.beta_conv(shared_feat)     # (B, C, H', W')

        # 只计算一次 GroupNorm
        h_norm = self.spade.norm(h)

        # 残差方式: h + (gamma * norm(h) + beta) - norm(h)
        #         = h + (gamma - 1) * norm(h) + beta
        # 当 gamma=1, beta=0 时退化为恒等映射
        return h + (gamma - 1) * h_norm + beta
