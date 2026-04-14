"""
解码器模块
- HemodynamicDecoder: 动力学解码器，输出(A, α, β)参数图
- AnatomicalDecoder: 解剖解码器，输出SP重构图像
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HemodynamicDecoder(nn.Module):
    """
    动力学解码器 (带上采样)

    将动力学潜在特征 F_dyn (32x32) 解码为双指数模型参数图 (256x256)
    输出: Θ = (A, α, β) ∈ R^(3×H×W)

    双指数模型: C(t) = A * (exp(-α*t) - exp(-β*t))
    - A: 幅度 (峰值强度)
    - α: 慢衰减率 (流出速率)
    - β: 快衰减率 (流入速率)
    """

    def __init__(self, in_channels, hidden_channels=64, out_channels=3, output_size=256):
        """
        Args:
            in_channels: 输入通道数 (F_dyn的通道数)
            hidden_channels: 隐藏层通道数
            out_channels: 输出通道数 (默认3: A, α, β)
            output_size: 输出尺寸 (默认256，与原始图像相同)
        """
        super().__init__()

        self.output_size = output_size

        # 输入归一化层 - 稳定输入特征
        self.input_norm = nn.GroupNorm(num_groups=1, num_channels=in_channels)

        # 上采样解码器: 32x32 -> 64x64 -> 128x128 -> 256x256
        self.decoder = nn.Sequential(
            # 32x32 -> 64x64
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 64x64 -> 128x128
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 128x128 -> 256x256
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 输出层 256x256
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 对最后一层使用 xavier 初始化（更适合 Sigmoid 输出）
        last_conv = list(self.decoder.modules())[-1]
        if isinstance(last_conv, nn.Conv2d):
            nn.init.xavier_normal_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)

    def forward(self, F_dyn):
        """
        Args:
            F_dyn: (B, C, 32, 32) 动力学潜在特征

        Returns:
            hemo_params: (B, 3, 256, 256) 归一化的动力学参数图 [A, α, β]
                         所有通道均归一化到 [0, 1] 范围
                         对应的物理值范围: A∈[0,500], α∈[0,0.5], β∈[0,0.5]

        参考 hemodynamics_prediction 中的归一化方式:
            param_ranges = [(0, 500), (0, 0.5), (0, 0.5)]
            normalized = (raw - min) / (max - min)
        """
        # 输入归一化
        x = self.input_norm(F_dyn)
        # 解码
        hemo_params = self.decoder(x)

        # 确保输出尺寸正确
        if hemo_params.shape[-1] != self.output_size:
            hemo_params = F.interpolate(hemo_params, size=(self.output_size, self.output_size),
                                        mode='bilinear', align_corners=False)

        # 使用 sigmoid 将输出归一化到 [0, 1]
        # 与 hemodynamics_prediction 保持一致的归一化范围:
        #   A:     [0, 500] -> [0, 1]
        #   alpha: [0, 0.5] -> [0, 1]
        #   beta:  [0, 0.5] -> [0, 1]
        hemo_params = torch.sigmoid(hemo_params)

        return hemo_params


class AnatomicalDecoder(nn.Module):
    """
    解剖解码器 (带上采样)

    将潜在空间的解剖特征 F_ana (32x32) 直接解码为像素空间的SP图像 (256x256)
    """

    def __init__(self, in_channels, hidden_channels=64, output_size=256):
        """
        Args:
            in_channels: 输入通道数 (F_ana的通道数)
            hidden_channels: 隐藏层通道数
            output_size: 输出图像尺寸
        """
        super().__init__()

        self.output_size = output_size

        # 输入归一化层 - 稳定输入特征
        self.input_norm = nn.GroupNorm(num_groups=1, num_channels=in_channels)

        # 逐步上采样: 32 -> 64 -> 128 -> 256
        self.decoder = nn.Sequential(
            # 32x32 -> 64x64
            nn.Conv2d(in_channels, hidden_channels * 4, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels * 4),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 64x64 -> 128x128
            nn.Conv2d(hidden_channels * 4, hidden_channels * 2, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels * 2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 128x128 -> 256x256
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 输出层 - 使用 BatchNorm 稳定输出再接 Tanh
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )

        # 单独的输出激活
        self.output_act = nn.Tanh()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 对最后一层使用 xavier 初始化（更适合 Tanh）
        last_conv = list(self.decoder.modules())[-1]
        if isinstance(last_conv, nn.Conv2d):
            nn.init.xavier_normal_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)

    def forward(self, F_ana):
        """
        Args:
            F_ana: (B, C, H, W) 解剖潜在特征，如(B, 4, 32, 32)

        Returns:
            I_sp_recon: (B, 1, 256, 256) SP图像重构
        """
        # 输入归一化
        x = self.input_norm(F_ana)
        # 解码
        x = self.decoder(x)
        # 输出激活
        x = self.output_act(x)
        return x
