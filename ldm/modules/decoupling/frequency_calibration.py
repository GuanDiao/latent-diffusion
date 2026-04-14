"""
频域感知特征校准模块 (Frequency-aware Feature Calibration)

核心思想:
- 动力学特征(F_dyn): 主要包含造影剂带来的强度变化，以低频信息为主
- 解剖特征(F_ana): 主要包含器官边界、纹理等结构信息，高频信息更重要

通过频域分离和自适应校准，增强特征解耦效果:
1. FFT将特征转换到频域
2. 学习频域注意力权重，分别强化/抑制不同频率分量
3. IFFT转换回空间域
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FrequencyAwareCalibration(nn.Module):
    """
    频域感知特征校准模块
    
    对解耦后的特征进行频域校准:
    - F_dyn: 强调低频分量（全局对比度变化）
    - F_ana: 强调高频分量（边缘、结构细节）
    """
    
    def __init__(self, channels, height, width, reduction=4):
        """
        Args:
            channels: 特征通道数
            height: 特征图高度
            width: 特征图宽度
            reduction: 通道压缩比例（用于生成频域权重）
        """
        super().__init__()

        self.channels = channels
        self.height = height
        self.width = width

        # 频域尺寸 (rfft2的输出宽度为 width//2 + 1)
        self.freq_height = height
        self.freq_width = width // 2 + 1

        # 通道注意力瓶颈宽度 (最小为 2，防止 channels // reduction < 2 时退化)
        bottleneck = max(channels // reduction, 2)

        # ========== 动力学特征的频域校准 (低频增强) ==========
        # 可学习的频域注意力权重
        self.dyn_freq_weight = nn.Parameter(
            torch.ones(1, channels, self.freq_height, self.freq_width)
        )

        # 通道注意力 (SE-like)
        self.dyn_channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, bottleneck, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck, channels, 1),
            nn.Sigmoid()
        )

        # ========== 解剖特征的频域校准 (高频增强) ==========
        self.ana_freq_weight = nn.Parameter(
            torch.ones(1, channels, self.freq_height, self.freq_width)
        )

        self.ana_channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, bottleneck, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck, channels, 1),
            nn.Sigmoid()
        )
        
        # ========== 初始化频域权重 ==========
        self._init_freq_weights()

        # 输出融合层 (零初始化，使模块初始时为恒等映射)
        self.dyn_out = nn.Conv2d(channels, channels, 1)
        self.ana_out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.dyn_out.weight)
        nn.init.zeros_(self.dyn_out.bias)
        nn.init.zeros_(self.ana_out.weight)
        nn.init.zeros_(self.ana_out.bias)
    
    def _init_freq_weights(self):
        """
        初始化频域权重，使其具有先验偏好:
        - 动力学: 低频权重大，高频权重小
        - 解剖: 高频权重大，低频权重小

        注意: forward 中使用 softplus 保证非负, 所以这里存储的是 softplus 的逆映射值,
              使得 softplus(stored_value) ≈ 目标权重
        """
        # 创建频率距离图 (到DC分量的归一化距离)
        freq_y = torch.arange(self.freq_height).float()
        freq_x = torch.arange(self.freq_width).float()

        # 映射到绝对频率索引 (rfft2 输出中 DC 在 [0,0])
        freq_y = torch.min(freq_y, self.freq_height - freq_y)

        # 计算到原点的归一化距离
        freq_yy, freq_xx = torch.meshgrid(freq_y, freq_x, indexing='ij')
        max_dist = math.sqrt((self.freq_height / 2) ** 2 + (self.freq_width - 1) ** 2)
        freq_dist = torch.sqrt(freq_yy ** 2 + freq_xx ** 2) / max_dist  # [0, 1]

        # 动力学权重: 低频大，高频小 (高斯衰减)
        # 目标: softplus(w) ≈ exp(-d^2 / 0.5), 用 softplus 逆函数: inv_sp(y) = log(exp(y) - 1)
        dyn_target = torch.exp(-freq_dist ** 2 / 0.5)
        dyn_weight = torch.log(torch.exp(dyn_target) - 1 + 1e-6)  # softplus^{-1}
        dyn_weight = dyn_weight.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        self.dyn_freq_weight.data = dyn_weight.expand(1, self.channels, -1, -1).clone()

        # 解剖权重: 高频大，低频保留基础
        # 目标: softplus(w) ≈ 0.3 + 0.7 * freq_dist
        ana_target = 0.3 + 0.7 * freq_dist
        ana_weight = torch.log(torch.exp(ana_target) - 1 + 1e-6)  # softplus^{-1}
        ana_weight = ana_weight.unsqueeze(0).unsqueeze(0)
        self.ana_freq_weight.data = ana_weight.expand(1, self.channels, -1, -1).clone()
    
    def forward(self, F_dyn, F_ana):
        """
        Args:
            F_dyn: (B, C, H, W) 动力学特征
            F_ana: (B, C, H, W) 解剖特征
        
        Returns:
            F_dyn_cal: (B, C, H, W) 校准后的动力学特征
            F_ana_cal: (B, C, H, W) 校准后的解剖特征
        """
        # ========== 动力学特征频域校准 ==========
        F_dyn_cal = self._frequency_calibrate(
            F_dyn, 
            self.dyn_freq_weight,
            self.dyn_channel_attn,
            self.dyn_out
        )
        
        # ========== 解剖特征频域校准 ==========
        F_ana_cal = self._frequency_calibrate(
            F_ana,
            self.ana_freq_weight,
            self.ana_channel_attn,
            self.ana_out
        )
        
        return F_dyn_cal, F_ana_cal
    
    def _frequency_calibrate(self, x, freq_weight, channel_attn, out_conv):
        """
        单个特征的频域校准

        Args:
            x: (B, C, H, W) 输入特征
            freq_weight: 频域注意力权重 (可学习参数)
            channel_attn: 通道注意力模块
            out_conv: 输出卷积层
        """
        B, C, H, W = x.shape

        # 1. FFT转换到频域
        x_freq = torch.fft.rfft2(x, norm='ortho')  # (B, C, H, W//2+1), complex

        # 2. 频域加权
        # 强制非负: 防止学习到负权重导致相位翻转 (频域注意力应为幅度缩放)
        # 强制 k1 对称: w[k1] = w[H-k1], 保证 rfft2/irfft2 滤波的一致性
        w = F.softplus(freq_weight)
        w = (w + w.flip(2)) / 2  # k1 方向对称化
        x_freq_weighted = x_freq * w

        # 3. IFFT转换回空间域
        x_spatial = torch.fft.irfft2(x_freq_weighted, s=(H, W), norm='ortho')  # (B, C, H, W)

        # 4. 通道注意力校准
        channel_weight = channel_attn(x_spatial)  # (B, C, 1, 1)
        x_calibrated = x_spatial * channel_weight

        # 5. 残差连接 + 输出投影
        out = out_conv(x_calibrated) + x

        return out


class AdaptiveFrequencyCalibration(nn.Module):
    """
    自适应频域校准模块 (可学习的频域分离)
    
    使用可学习的频域滤波器，自动学习最优的频率响应
    """
    
    def __init__(self, channels, height, width):
        """
        Args:
            channels: 特征通道数
            height: 特征图高度
            width: 特征图宽度
        """
        super().__init__()
        
        self.channels = channels
        self.height = height
        self.width = width
        self.freq_width = width // 2 + 1
        
        # 动力学滤波器 (复数)
        self.dyn_filter_real = nn.Parameter(torch.ones(1, channels, height, self.freq_width))
        self.dyn_filter_imag = nn.Parameter(torch.zeros(1, channels, height, self.freq_width))
        
        # 解剖滤波器 (复数)
        self.ana_filter_real = nn.Parameter(torch.ones(1, channels, height, self.freq_width))
        self.ana_filter_imag = nn.Parameter(torch.zeros(1, channels, height, self.freq_width))
        
        # 特征交互门控
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid()
        )
        
        # 初始化
        self._init_filters()
    
    def _init_filters(self):
        """初始化滤波器"""
        # 频率距离
        freq_y = torch.arange(self.height).float()
        freq_x = torch.arange(self.freq_width).float()
        freq_y = torch.min(freq_y, self.height - freq_y)
        freq_yy, freq_xx = torch.meshgrid(freq_y, freq_x, indexing='ij')
        max_dist = math.sqrt((self.height/2)**2 + (self.freq_width-1)**2)
        freq_dist = torch.sqrt(freq_yy**2 + freq_xx**2) / max_dist
        
        # 动力学: 低通
        low_pass = torch.exp(-freq_dist**2 / 0.5)
        self.dyn_filter_real.data = low_pass.unsqueeze(0).unsqueeze(0).expand(1, self.channels, -1, -1).clone()
        
        # 解剖: 全通 + 轻微高频增强
        all_pass = 0.8 + 0.2 * freq_dist
        self.ana_filter_real.data = all_pass.unsqueeze(0).unsqueeze(0).expand(1, self.channels, -1, -1).clone()
    
    def forward(self, F_dyn, F_ana):
        """
        Args:
            F_dyn: (B, C, H, W) 动力学特征
            F_ana: (B, C, H, W) 解剖特征
        
        Returns:
            F_dyn_cal: (B, C, H, W) 校准后的动力学特征
            F_ana_cal: (B, C, H, W) 校准后的解剖特征
        """
        B, C, H, W = F_dyn.shape
        
        # FFT
        F_dyn_freq = torch.fft.rfft2(F_dyn, norm='ortho')
        F_ana_freq = torch.fft.rfft2(F_ana, norm='ortho')
        
        # 构建复数滤波器
        dyn_filter = torch.complex(self.dyn_filter_real, self.dyn_filter_imag)
        ana_filter = torch.complex(self.ana_filter_real, self.ana_filter_imag)
        
        # 频域滤波
        F_dyn_filtered = F_dyn_freq * dyn_filter
        F_ana_filtered = F_ana_freq * ana_filter
        
        # IFFT
        F_dyn_cal = torch.fft.irfft2(F_dyn_filtered, s=(H, W), norm='ortho')
        F_ana_cal = torch.fft.irfft2(F_ana_filtered, s=(H, W), norm='ortho')
        
        # 门控融合 (防止频域处理损失信息)
        gate_input = torch.cat([F_dyn_cal, F_ana_cal], dim=1)
        gate_weight = self.gate(gate_input)
        
        # 残差连接
        F_dyn_cal = F_dyn + gate_weight * (F_dyn_cal - F_dyn)
        F_ana_cal = F_ana + (1 - gate_weight) * (F_ana_cal - F_ana)
        
        return F_dyn_cal, F_ana_cal


class CrossFrequencyInteraction(nn.Module):
    """
    跨频域交互模块
    
    让动力学和解剖特征在频域进行信息交换:
    - 解剖特征为动力学特征提供结构先验
    - 动力学特征为解剖特征提供对比度参考
    """
    
    def __init__(self, channels, height, width):
        super().__init__()
        
        self.channels = channels
        self.freq_width = width // 2 + 1
        
        # 跨模态注意力 (在频域)
        self.cross_attn_dyn = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
        
        self.cross_attn_ana = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
        
        # 频域融合
        self.fusion = nn.Conv2d(channels * 2, channels * 2, 1)
    
    def forward(self, F_dyn, F_ana):
        """
        Args:
            F_dyn: (B, C, H, W) 动力学特征
            F_ana: (B, C, H, W) 解剖特征
        """
        B, C, H, W = F_dyn.shape
        
        # FFT
        F_dyn_freq = torch.fft.rfft2(F_dyn, norm='ortho')
        F_ana_freq = torch.fft.rfft2(F_ana, norm='ortho')
        
        # 取幅度谱 (用于注意力计算)
        F_dyn_mag = torch.abs(F_dyn_freq)  # (B, C, H, W//2+1)
        F_ana_mag = torch.abs(F_ana_freq)
        
        # 跨模态注意力
        concat_mag = torch.cat([F_dyn_mag, F_ana_mag], dim=1)  # (B, 2C, H, W//2+1)
        
        attn_dyn = self.cross_attn_dyn(concat_mag)  # (B, C, H, W//2+1)
        attn_ana = self.cross_attn_ana(concat_mag)
        
        # 频域加权
        F_dyn_freq_cal = F_dyn_freq * (1 + attn_dyn)
        F_ana_freq_cal = F_ana_freq * (1 + attn_ana)
        
        # IFFT
        F_dyn_cal = torch.fft.irfft2(F_dyn_freq_cal, s=(H, W), norm='ortho')
        F_ana_cal = torch.fft.irfft2(F_ana_freq_cal, s=(H, W), norm='ortho')
        
        # 残差
        F_dyn_cal = F_dyn + 0.1 * (F_dyn_cal - F_dyn)
        F_ana_cal = F_ana + 0.1 * (F_ana_cal - F_ana)
        
        return F_dyn_cal, F_ana_cal
