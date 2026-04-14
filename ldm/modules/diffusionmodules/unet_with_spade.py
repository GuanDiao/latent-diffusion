"""
带SPADE条件注入的UNet模型

在原有UNetModel基础上添加SPADE模块，用于注入解剖特征F_ana
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from ldm.modules.diffusionmodules.openaimodel import UNetModel, TimestepEmbedSequential, ResBlock
from ldm.modules.attention import SpatialTransformer
from ldm.modules.diffusionmodules.spade import SPADEModulatedBlock


class UNetModelWithSPADE(UNetModel):
    """
    带SPADE条件注入的UNet模型
    
    在每个ResBlock之后添加SPADE调制，用于注入解剖特征F_ana
    """
    
    def __init__(self, *args, spade_cond_channels=4, spade_hidden_channels=128, **kwargs):
        """
        Args:
            spade_cond_channels: SPADE条件特征的通道数 (F_ana的通道数)
            spade_hidden_channels: SPADE隐藏层通道数
            *args, **kwargs: UNetModel的其他参数
        """
        super().__init__(*args, **kwargs)
        
        self.spade_cond_channels = spade_cond_channels
        
        # 为每个ResBlock添加SPADE模块
        # 收集所有需要SPADE的通道数
        self._add_spade_modules(spade_cond_channels, spade_hidden_channels)
    
    def _add_spade_modules(self, cond_channels, hidden_channels):
        """为input_blocks, middle_block, output_blocks添加SPADE模块"""
        
        # Input blocks SPADE
        self.input_spade = nn.ModuleList()
        for block in self.input_blocks:
            if isinstance(block, TimestepEmbedSequential):
                # 找到ResBlock的输出通道数
                for layer in block:
                    if isinstance(layer, ResBlock):
                        self.input_spade.append(
                            SPADEModulatedBlock(layer.out_channels, cond_channels, hidden_channels)
                        )
                        break
                else:
                    self.input_spade.append(None)
            else:
                self.input_spade.append(None)
        
        # Middle block SPADE
        self.middle_spade = nn.ModuleList()
        for layer in self.middle_block:
            if isinstance(layer, ResBlock):
                self.middle_spade.append(
                    SPADEModulatedBlock(layer.out_channels, cond_channels, hidden_channels)
                )
            else:
                self.middle_spade.append(None)
        
        # Output blocks SPADE
        self.output_spade = nn.ModuleList()
        for block in self.output_blocks:
            if isinstance(block, TimestepEmbedSequential):
                for layer in block:
                    if isinstance(layer, ResBlock):
                        self.output_spade.append(
                            SPADEModulatedBlock(layer.out_channels, cond_channels, hidden_channels)
                        )
                        break
                else:
                    self.output_spade.append(None)
            else:
                self.output_spade.append(None)
    
    def forward(self, x, timesteps=None, context=None, F_ana=None, y=None, **kwargs):
        """
        Args:
            x: (B, C, H, W) 加噪后的联合潜在特征 Z_t
            timesteps: (B,) 时间步
            context: 交叉注意力条件 (可选)
            F_ana: (B, C_cond, H_cond, W_cond) 解剖条件特征
            y: 类别标签 (可选)
        
        Returns:
            out: (B, C, H, W) 预测的噪声
        """
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        
        hs = []
        t_emb = self.time_embed(
            timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        )
        
        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            t_emb = t_emb + self.label_emb(y)
        
        h = x.type(self.dtype)
        
        # Input blocks with SPADE
        for i, (module, spade) in enumerate(zip(self.input_blocks, self.input_spade)):
            h = module(h, t_emb, context)
            if spade is not None and F_ana is not None:
                h = spade(h, F_ana)
            hs.append(h)
        
        # Middle block with SPADE
        for module, spade in zip(self.middle_block, self.middle_spade):
            if isinstance(module, ResBlock):
                h = module(h, t_emb)
                if spade is not None and F_ana is not None:
                    h = spade(h, F_ana)
            elif isinstance(module, SpatialTransformer):
                h = module(h, context)
            else:
                h = module(h)
        
        # Output blocks with SPADE
        for i, (module, spade) in enumerate(zip(self.output_blocks, self.output_spade)):
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, t_emb, context)
            if spade is not None and F_ana is not None:
                h = spade(h, F_ana)
        
        h = h.type(x.dtype)
        return self.out(h)


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    """
    Create sinusoidal timestep embeddings.
    
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    if not repeat_only:
        half = dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(max_period, dtype=torch.float32)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    else:
        embedding = repeat(timesteps, 'b -> b d', d=dim)
    return embedding


class DiffusionWrapperWithSPADE(nn.Module):
    """
    带SPADE的扩散模型包装器
    
    包装UNet，处理不同的条件类型
    """
    
    def __init__(self, diff_model_config, conditioning_key):
        super().__init__()
        self.diffusion_model = UNetModelWithSPADE(**diff_model_config)
        self.conditioning_key = conditioning_key
        
    def forward(self, x, t, c_concat=None, c_crossattn=None, F_ana=None):
        """
        Args:
            x: 加噪后的潜在特征
            t: 时间步
            c_concat: concat条件 (可选)
            c_crossattn: 交叉注意力条件 (可选)
            F_ana: 解剖条件特征
        """
        if self.conditioning_key is None:
            out = self.diffusion_model(x, timesteps=t, F_ana=F_ana)
        elif self.conditioning_key == 'concat':
            xc = torch.cat([x] + c_concat, dim=1)
            out = self.diffusion_model(xc, timesteps=t, F_ana=F_ana)
        elif self.conditioning_key == 'crossattn':
            cc = torch.cat(c_crossattn, 1)
            out = self.diffusion_model(x, timesteps=t, context=cc, F_ana=F_ana)
        elif self.conditioning_key == 'hybrid':
            xc = torch.cat([x] + c_concat, dim=1)
            cc = torch.cat(c_crossattn, 1)
            out = self.diffusion_model(xc, timesteps=t, context=cc, F_ana=F_ana)
        elif self.conditioning_key == 'adm':
            cc = c_crossattn[0]
            out = self.diffusion_model(x, timesteps=t, y=cc, F_ana=F_ana)
        else:
            raise NotImplementedError()
        
        return out
