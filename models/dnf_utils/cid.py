import torch
from torch import nn

# CI
class DConv7(nn.Module):
    def __init__(self, f_number, padding_mode='reflect') -> None:
        super().__init__()
        self.dconv = nn.Conv2d(f_number, f_number, kernel_size=7, padding=3, groups=f_number, padding_mode=padding_mode)

    def forward(self, x):
        return self.dconv(x)

# Post-CI
class MLP(nn.Module):
    def __init__(self, f_number, excitation_factor=2) -> None:
        super().__init__()
        self.act = nn.GELU()
        self.pwconv1 = nn.Conv2d(f_number, excitation_factor * f_number, kernel_size=1)
        self.pwconv2 = nn.Conv2d(f_number * excitation_factor, f_number, kernel_size=1)

    def forward(self, x):
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x

class CID(nn.Module):
    def __init__(self, f_number, padding_mode) -> None:
        super().__init__()
        self.channel_independent = DConv7(f_number, padding_mode)
        self.channel_dependent = MLP(f_number, excitation_factor=2)

    def forward(self, x):
        return self.channel_dependent(self.channel_independent(x))


# class TAECID(nn.Module):
#     def __init__(self, f_number, padding_mode='reflect'):
#         super().__init__()
#         self.dconv = DConv7(f_number, padding_mode)
#         self.mlp = MLP(f_number, excitation_factor=2)
#
#         # 两个不同的注意力网络
#         self.denoise_attn = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(f_number, f_number // 8, 1),
#             nn.ReLU(),
#             nn.Conv2d(f_number // 8, f_number, 1),
#             nn.Sigmoid()
#         )
#
#         self.color_attn = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(f_number, f_number // 8, 1),
#             nn.ReLU(),
#             nn.Conv2d(f_number // 8, f_number, 1),
#             nn.Sigmoid()
#         )
#
#         # 任务开关参数
#         self.task_switch = nn.Parameter(torch.zeros(1))  # ✅ 正确写法
#
#     def forward(self, x, phase='denoise'):
#         residual = x
#         x = self.dconv(x)
#
#         # 根据任务阶段选择注意力
#         if phase == 'denoise':
#             attn = self.denoise_attn(x)
#             weight = torch.sigmoid(self.task_switch)
#         else:  # color phase
#             attn = self.color_attn(x)
#             weight = 1 - torch.sigmoid(self.task_switch)
#
#         x = x * (1 + weight * attn)  # 增强注意力效果
#         x = self.mlp(x)
#
#         return x + residual