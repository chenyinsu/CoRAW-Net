import torch
import torch.nn as nn
import torch.nn.functional as F


class FFM(nn.Module):
    def __init__(self, in_channels, feature_num=2, bias=True, padding_mode='reflect', **kwargs):
        super().__init__()
        self.feature_num = feature_num
        hidden_features = in_channels * feature_num
        reduction = max(4, in_channels // 16)  # 防止过度压缩

        self.pwconv = nn.Conv2d(hidden_features, hidden_features * 2, 1, 1, 0, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, 3, 1, 1, bias=bias, padding_mode=padding_mode,
                                groups=hidden_features * 2)
        self.project_out = nn.Conv2d(hidden_features, in_channels, kernel_size=1, bias=bias)

        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x_texture, x_color):
        shortcut_texture = x_texture
        shortcut_color = x_color  # 保留原始信息

        # **1. 先施加通道注意力**
        x_texture = x_texture * self.channel_attention(x_texture)
        x_color = x_color * self.channel_attention(x_color)

        # **2. 特征提取**
        x = torch.cat([x_texture, x_color], dim=1)
        x = self.pwconv(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)

        # **3. 施加空间注意力**
        spatial_input = torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)
        spatial_att = self.spatial_attention(spatial_input)
        x = x * spatial_att

        # **4. 残差连接，确保融合**
        return x + shortcut_texture + shortcut_color  # 保持纹理+色彩信息


# class GateUnit(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.conv1x1_X = nn.Conv2d(channels, channels, kernel_size=1)
#         self.conv3x3_X = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         self.conv1x1_Y = nn.Conv2d(channels, channels, kernel_size=1)
#         self.conv3x3_Y = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         self.tanh = nn.Tanh()
#
#     def forward(self, X, Y):
#         # X: 当前尺度特征
#         # Y: 另一尺度特征（通常来自更粗糙的尺度）
#         gate = self.tanh(self.conv3x3_Y(self.conv1x1_Y(Y)))
#         modulated_X = self.conv3x3_X(self.conv1x1_X(X))
#         return gate * modulated_X  # 逐元素相乘
#
#
# class GAF(nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#         # 假设经过调整后三个尺度的通道数相同
#         self.gate1 = GateUnit(in_channels)  # 融合 S3 和 S2
#         # self.gate2 = GateUnit(channels_s1)  # 融合融合结果与 S1
#         self.conv1x1_1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
#         # self.conv1x1_2 = nn.Conv2d(channels_s1, channels_s1, kernel_size=1)
#
#     def forward(self, S1, S2):
#         # 假设 S1, S2, S3 已经通过上/下采样调整到相同空间尺寸
#         # 第一步：融合 S3 和 S2
#         fused_s3_s2 = self.gate1(S1, S2)
#         fused_s3_s2 = self.conv1x1_1(fused_s3_s2)
#
#         return fused_s3_s2


# class SKFF(nn.Module):
#     def __init__(self, in_channels, reduction=8, bias=False):
#         super(SKFF, self).__init__()
#         d = max(in_channels // reduction, 4)
#
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局池化
#
#         # 通道压缩 + 激活
#         self.conv_du = nn.Sequential(
#             nn.Conv2d(in_channels, d, 1, bias=bias),
#             nn.LeakyReLU(0.2)
#         )
#
#         # 两个分支各自的注意力生成器
#         self.fc_local = nn.Conv2d(d, in_channels, 1, bias=bias)
#         self.fc_global = nn.Conv2d(d, in_channels, 1, bias=bias)
#
#         self.softmax = nn.Softmax(dim=1)
#
#         # self.sigmoid = nn.Sigmoid()
#
#     def forward(self,local_feat, global_feat):
#         # 输入特征 [B, C, H, W]
#         batch, C, H, W = local_feat.size()
#
#         # 拼接两个分支，形成 [B, 2*C, H, W]
#         feats = torch.cat([local_feat, global_feat], dim=1)
#
#         # 重塑为 [B, 2, C, H, W]
#         feats = feats.view(batch, 2, C, H, W)
#
#         # 融合两个分支的特征（求和）
#         feats_sum = torch.sum(feats, dim=1)  # [B, C, H, W]
#
#         feats_pool = self.avg_pool(feats_sum)  # [B, C, 1, 1]
#
#         feats_compress = self.conv_du(feats_pool)  # [B, d, 1, 1]
#
#         attn_local = self.softmax(self.fc_local(feats_compress))  # [B, C, 1, 1]
#         attn_global = self.softmax(self.fc_global(feats_compress))  # [B, C, 1, 1]
#
#         out = local_feat * attn_local + global_feat * attn_global
#
#         return out

# class KPFF(nn.Module):
#     """
#     专门为纹理-色彩融合设计的KPFF风格模块
#     假设：纹理特征包含空间细节，色彩特征包含颜色信息
#     """
#
#     def __init__(self, channels):
#         """
#         Args:
#             texture_dim: 纹理特征维度
#             color_dim: 色彩特征维度
#             hidden_dim: 中间隐藏维度（通常设为纹理维度或更小）
#         """
#         super().__init__()
#
#         # 色彩特征处理（对应pixfeat）- 两层卷积提取颜色信息
#         self.color_layer1 = nn.Conv2d(channels, channels, kernel_size=1)
#         self.color_layer2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#
#         # 纹理特征（对应key）- 保持原始维度，只用于门控
#         # 纹理特征已经是texture_dim，输出也保持texture_dim
#
#         # 全局池化
#         self.global_pool = nn.AdaptiveAvgPool2d(1)
#
#         # 门控层 - 基于纹理特征生成融合权重
#         # 这里保持原始KPFF思路：texture_dim -> 1
#         self.gate_layer = nn.Conv2d(channels, 1, kernel_size=1)
#
#
#         self.color_enhance = nn.Identity()
#
#     def forward(self, texture_feat: torch.Tensor, color_feat: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             texture_feat: [B, texture_dim, H, W] 纹理特征
#             color_feat: [B, color_dim, H, W] 色彩特征
#         """
#         # 可选：增强色彩特征维度
#         color_enhanced = self.color_enhance(color_feat)
#
#         # 处理色彩特征
#         color_processed = self.color_layer2(F.relu(self.color_layer1(color_enhanced)))
#
#         # 纹理特征 + 全局纹理信息
#         global_texture = self.global_pool(texture_feat)
#         texture_with_global = texture_feat + global_texture
#
#         # 生成门控权重（基于纹理特征）
#         gate_weight = torch.sigmoid(self.gate_layer(texture_with_global))
#
#         # 融合：纹理特征作为基底，色彩特征作为补充
#         fused = texture_with_global * gate_weight + color_processed * (1 - gate_weight)
#
#         return fused