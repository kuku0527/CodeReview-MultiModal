"""
Fusion Module - Cross-Modal Feature Fusion
多模态融合模块，通过交叉注意力机制将 NLP 语义特征与 CV 结构特征融合。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossAttention(nn.Module):
    """
    交叉注意力模块

    用代码语义特征（Query）引导结构特征（Key/Value），
    实现语义信息对结构特征的精炼和对齐。

    Args:
        dim: 特征维度
        num_heads: 注意力头数
        dropout: Dropout 概率
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        B = query.shape[0]

        # 线性投影
        q = self.q_proj(query).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 缩放点积注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 加权求和
        out = (attn @ v).transpose(1, 2).contiguous().view(B, -1, self.dim)
        out = self.out_proj(out)
        return out


class CrossModalFusion(nn.Module):
    """
    多模态融合模块

    采用双路交叉注意力机制：
    1. NLP→CV: 用语义特征引导结构特征（主路径）
    2. CV→NLP: 用结构特征增强语义特征（辅助路径）

    最终拼接两路输出，通过门控机制动态融合。

    Args:
        nlp_dim: NLP 特征维度（CodeBERT 输出）
        cv_dim: CV 特征维度（ResNet 输出）
        hidden_dim: 融合后的特征维度
        num_heads: 注意力头数
        dropout: Dropout 概率
    """

    def __init__(
        self,
        nlp_dim: int = 768,
        cv_dim: int = 512,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 维度对齐投影
        self.nlp_proj = nn.Sequential(
            nn.Linear(nlp_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.cv_proj = nn.Sequential(
            nn.Linear(cv_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 双路交叉注意力
        self.nlp_to_cv_attn = CrossAttention(hidden_dim, num_heads, dropout)
        self.cv_to_nlp_attn = CrossAttention(hidden_dim, num_heads, dropout)

        # 自注意力精炼
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim)

        # 门控融合
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        # 输出层
        self.output = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        nlp_features: torch.Tensor,
        cv_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            nlp_features: NLP 语义特征, shape (batch_size, nlp_dim)
            cv_features: CV 结构特征, shape (batch_size, cv_dim)

        Returns:
            融合特征, shape (batch_size, hidden_dim)
        """
        # 维度对齐
        nlp_h = self.nlp_proj(nlp_features).unsqueeze(1)  # (B, 1, H)
        cv_h = self.cv_proj(cv_features).unsqueeze(1)      # (B, 1, H)

        # 路径1: NLP→CV (语义引导结构)
        nlp_refined = self.nlp_to_cv_attn(nlp_h, cv_h, cv_h)  # (B, 1, H)

        # 路径2: CV→NLP (结构增强语义)
        cv_refined = self.cv_to_nlp_attn(cv_h, nlp_h, nlp_h)  # (B, 1, H)

        # 拼接
        nlp_vec = nlp_refined.squeeze(1)  # (B, H)
        cv_vec = cv_refined.squeeze(1)    # (B, H)
        combined = torch.cat([nlp_vec, cv_vec], dim=-1)  # (B, 2H)

        # 门控融合
        gate_weight = self.gate(combined)  # (B, H)
        fused = gate_weight * nlp_vec + (1 - gate_weight) * cv_vec

        # 输出投影
        output = self.output(combined)
        return output

    def get_fusion_weights(
        self,
        nlp_features: torch.Tensor,
        cv_features: torch.Tensor,
    ) -> torch.Tensor:
        """获取门控权重，用于可视化分析"""
        nlp_h = self.nlp_proj(nlp_features).unsqueeze(1)
        cv_h = self.cv_proj(cv_features).unsqueeze(1)
        nlp_refined = self.nlp_to_cv_attn(nlp_h, cv_h, cv_h)
        cv_refined = self.cv_to_nlp_attn(cv_h, nlp_h, nlp_h)
        nlp_vec = nlp_refined.squeeze(1)
        cv_vec = cv_refined.squeeze(1)
        combined = torch.cat([nlp_vec, cv_vec], dim=-1)
        return self.gate(combined)
