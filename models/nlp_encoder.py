"""
NLP Encoder - Code Semantic Understanding Module
基于 CodeBERT 的代码语义编码器，将 Python 代码编码为高维语义向量。
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


class NLPEncoder(nn.Module):
    """
    代码语义编码器

    使用预训练的 CodeBERT 模型对 Python 代码进行语义编码，
    输出固定维度的语义特征向量，供下游多模态融合模块使用。

    Args:
        model_name: 预训练模型名称，默认 microsoft/codebert-base
        hidden_dim: 输出特征维度，默认 768
        freeze_layers: 冻结前 N 层参数，减少训练开销
        dropout: Dropout 概率
    """

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        hidden_dim: int = 768,
        freeze_layers: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = hidden_dim

        # 加载预训练 CodeBERT
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

        # 冻结指定层数
        if freeze_layers > 0:
            for param in list(self.encoder.parameters())[:freeze_layers]:
                param.requires_grad = False

        # 投影层：将 CodeBERT 输出映射到目标维度
        encoder_dim = self.encoder.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            input_ids: Token IDs, shape (batch_size, seq_len)
            attention_mask: 注意力掩码, shape (batch_size, seq_len)

        Returns:
            语义特征向量, shape (batch_size, hidden_dim)
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # 使用 [CLS] token 的表示作为整段代码的语义向量
        cls_output = outputs.last_hidden_state[:, 0, :]

        # 投影到目标维度
        semantic_features = self.projection(cls_output)
        return semantic_features

    def encode(self, code: str, max_length: int = 512) -> torch.Tensor:
        """
        便捷接口：直接编码代码字符串

        Args:
            code: Python 代码字符串
            max_length: 最大序列长度

        Returns:
            语义特征向量, shape (1, hidden_dim)
        """
        self.eval()
        inputs = self.tokenizer(
            code,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
        with torch.no_grad():
            return self.forward(inputs["input_ids"], inputs["attention_mask"])

    def tokenize(self, code: str, max_length: int = 512) -> dict:
        """
        对代码进行 Token 化

        Args:
            code: Python 代码字符串
            max_length: 最大序列长度

        Returns:
            包含 input_ids 和 attention_mask 的字典
        """
        return self.tokenizer(
            code,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
