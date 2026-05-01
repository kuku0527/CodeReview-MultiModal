"""
CV Encoder - Code Structure Visualization Module
代码结构图像编码器，将代码的 AST 可视化图像编码为结构特征向量。
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from typing import Optional


class CVEncoder(nn.Module):
    """
    代码结构图像编码器

    将代码的 AST（抽象语法树）可视化图像通过预训练的 CNN/ViT 模型
    编码为结构特征向量，捕获代码的语法结构和控制流信息。

    Args:
        model_name: 骨干网络名称，支持 resnet50, resnet101, vit_b_16
        hidden_dim: 输出特征维度
        pretrained: 是否使用 ImageNet 预训练权重
        dropout: Dropout 概率
    """

    SUPPORTED_MODELS = {
        "resnet50": (models.resnet50, 2048),
        "resnet101": (models.resnet101, 2048),
        "vit_b_16": (models.vit_b_16, 768),
    }

    def __init__(
        self,
        model_name: str = "resnet50",
        hidden_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = hidden_dim

        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model: {model_name}. "
                f"Choose from {list(self.SUPPORTED_MODELS.keys())}"
            )

        model_fn, backbone_dim = self.SUPPORTED_MODELS[model_name]

        # 加载预训练骨干网络
        weights = "IMAGENET1K_V1" if pretrained else None
        self.backbone = model_fn(weights=weights)

        # 移除原始分类头
        if "resnet" in model_name:
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        elif "vit" in model_name:
            self.backbone.heads = nn.Identity()

        # 投影层
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            images: 图像张量, shape (batch_size, 3, 224, 224)

        Returns:
            结构特征向量, shape (batch_size, hidden_dim)
        """
        features = self.backbone(images)

        # Reshape: (batch_size, C, 1, 1) -> (batch_size, C)
        if features.dim() == 4:
            features = features.squeeze(-1).squeeze(-1)

        structural_features = self.projection(features)
        return structural_features

    def encode(self, image: Image.Image) -> torch.Tensor:
        """
        便捷接口：直接编码 PIL 图像

        Args:
            image: PIL 图像对象

        Returns:
            结构特征向量, shape (1, hidden_dim)
        """
        self.eval()
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.forward(tensor)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """图像预处理"""
        return self.transform(image)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
