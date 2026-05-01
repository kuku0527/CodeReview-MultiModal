"""
Repair Head - Defect Repair Generation Module
缺陷修复生成头，基于 T5 模型微调，实现从缺陷代码到修复代码的生成。
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, T5ForConditionalGeneration
from typing import List, Optional


class RepairHead(nn.Module):
    """
    缺陷修复生成头

    基于 Salesforce/CodeT5 模型微调，输入缺陷代码和缺陷类型，
    输出修复后的代码。支持多种解码策略。

    Args:
        model_name: 预训练模型名称
        max_source_length: 输入最大长度
        max_target_length: 输出最大长度
        dropout: Dropout 概率
    """

    def __init__(
        self,
        model_name: str = "Salesforce/codet5-base",
        max_source_length: int = 512,
        max_target_length: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

        # 加载预训练 CodeT5
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)

        # 缺陷类型嵌入
        self.defect_types = [
            "logic_error", "syntax_error", "runtime_error",
            "security_vulnerability", "performance_issue",
            "type_error", "index_error", "null_pointer",
        ]
        self.defect_embedding = nn.Embedding(
            len(self.defect_types) + 1,  # +1 for unknown
            self.model.config.d_model,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        defect_type_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        前向传播（训练模式）

        Args:
            input_ids: 输入 Token IDs
            attention_mask: 注意力掩码
            labels: 目标 Token IDs（训练时提供）
            defect_type_ids: 缺陷类型 ID

        Returns:
            包含 loss 和 logits 的字典
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return {
            "loss": outputs.loss,
            "logits": outputs.logits,
        }

    def generate(
        self,
        buggy_code: str,
        defect_type: str = "logic_error",
        num_beams: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """
        生成修复代码

        Args:
            buggy_code: 缺陷代码
            defect_type: 缺陷类型
            num_beams: Beam Search 宽度
            temperature: 采样温度
            top_p: Nucleus Sampling 阈值
            num_return_sequences: 返回候选数量

        Returns:
            修复后的代码列表
        """
        self.eval()

        # 构建输入 prompt
        prompt = f"fix the {defect_type}: {buggy_code}"

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_source_length,
            truncation=True,
            padding="max_length",
        ).to(self.device)

        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.max_target_length,
                num_beams=num_beams,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                do_sample=True if temperature > 0 else False,
                early_stopping=True,
            )

        # 解码
        results = []
        for output in outputs:
            code = self.tokenizer.decode(output, skip_special_tokens=True)
            results.append(code)

        return results

    def generate_with_confidence(
        self,
        buggy_code: str,
        defect_type: str = "logic_error",
        num_beams: int = 5,
    ) -> dict:
        """
        带置信度的修复生成

        Returns:
            包含修复代码和置信度的字典
        """
        self.eval()
        prompt = f"fix the {defect_type}: {buggy_code}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_source_length,
            truncation=True,
            padding="max_length",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.max_target_length,
                num_beams=num_beams,
                return_dict_in_generate=True,
                output_scores=True,
            )

        # 获取序列和分数
        sequences = outputs.sequences
        scores = outputs.sequences_scores

        results = []
        for seq, score in zip(sequences, scores):
            code = self.tokenizer.decode(seq, skip_special_tokens=True)
            confidence = torch.sigmoid(score).item()
            results.append({"code": code, "confidence": confidence})

        return results

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
