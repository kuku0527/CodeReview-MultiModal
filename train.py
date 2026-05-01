"""
Training Script - CodeReview-MultiModal Training Pipeline
完整的模型训练脚本，支持 NLP/CV 编码器联合训练、多模态融合训练。
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from PIL import Image
from tqdm import tqdm

from models import NLPEncoder, CVEncoder, CrossModalFusion, RepairHead
from utils.code_parser import CodeParser
from utils.metrics import compute_detection_metrics, compute_repair_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ── 数据集 ──────────────────────────────────────────────

class CodeReviewDataset(Dataset):
    """
    代码审查多模态数据集

    每个样本包含：
    - source_code: 源代码文本
    - ast_image: AST 可视化图像
    - has_bug: 是否有缺陷 (0/1)
    - bug_type: 缺陷类型
    - fixed_code: 修复后的代码（可选）
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 512,
        image_size: int = 224,
    ):
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size

        # 图像预处理
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # NLP: Tokenize 代码
        code_tokens = self.tokenizer(
            sample["source_code"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # CV: 加载或生成 AST 图像
        ast_image_path = sample.get("ast_image_path")
        if ast_image_path and os.path.exists(ast_image_path):
            image = Image.open(ast_image_path).convert("RGB")
        else:
            image = CodeParser.code_to_ast_image(sample["source_code"])
        image_tensor = self.transform(image)

        # 标签
        has_bug = torch.tensor(1 if sample.get("has_bug", False) else 0, dtype=torch.long)

        # 修复代码 Tokenize（如果存在）
        fixed_code = sample.get("fixed_code", "")
        if fixed_code:
            repair_tokens = self.tokenizer(
                f"fix the {sample.get('bug_type', 'unknown')}: {sample['source_code']}",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            repair_labels = self.tokenizer(
                fixed_code,
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )["input_ids"]
            # 将 padding token 替换为 -100（忽略损失计算）
            repair_labels[repair_labels == self.tokenizer.pad_token_id] = -100
        else:
            repair_tokens = {
                "input_ids": torch.zeros(self.max_length, dtype=torch.long),
                "attention_mask": torch.zeros(self.max_length, dtype=torch.long),
            }
            repair_labels = torch.full((self.max_length,), -100, dtype=torch.long)

        return {
            "input_ids": code_tokens["input_ids"].squeeze(0),
            "attention_mask": code_tokens["attention_mask"].squeeze(0),
            "image": image_tensor,
            "has_bug": has_bug,
            "repair_input_ids": repair_tokens["input_ids"].squeeze(0),
            "repair_attention_mask": repair_tokens["attention_mask"].squeeze(0),
            "repair_labels": repair_labels.squeeze(0),
        }


# ── 模型组合 ──────────────────────────────────────────

class CodeReviewModel(nn.Module):
    """
    完整的代码审查多模态模型

    组合 NLP 编码器、CV 编码器、融合模块和修复头，
    支持缺陷检测和代码修复两个任务的联合训练。
    """

    def __init__(self, config: Dict):
        super().__init__()

        # NLP 编码器
        self.nlp_encoder = NLPEncoder(
            model_name=config.get("nlp_model", "microsoft/codebert-base"),
            hidden_dim=config.get("nlp_hidden_dim", 768),
            freeze_layers=config.get("freeze_nlp_layers", 0),
        )

        # CV 编码器
        self.cv_encoder = CVEncoder(
            model_name=config.get("cv_model", "resnet50"),
            hidden_dim=config.get("cv_hidden_dim", 512),
            pretrained=True,
        )

        # 多模态融合
        self.fusion = CrossModalFusion(
            nlp_dim=config.get("nlp_hidden_dim", 768),
            cv_dim=config.get("cv_hidden_dim", 512),
            hidden_dim=config.get("fusion_dim", 512),
            num_heads=config.get("num_heads", 8),
        )

        # 缺陷检测分类头
        self.classifier = nn.Sequential(
            nn.Linear(config.get("fusion_dim", 512), 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),  # 二分类：正常 / 有缺陷
        )

        # 修复生成头
        self.repair_head = RepairHead(
            model_name=config.get("repair_model", "Salesforce/codet5-base"),
        )

    def detect(self, input_ids, attention_mask, images):
        """缺陷检测前向传播"""
        nlp_features = self.nlp_encoder(input_ids, attention_mask)
        cv_features = self.cv_encoder(images)
        fused = self.fusion(nlp_features, cv_features)
        logits = self.classifier(fused)
        return logits

    def repair(self, input_ids, attention_mask, labels=None):
        """代码修复前向传播"""
        return self.repair_head(input_ids, attention_mask, labels=labels)

    def forward(self, batch):
        """完整前向传播（联合训练）"""
        # 缺陷检测
        detect_logits = self.detect(
            batch["input_ids"],
            batch["attention_mask"],
            batch["image"],
        )
        detect_loss = nn.CrossEntropyLoss()(detect_logits, batch["has_bug"])

        # 代码修复（仅对有缺陷的样本计算）
        defect_mask = batch["has_bug"] == 1
        repair_loss = torch.tensor(0.0, device=detect_logits.device)
        if defect_mask.any():
            repair_out = self.repair(
                batch["repair_input_ids"][defect_mask],
                batch["repair_attention_mask"][defect_mask],
                labels=batch["repair_labels"][defect_mask],
            )
            repair_loss = repair_out["loss"]

        # 联合损失
        total_loss = detect_loss + 0.5 * repair_loss
        return {
            "loss": total_loss,
            "detect_loss": detect_loss,
            "repair_loss": repair_loss,
            "detect_logits": detect_logits,
        }


# ── 训练器 ──────────────────────────────────────────

class Trainer:
    """训练管理器"""

    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("lr", 2e-5),
            weight_decay=config.get("weight_decay", 0.01),
        )

        # 学习率调度器
        total_steps = len(train_loader) * config.get("epochs", 20)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps,
        )

        # 输出目录
        self.output_dir = Path(config.get("output_dir", "checkpoints"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.best_f1 = 0.0

    def train_epoch(self, epoch: int) -> Dict:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            # 移到设备
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            # 前向传播
            outputs = self.model(batch)
            loss = outputs["loss"]

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            preds = outputs["detect_logits"].argmax(dim=-1).cpu().tolist()
            labels = batch["has_bug"].cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        metrics = compute_detection_metrics(all_labels, all_preds)
        metrics["avg_loss"] = total_loss / len(self.train_loader)
        return metrics

    @torch.no_grad()
    def evaluate(self) -> Dict:
        """评估模型"""
        self.model.eval()
        total_loss = 0
        all_preds, all_labels, all_probs = [], [], []

        for batch in tqdm(self.val_loader, desc="Evaluating"):
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            outputs = self.model(batch)
            total_loss += outputs["loss"].item()

            probs = torch.softmax(outputs["detect_logits"], dim=-1)
            preds = probs.argmax(dim=-1).cpu().tolist()

            all_preds.extend(preds)
            all_labels.extend(batch["has_bug"].cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())

        metrics = compute_detection_metrics(all_labels, all_preds, all_probs)
        metrics["avg_loss"] = total_loss / len(self.val_loader)
        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        # 保存最新
        torch.save(checkpoint, self.output_dir / "latest.pt")

        # 保存最佳
        if metrics.get("f1_score", 0) > self.best_f1:
            self.best_f1 = metrics["f1_score"]
            torch.save(checkpoint, self.output_dir / "best_model.pt")
            logger.info(f"新的最佳模型已保存! F1={self.best_f1:.4f}")

    def train(self):
        """完整训练流程"""
        epochs = self.config.get("epochs", 20)
        logger.info(f"开始训练，共 {epochs} 个 Epoch")
        logger.info(f"设备: {self.device}")
        logger.info(f"训练集: {len(self.train_loader.dataset)} 样本")
        logger.info(f"验证集: {len(self.val_loader.dataset)} 样本")

        for epoch in range(1, epochs + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch}/{epochs}")
            logger.info(f"{'='*60}")

            # 训练
            train_metrics = self.train_epoch(epoch)
            logger.info(f"训练 - Loss: {train_metrics['avg_loss']:.4f}, "
                        f"Acc: {train_metrics['accuracy']:.4f}, "
                        f"F1: {train_metrics['f1_score']:.4f}")

            # 评估
            val_metrics = self.evaluate()
            logger.info(f"验证 - Loss: {val_metrics['avg_loss']:.4f}, "
                        f"Acc: {val_metrics['accuracy']:.4f}, "
                        f"F1: {val_metrics['f1_score']:.4f}, "
                        f"AUC: {val_metrics.get('auc', 'N/A')}")

            # 保存
            self.save_checkpoint(epoch, val_metrics)

        logger.info(f"\n训练完成! 最佳 F1: {self.best_f1:.4f}")
        return self.best_f1


# ── 主函数 ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CodeReview-MultiModal Training")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="数据目录")
    parser.add_argument("--nlp_model", type=str, default="microsoft/codebert-base")
    parser.add_argument("--cv_model", type=str, default="resnet50")
    parser.add_argument("--repair_model", type=str, default="Salesforce/codet5-base")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()

    # 加载配置
    if args.config:
        with open(args.config, "r") as f:
            config = json.load(f)
    else:
        config = vars(args)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.get("nlp_model", "microsoft/codebert-base"))

    # 数据集
    train_path = os.path.join(config.get("data_dir", "data/processed"), "dataset.json")
    if not os.path.exists(train_path):
        logger.error(f"数据文件不存在: {train_path}")
        logger.info("请先运行数据预处理: python -c 'from utils.code_parser import prepare_dataset; prepare_dataset(\"data/raw\", \"data/processed\")'")
        return

    # 加载数据并划分
    with open(train_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    split = int(len(all_data) * 0.8)
    train_data = all_data[:split]
    val_data = all_data[split:]

    # 保存划分后的数据
    data_dir = Path(config.get("data_dir", "data/processed"))
    train_file = data_dir / "train.json"
    val_file = data_dir / "val.json"
    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False)
    with open(val_file, "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False)

    train_dataset = CodeReviewDataset(str(train_file), tokenizer, config.get("max_length", 512))
    val_dataset = CodeReviewDataset(str(val_file), tokenizer, config.get("max_length", 512))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 16),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("batch_size", 16),
        shuffle=False,
        num_workers=0,
    )

    # 模型
    model = CodeReviewModel(config)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练
    trainer = Trainer(model, train_loader, val_loader, config)
    trainer.train()


if __name__ == "__main__":
    main()
