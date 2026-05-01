"""
Evaluation Script - Model Evaluation and Report Generation
模型评估脚本，支持缺陷检测和代码修复的全面评估。
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train import CodeReviewDataset, CodeReviewModel
from utils.metrics import (
    compute_detection_metrics,
    compute_repair_metrics,
    compute_multiclass_metrics,
)
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def evaluate_detection(model, dataloader, device) -> Dict:
    """评估缺陷检测性能"""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="检测评估"):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            logits = model.detect(
                batch["input_ids"],
                batch["attention_mask"],
                batch["image"],
            )
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1).cpu().tolist()

            all_preds.extend(preds)
            all_labels.extend(batch["has_bug"].cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())

    metrics = compute_detection_metrics(all_labels, all_preds, all_probs)
    return metrics


def evaluate_repair(model, dataloader, tokenizer, device, max_samples=100) -> Dict:
    """评估代码修复性能"""
    model.eval()
    predictions, references = [], []

    with torch.no_grad():
        count = 0
        for batch in tqdm(dataloader, desc="修复评估"):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            # 只评估有缺陷的样本
            defect_mask = batch["has_bug"] == 1
            if not defect_mask.any():
                continue

            # 生成修复代码
            repair_input = batch["repair_input_ids"][defect_mask]
            repair_mask = batch["repair_attention_mask"][defect_mask]

            outputs = model.repair_head.model.generate(
                input_ids=repair_input,
                attention_mask=repair_mask,
                max_length=512,
                num_beams=3,
                early_stopping=True,
            )

            for output in outputs:
                pred_code = tokenizer.decode(output, skip_special_tokens=True)
                predictions.append(pred_code)

            # 参考代码
            labels = batch["repair_labels"][defect_mask]
            for label_seq in labels:
                # 将 -100 替换为 pad_token_id 进行解码
                label_ids = label_seq.clone()
                label_ids[label_ids == -100] = tokenizer.pad_token_id
                ref_code = tokenizer.decode(label_ids, skip_special_tokens=True)
                references.append(ref_code)

            count += len(outputs)
            if count >= max_samples:
                break

    metrics = compute_repair_metrics(predictions[:max_samples], references[:max_samples])
    return metrics, predictions[:max_samples], references[:max_samples]


def main():
    parser = argparse.ArgumentParser(description="CodeReview-MultiModal Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="数据目录")
    parser.add_argument("--output_dir", type=str, default="results", help="结果输出目录")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # 加载检查点
    logger.info(f"加载检查点: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.get("nlp_model", "microsoft/codebert-base"))

    # 数据集
    val_path = os.path.join(args.data_dir, "val.json")
    if not os.path.exists(val_path):
        val_path = os.path.join(args.data_dir, "dataset.json")
        logger.warning(f"未找到 val.json，使用 {val_path}")

    val_dataset = CodeReviewDataset(val_path, tokenizer, args.max_length)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 模型
    model = CodeReviewModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # 评估
    logger.info("=" * 60)
    logger.info("开始评估")
    logger.info("=" * 60)

    # 缺陷检测评估
    detection_metrics = evaluate_detection(model, val_loader, device)
    logger.info("\n--- 缺陷检测结果 ---")
    for k, v in detection_metrics.items():
        logger.info(f"  {k}: {v}")

    # 代码修复评估
    repair_metrics, predictions, references = evaluate_repair(
        model, val_loader, tokenizer, device
    )
    logger.info("\n--- 代码修复结果 ---")
    for k, v in repair_metrics.items():
        logger.info(f"  {k}: {v}")

    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "detection": detection_metrics,
        "repair": repair_metrics,
        "checkpoint": args.checkpoint,
        "num_val_samples": len(val_dataset),
    }

    results_file = output_dir / "evaluation_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 保存修复样例
    examples_file = output_dir / "repair_examples.json"
    examples = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        examples.append({
            "id": i,
            "predicted": pred,
            "reference": ref,
            "exact_match": pred.strip() == ref.strip(),
        })
    with open(examples_file, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    logger.info(f"\n结果已保存至: {output_dir}")

    # 打印总结
    logger.info("\n" + "=" * 60)
    logger.info("评估总结")
    logger.info("=" * 60)
    logger.info(f"缺陷检测 - Accuracy: {detection_metrics['accuracy']:.1%}, "
                f"F1: {detection_metrics['f1_score']:.1%}")
    logger.info(f"代码修复 - Exact Match: {repair_metrics['exact_match']:.1%}, "
                f"BLEU-4: {repair_metrics['bleu_4']:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
