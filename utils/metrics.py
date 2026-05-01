"""
Metrics - Model Evaluation Metrics
模型评估指标：支持缺陷检测和代码修复的多种评估指标。
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import Counter


def compute_detection_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: List[float] = None,
) -> Dict[str, float]:
    """
    计算缺陷检测的评估指标

    Args:
        y_true: 真实标签 (0=正常, 1=有缺陷)
        y_pred: 预测标签
        y_prob: 预测概率（可选，用于 AUC）

    Returns:
        包含各项指标的字典
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 基础计数
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    # 计算指标
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 特异度
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # MCC (Matthews Correlation Coefficient)
    mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_denom if mcc_denom > 0 else 0

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "specificity": round(specificity, 4),
        "mcc": round(mcc, 4),
    }

    # AUC (如果提供了概率)
    if y_prob is not None:
        y_prob = np.array(y_prob)
        metrics["auc"] = round(compute_auc(y_true, y_prob), 4)

    return metrics


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """计算 AUC-ROC"""
    # 按分数降序排序
    desc_score_indices = np.argsort(-y_score)
    y_true = y_true[desc_score_indices]

    # 计算 TPR 和 FPR
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tps = np.cumsum(y_true == 1)
    fps = np.cumsum(y_true == 0)

    tpr = tps / n_pos
    fpr = fps / n_neg

    # 梯形积分
    auc = np.trapz(tpr, fpr)
    return abs(auc)


def compute_repair_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    计算代码修复的评估指标

    Args:
        predictions: 预测的修复代码列表
        references: 参考的正确代码列表

    Returns:
        包含各项指标的字典
    """
    assert len(predictions) == len(references), "预测和参考数量必须一致"

    n = len(predictions)
    exact_match = 0
    bleu_scores = []

    for pred, ref in zip(predictions, references):
        # Exact Match
        if pred.strip() == ref.strip():
            exact_match += 1

        # BLEU-4
        bleu = compute_bleu(pred, ref)
        bleu_scores.append(bleu)

    # 语法正确率
    syntax_correct = sum(1 for p in predictions if is_valid_python(p))

    return {
        "exact_match": round(exact_match / n, 4),
        "bleu_4": round(np.mean(bleu_scores), 4),
        "syntax_accuracy": round(syntax_correct / n, 4),
        "num_samples": n,
    }


def compute_bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """
    计算 BLEU 分数

    Args:
        prediction: 预测文本
        reference: 参考文本
        max_n: 最大 n-gram

    Returns:
        BLEU 分数
    """
    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # 计算 n-gram 精度
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = get_ngrams(pred_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)

        if not pred_ngrams:
            precisions.append(0.0)
            continue

        # 裁剪计数
        clipped = 0
        ref_counts = Counter(ref_ngrams)
        for ngram, count in Counter(pred_ngrams).items():
            clipped += min(count, ref_counts.get(ngram, 0))

        precision = clipped / len(pred_ngrams)
        precisions.append(precision)

    # 几何平均
    if any(p == 0 for p in precisions):
        return 0.0

    log_avg = sum(np.log(p) for p in precisions) / len(precisions)
    bleu = np.exp(log_avg)

    # 简洁惩罚
    bp = min(1.0, np.exp(1 - len(ref_tokens) / len(pred_tokens)))
    return bp * bleu


def get_ngrams(tokens: List[str], n: int) -> List[tuple]:
    """提取 n-gram"""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def is_valid_python(code: str) -> bool:
    """检查代码是否是合法的 Python 语法"""
    try:
        compile(code, "<string>", "exec")
        return True
    except SyntaxError:
        return False


def compute_multiclass_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] = None,
) -> Dict[str, float]:
    """
    计算多分类指标

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表

    Returns:
        包含各类别指标和宏平均的字典
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))

    per_class = {}
    total_precision = 0
    total_recall = 0
    total_f1 = 0

    for i, cls in enumerate(classes):
        name = class_names[i] if class_names and i < len(class_names) else f"class_{cls}"
        tp = np.sum((y_pred == cls) & (y_true == cls))
        fp = np.sum((y_pred == cls) & (y_true != cls))
        fn = np.sum((y_pred != cls) & (y_true == cls))

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

        per_class[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        total_precision += p
        total_recall += r
        total_f1 += f1

    n_classes = len(classes)
    return {
        "per_class": per_class,
        "macro_precision": round(total_precision / n_classes, 4),
        "macro_recall": round(total_recall / n_classes, 4),
        "macro_f1": round(total_f1 / n_classes, 4),
        "accuracy": round(np.sum(y_true == y_pred) / len(y_true), 4),
    }
