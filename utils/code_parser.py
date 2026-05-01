"""
Code Parser - AST Analysis and Visualization
代码解析工具：将 Python 代码解析为 AST，生成可视化图像，用于 CV 编码器。
"""

import ast
import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
import numpy as np


class CodeParser:
    """
    Python 代码解析器

    支持代码解析、AST 提取、代码结构可视化等功能。
    """

    # AST 节点类型与颜色映射
    NODE_COLORS = {
        "FunctionDef": (70, 130, 180),     # 钢蓝
        "AsyncFunctionDef": (70, 130, 180),
        "ClassDef": (178, 102, 60),         # 棕色
        "If": (220, 120, 60),               # 橙色
        "For": (100, 180, 100),             # 绿色
        "While": (100, 180, 100),
        "Try": (180, 100, 180),             # 紫色
        "Assign": (100, 160, 200),          # 浅蓝
        "Return": (200, 120, 120),          # 浅红
        "Call": (140, 140, 200),            # 淡紫
        "Name": (180, 180, 180),            # 灰色
        "Constant": (120, 200, 120),        # 浅绿
        "BinOp": (200, 180, 100),           # 暗金
        "Compare": (200, 180, 100),
        "Attribute": (160, 160, 200),       # 淡蓝紫
        "Import": (150, 200, 150),          # 淡绿
        "ImportFrom": (150, 200, 150),
        "default": (160, 160, 160),         # 默认灰
    }

    @staticmethod
    def parse_code(code: str) -> ast.AST:
        """解析 Python 代码为 AST"""
        try:
            return ast.parse(code)
        except SyntaxError as e:
            raise ValueError(f"代码语法错误: {e}")

    @staticmethod
    def extract_features(tree: ast.AST) -> Dict:
        """从 AST 提取结构特征"""
        features = {
            "num_functions": 0,
            "num_classes": 0,
            "num_imports": 0,
            "num_control_flow": 0,
            "num_assignments": 0,
            "num_returns": 0,
            "num_calls": 0,
            "max_depth": 0,
            "node_types": {},
        }

        class Visitor(ast.NodeVisitor):
            def __init__(self):
                self.depth = 0

            def visit(self, node):
                self.depth += 1
                features["max_depth"] = max(features["max_depth"], self.depth)

                node_type = type(node).__name__
                features["node_types"][node_type] = features["node_types"].get(node_type, 0) + 1

                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    features["num_functions"] += 1
                elif isinstance(node, ast.ClassDef):
                    features["num_classes"] += 1
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    features["num_imports"] += 1
                elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try)):
                    features["num_control_flow"] += 1
                elif isinstance(node, ast.Assign):
                    features["num_assignments"] += 1
                elif isinstance(node, ast.Return):
                    features["num_returns"] += 1
                elif isinstance(node, ast.Call):
                    features["num_calls"] += 1

                self.generic_visit(node)
                self.depth -= 1

        Visitor().visit(tree)
        return features

    @staticmethod
    def detect_common_bugs(code: str, tree: ast.AST) -> List[Dict]:
        """检测常见代码缺陷"""
        bugs = []

        for node in ast.walk(tree):
            # 检测除零风险
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    bugs.append({
                        "type": "zero_division",
                        "line": node.lineno,
                        "severity": "high",
                        "message": "除以零风险",
                    })

            # 检测未使用变量
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        # 简单检查：变量名以下划线开头可能是未使用
                        if target.id.startswith("_") and target.id != "_":
                            bugs.append({
                                "type": "unused_variable",
                                "line": node.lineno,
                                "severity": "low",
                                "message": f"可能未使用的变量: {target.id}",
                            })

            # 检测 bare except
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bugs.append({
                    "type": "bare_except",
                    "line": node.lineno,
                    "severity": "medium",
                    "message": "使用了裸 except，应指定具体异常类型",
                })

            # 检测 eval 使用
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "eval":
                    bugs.append({
                        "type": "eval_usage",
                        "line": node.lineno,
                        "severity": "high",
                        "message": "使用 eval() 存在安全风险",
                    })

            # 检测 assert 用于生产代码
            if isinstance(node, ast.Assert):
                bugs.append({
                    "type": "assert_in_production",
                    "line": node.lineno,
                    "severity": "medium",
                    "message": "assert 语句在生产环境中可能被跳过",
                })

        return bugs

    @staticmethod
    def code_to_ast_image(
        code: str,
        image_size: Tuple[int, int] = (224, 224),
        bg_color: Tuple[int, int, int] = (25, 25, 35),
    ) -> Image.Image:
        """
        将代码的 AST 渲染为可视化图像

        Args:
            code: Python 代码字符串
            image_size: 输出图像尺寸
            bg_color: 背景颜色

        Returns:
            AST 可视化图像
        """
        tree = CodeParser.parse_code(code)
        nodes = []

        class CollectNodes(ast.NodeVisitor):
            def __init__(self):
                self.depth = 0

            def visit(self, node):
                self.depth += 1
                nodes.append((type(node).__name__, self.depth))
                self.generic_visit(node)
                self.depth -= 1

        CollectNodes().visit(tree)

        # 创建图像
        img = Image.new("RGB", image_size, bg_color)
        draw = ImageDraw.Draw(img)

        if not nodes:
            return img

        # 计算布局
        max_depth = max(d for _, d in nodes) if nodes else 1
        node_count = len(nodes)
        if node_count == 0:
            return img

        # 绘制节点和连线
        x_step = image_size[0] / (max_depth + 1)
        y_step = image_size[1] / (node_count + 1)

        positions = []
        for i, (node_type, depth) in enumerate(nodes):
            x = int(x_step * depth)
            y = int(y_step * (i + 1))
            positions.append((x, y))

            # 获取颜色
            color = CodeParser.NODE_COLORS.get(
                node_type, CodeParser.NODE_COLORS["default"]
            )

            # 绘制节点（圆形）
            radius = 4
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=color,
            )

            # 绘制连线到父节点
            if i > 0 and depth > nodes[i - 1][1]:
                px, py = positions[i - 1]
                draw.line([px, py, x, y], fill=(80, 80, 100), width=1)

        return img

    @staticmethod
    def complexity_score(code: str) -> float:
        """计算代码复杂度评分 (0-1, 越高越复杂)"""
        tree = CodeParser.parse_code(code)
        features = CodeParser.extract_features(tree)

        score = (
            features["num_control_flow"] * 0.3
            + features["num_functions"] * 0.1
            + features["max_depth"] * 0.2
            + min(features["num_calls"], 10) * 0.1
            + min(len(features["node_types"]), 15) * 0.1
        )
        return min(score / 10.0, 1.0)


def code_to_ast_image(code: str, size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """便捷函数：代码转 AST 图像"""
    return CodeParser.code_to_ast_image(code, image_size=size)


def prepare_dataset(raw_dir: str, processed_dir: str):
    """
    数据预处理流水线

    读取原始数据，解析代码生成 AST 图像，保存预处理结果。

    Args:
        raw_dir: 原始数据目录
        processed_dir: 预处理输出目录
    """
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)

    # 创建 AST 图像目录
    ast_dir = processed_path / "ast_images"
    ast_dir.mkdir(exist_ok=True)

    all_samples = []

    # 遍历原始数据文件
    for json_file in raw_path.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = data if isinstance(data, list) else [data]

        for sample in samples:
            sample_id = sample.get("id", hashlib.md5(
                sample["source_code"].encode()
            ).hexdigest()[:12])

            # 生成 AST 图像
            try:
                ast_image = CodeParser.code_to_ast_image(sample["source_code"])
                image_path = ast_dir / f"{sample_id}.png"
                ast_image.save(image_path)

                # 提取结构特征
                tree = CodeParser.parse_code(sample["source_code"])
                features = CodeParser.extract_features(tree)

                all_samples.append({
                    "id": sample_id,
                    "source_code": sample["source_code"],
                    "has_bug": sample.get("has_bug", False),
                    "bug_type": sample.get("bug_type", "unknown"),
                    "fixed_code": sample.get("fixed_code", ""),
                    "description": sample.get("description", ""),
                    "ast_image_path": str(image_path),
                    "structural_features": features,
                })
            except Exception as e:
                print(f"处理样本 {sample_id} 时出错: {e}")
                continue

    # 保存处理后的数据
    output_file = processed_path / "dataset.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)

    print(f"预处理完成: {len(all_samples)} 个样本已保存至 {output_file}")
    return all_samples
