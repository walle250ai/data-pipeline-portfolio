---
language:
- zh
task_categories:
- text-classification
license: mit
size_categories:
- n<1K
tags:
- embodied-ai
- autonomous-driving
- chinese
- robotics
---

# 合并标注数据集（数据飞轮输出）

## 数据集简介

经过 3 轮数据飞轮迭代后的合并标注数据集，包含自动标注（置信度 ≥ 0.75）和人工审核标注，标注一致性 Fleiss' κ ≈ 0.55。

**创建时间**: 2026-04-18
**数据量**: 343 条
**语言**: 中文
**许可证**: mit

## 数据集结构

### 数据量

| 分割 | 数量 |
|------|------|
| train | 343 |


### 难度分布

| 难度 | 数量 |
|------|------|
| easy | 255 |
| medium | 60 |
| hard | 28 |

### 标注来源

| 来源 | 数量 |
|------|------|
| auto | 293 |
| human_reviewed | 50 |


## 使用方法

### 加载数据集

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="data/multimodal/merged_dataset.jsonl")
print(dataset["train"][0])
```

## 预期用途

用于自动驾驶动作分类模型的训练。

## 超出范围

人工审核样本比例较低（~15%），高精度任务需补充标注。

## 数据收集与标注

数据通过以下流程构建：
1. 原始数据生成（CARLA 仿真 / 人工编写）
2. QA 流水线清洗（格式校验 / PII 去除 / 内容安全过滤）
3. 标注一致性验证（IAA: Fleiss' κ ≥ 0.40）
4. 污染检测（13-gram 重叠率 < 30%）

## 引用

```bibtex
@dataset{merged_annotation_2026,
  title = {MergedAnnotation-Flywheel},
  year = {2026},
  language = {zh},
  license = {mit},
  note = {Simulated dataset for embodied AI research}
}
```
