---
language:
- zh
task_categories:
- text-classification
license: mit
size_categories:
- 1K<n<10K
tags:
- embodied-ai
- autonomous-driving
- chinese
- robotics
---

# CARLA 自动驾驶多模态场景数据集

## 数据集简介

基于 CARLA 仿真环境生成的自动驾驶场景数据集，包含 8 种城市场景、6 种天气条件、6 种障碍物类型的组合，每条记录含场景图像（224×224）和自然语言描述。

**创建时间**: 2026-04-18
**数据量**: 1000 条
**语言**: 中文
**许可证**: mit

## 数据集结构

### 数据量

| 分割 | 数量 |
|------|------|
| train | 1000 |


### 难度分布

| 难度 | 数量 |
|------|------|
| easy | 384 |
| medium | 423 |
| hard | 193 |


## 使用方法

### 加载数据集

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="data/multimodal/metadata.jsonl")
print(dataset["train"][0])
```

## 预期用途

用于训练自动驾驶场景理解和动作预测模型。

## 超出范围

不代表真实道路分布，仅用于仿真研究。

## 数据收集与标注

数据通过以下流程构建：
1. 原始数据生成（CARLA 仿真 / 人工编写）
2. QA 流水线清洗（格式校验 / PII 去除 / 内容安全过滤）
3. 标注一致性验证（IAA: Fleiss' κ ≥ 0.40）
4. 污染检测（13-gram 重叠率 < 30%）

## 引用

```bibtex
@dataset{carla_multimodal_2026,
  title = {CARLA-MultiModal-Driving},
  year = {2026},
  language = {zh},
  license = {mit},
  note = {Simulated dataset for embodied AI research}
}
```
