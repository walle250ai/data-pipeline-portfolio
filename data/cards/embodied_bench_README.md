---
language:
- zh
task_categories:
- multiple-choice-qa
license: cc-by-4.0
size_categories:
- n<1K
tags:
- embodied-ai
- autonomous-driving
- chinese
- robotics
---

# 具身智能场景理解评测集

## 数据集简介

面向机器人与自动驾驶的单项选择题评测集，覆盖场景理解、运动规划、传感器感知、强化学习训练、数据标注五个核心类别，共三个难度等级。

**创建时间**: 2026-04-18
**数据量**: 15 条
**语言**: 中文
**许可证**: cc-by-4.0

## 数据集结构

### 数据量

| 分割 | 数量 |
|------|------|
| train | 15 |


### 类别分布

| 类别 | 数量 |
|------|------|
| data_annotation | 3 |
| motion_planning | 3 |
| rl_training | 3 |
| scene_understanding | 3 |
| sensor_perception | 3 |

### 难度分布

| 难度 | 数量 |
|------|------|
| easy | 4 |
| medium | 7 |
| hard | 4 |


## 使用方法

### 加载数据集

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="../opencompass/data/embodied_bench/embodied_bench.jsonl")
print(dataset["train"][0])
```

## 预期用途

用于评估大语言模型在具身智能领域的知识掌握程度。

## 超出范围

不适用于连续控制任务或真实机器人部署评估。

## 数据收集与标注

数据通过以下流程构建：
1. 原始数据生成（CARLA 仿真 / 人工编写）
2. QA 流水线清洗（格式校验 / PII 去除 / 内容安全过滤）
3. 标注一致性验证（IAA: Fleiss' κ ≥ 0.40）
4. 污染检测（13-gram 重叠率 < 30%）

## 引用

```bibtex
@dataset{embodied_bench_2026,
  title = {EmbodiedBench},
  year = {2026},
  language = {zh},
  license = {cc-by-4.0},
  note = {Simulated dataset for embodied AI research}
}
```
