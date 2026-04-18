---
language:
- zh
task_categories:
- instruction-following
license: cc-by-nc-4.0
size_categories:
- n<1K
tags:
- embodied-ai
- autonomous-driving
- chinese
- robotics
---

# 具身智能 SFT 指令微调数据集

## 数据集简介

基于具身智能评测集构建的指令微调数据，包含 CoT 推理链和多轮对话，支持 Alpaca/ShareGPT/ChatML/OpenAI 格式。注意：本数据集与评测集存在 N-gram 重叠，不可用于评测。

**创建时间**: 2026-04-18
**数据量**: 249 条
**语言**: 中文
**许可证**: cc-by-nc-4.0

## 数据集结构

### 数据量

| 分割 | 数量 |
|------|------|
| train | 249 |


### 类别分布

| 类别 | 数量 |
|------|------|
| data_annotation | 8 |
| motion_planning | 9 |
| rl_training | 8 |
| scene_understanding | 13 |
| sensor_perception | 11 |
| unknown | 200 |


## 使用方法

### 加载数据集

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="data/sft/chatml.jsonl")
print(dataset["train"][0])
```

## 预期用途

用于具身智能领域的 LLM 指令微调（SFT）。

## 超出范围

不可作为独立评测集使用（存在数据污染风险）。

## 数据收集与标注

数据通过以下流程构建：
1. 原始数据生成（CARLA 仿真 / 人工编写）
2. QA 流水线清洗（格式校验 / PII 去除 / 内容安全过滤）
3. 标注一致性验证（IAA: Fleiss' κ ≥ 0.40）
4. 污染检测（13-gram 重叠率 < 30%）

## 引用

```bibtex
@dataset{sft_embodied_2026,
  title = {EmbodiedSFT},
  year = {2026},
  language = {zh},
  license = {cc-by-nc-4.0},
  note = {Simulated dataset for embodied AI research}
}
```
