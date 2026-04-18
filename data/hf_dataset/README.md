---
language:
- zh
task_categories:
- text-classification
task_ids:
- multi-class-classification
tags:
- autonomous-driving
- embodied-ai
- carla-simulation
- chinese
size_categories:
- 1K<n<10K
license: mit
---

# CARLA 自动驾驶场景动作分类数据集

## 数据集说明

本数据集包含 1000 条自动驾驶场景描述，每条记录对应一个场景图像（CARLA 仿真）
及其对应的推荐驾驶动作标签。数据用于训练和评估自动驾驶场景理解模型。

**创建时间**: 2026-04-18

## 数据集结构

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| id | string | 样本唯一 ID（格式：mm_XXXXX）|
| scene | ClassLabel | 场景类型（8类） |
| scene_cn | string | 场景中文名 |
| weather | string | 天气条件 |
| obstacle | string | 前方障碍物类型 |
| description | string | 场景自然语言描述 |
| difficulty | ClassLabel | 难度（easy/medium/hard）|
| image_path | string | 对应图像的相对路径 |
| label | ClassLabel | 推荐动作标签（5类） |

### 数据分割

| 分割 | 样本数 |
|------|--------|
| train | 800 |
| validation | 100 |
| test | 100 |
| **总计** | **1000** |

### 标签分布（训练集）

| 标签 | 数量 | 占比 |
|------|------|------|
| go_straight | 201 | 25.1% |
| turn_left | 89 | 11.1% |
| turn_right | 55 | 6.9% |
| slow_down | 258 | 32.2% |
| stop | 197 | 24.6% |

### 场景类型

intersection, highway, parking, tunnel, rainy_road, night_street, construction, school_zone

## 使用方法

```python
from datasets import load_from_disk

dataset = load_from_disk("data/hf_dataset")
train = dataset["train"]

# 基本使用
print(train[0])
print(train.features)

# 过滤困难样本
hard_samples = train.filter(lambda x: x["difficulty"] == 2)

# 转为 pandas
df = train.to_pandas()
```

## 数据来源

数据由 CARLA 仿真环境自动生成，包含 8 种城市道路场景、
6 种天气条件、6 种障碍物类型的组合，共 8 × 6 × 6 种场景组合。

## 标注说明

标注采用半自动流水线：
1. 规则引擎根据场景参数生成初始标签
2. 3 名标注员交叉验证（Fleiss' κ ≈ 0.55，中等一致性）
3. 人工审核低置信度样本

## 引用

如使用本数据集，请引用：
```
@dataset{carla_driving_action_2026,
  title={CARLA Driving Action Classification Dataset},
  year={2026},
  note={Simulated dataset for autonomous driving research}
}
```
