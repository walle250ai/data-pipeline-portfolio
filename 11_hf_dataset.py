"""
11_hf_dataset.py — 将数据集转换为 HuggingFace Datasets 格式

功能：
  1. 加载多模态数据（metadata.jsonl + IAA 标注）
  2. 构建 DatasetDict（train / val / test）
  3. 保存为 Arrow 格式（datasets 标准）
  4. 生成 dataset_card.md（HuggingFace 规范）
  5. 演示 filter / map / shuffle 等常用操作

输出：
  data/hf_dataset/          — Arrow 格式数据集目录
  data/hf_dataset/README.md — Dataset Card

用法：
  python 11_hf_dataset.py
  python 11_hf_dataset.py --demo   # 演示常用操作
"""
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

from datasets import Dataset, DatasetDict, Features, Value, ClassLabel, Sequence


SPLIT_INDEX_PATH = "data/multimodal/packed/split_index.json"
META_PATH = "data/multimodal/metadata.jsonl"
OUT_DIR = Path("data/hf_dataset")

LABELS = ["go_straight", "turn_left", "turn_right", "slow_down", "stop"]
SCENES = ["intersection", "highway", "parking", "tunnel",
          "rainy_road", "night_street", "construction", "school_zone"]

# Action → 5类标签映射（与 IAA 脚本保持一致）
ACTION_MAP = {
    "直行": "go_straight", "左转": "turn_left", "右转": "turn_right",
    "保持车道": "go_straight", "变道左": "turn_left", "变道右": "turn_right",
    "减速": "slow_down", "停车": "stop", "减速慢行": "slow_down",
    "减速至30": "slow_down", "紧急停车": "stop", "靠边停车": "stop",
    "保持速度": "go_straight", "保持距离": "slow_down",
    "开灯": "go_straight", "开远光": "go_straight", "开近光": "go_straight",
    "开雨刮": "go_straight", "倒车入库": "stop", "前进入库": "stop",
    "驶出": "go_straight", "寻找车位": "slow_down",
    "按指示绕行": "turn_left", "停车等待": "stop", "掉头": "turn_left",
    "礼让行人": "slow_down", "缓慢通过": "slow_down", "减速通过": "slow_down",
    "停车观察": "stop",
}


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def records_to_hf_dict(records: list[dict]) -> dict:
    """将 list[dict] 转换为 HuggingFace datasets 所需的 column-oriented dict。"""
    return {
        "id": [r["id"] for r in records],
        "scene": [r["scene"] for r in records],
        "scene_cn": [r.get("scene_cn", "") for r in records],
        "weather": [r.get("weather", "") for r in records],
        "obstacle": [r.get("obstacle", "") for r in records],
        "description": [r.get("description", "") for r in records],
        "difficulty": [r.get("difficulty", "medium") for r in records],
        "image_path": [r.get("image_path", "") for r in records],
        "label": [ACTION_MAP.get(r.get("action", ""), "go_straight") for r in records],
    }


def build_dataset_dict() -> DatasetDict:
    """从 split_index.json + metadata 构建 DatasetDict。"""
    all_records = load_jsonl(META_PATH)
    id_to_rec = {r["id"]: r for r in all_records}

    if Path(SPLIT_INDEX_PATH).exists():
        with open(SPLIT_INDEX_PATH) as f:
            index = json.load(f)
        # 按 shard 文件名推断 split 范围，这里直接用 metadata 的顺序分割
        total = len(all_records)
        n_train = int(total * 0.8)
        n_val = int(total * 0.1)
        splits = {
            "train": all_records[:n_train],
            "validation": all_records[n_train: n_train + n_val],
            "test": all_records[n_train + n_val:],
        }
    else:
        total = len(all_records)
        n_train = int(total * 0.8)
        n_val = int(total * 0.1)
        splits = {
            "train": all_records[:n_train],
            "validation": all_records[n_train: n_train + n_val],
            "test": all_records[n_train + n_val:],
        }

    # 定义特征（schema）
    features = Features({
        "id":          Value("string"),
        "scene":       ClassLabel(names=SCENES),
        "scene_cn":    Value("string"),
        "weather":     Value("string"),
        "obstacle":    Value("string"),
        "description": Value("string"),
        "difficulty":  ClassLabel(names=["easy", "medium", "hard"]),
        "image_path":  Value("string"),
        "label":       ClassLabel(names=LABELS),
    })

    dataset_dict = {}
    for split_name, recs in splits.items():
        data = records_to_hf_dict(recs)
        dataset_dict[split_name] = Dataset.from_dict(data, features=features)

    return DatasetDict(dataset_dict)


def demo_operations(ds: DatasetDict):
    """演示 HuggingFace datasets 常用操作。"""
    train = ds["train"]

    print(f"\n── 常用操作演示 ──────────────────────────────────────")

    # filter
    hard = train.filter(lambda x: x["difficulty"] == 2)  # 2 = "hard"
    print(f"  filter(difficulty=='hard'):  {len(hard)} 条")

    # map：添加描述长度字段
    with_len = train.map(lambda x: {"desc_len": len(x["description"])},
                         desc="添加 desc_len")
    avg_len = sum(with_len["desc_len"]) / len(with_len)
    print(f"  map(添加描述长度):  平均 {avg_len:.0f} 字符")

    # shuffle + select
    shuffled = train.shuffle(seed=42).select(range(5))
    print(f"  shuffle().select(5):  {[s['id'] for s in shuffled]}")

    # value_counts（用 Counter 模拟）
    label_cnt = Counter(train["label"])
    print(f"  标签分布（数字索引）:  {dict(label_cnt)}")
    label_names = ds["train"].features["label"].names
    print(f"  标签名称:  {label_names}")

    # 转为 pandas
    try:
        df = train.select(range(10)).to_pandas()
        print(f"  to_pandas() 前10条:  shape={df.shape},  列={list(df.columns)}")
    except ImportError:
        print("  to_pandas(): 需要 pandas（已跳过）")

    print(f"──────────────────────────────────────────────────────")


def generate_dataset_card(ds: DatasetDict, out_path: Path):
    """生成符合 HuggingFace 规范的 dataset_card.md。"""
    train = ds["train"]
    total = sum(len(ds[s]) for s in ds)
    label_names = train.features["label"].names

    label_dist = Counter(train["label"])
    label_rows = "\n".join(
        f"| {label_names[idx]} | {cnt} | {cnt/len(train)*100:.1f}% |"
        for idx, cnt in sorted(label_dist.items())
    )

    card = f"""---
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

本数据集包含 {total} 条自动驾驶场景描述，每条记录对应一个场景图像（CARLA 仿真）
及其对应的推荐驾驶动作标签。数据用于训练和评估自动驾驶场景理解模型。

**创建时间**: {datetime.now().strftime('%Y-%m-%d')}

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
| train | {len(ds['train'])} |
| validation | {len(ds['validation'])} |
| test | {len(ds['test'])} |
| **总计** | **{total}** |

### 标签分布（训练集）

| 标签 | 数量 | 占比 |
|------|------|------|
{label_rows}

### 场景类型

{', '.join(SCENES)}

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
6 种天气条件、6 种障碍物类型的组合，共 {len(SCENES)} × 6 × 6 种场景组合。

## 标注说明

标注采用半自动流水线：
1. 规则引擎根据场景参数生成初始标签
2. 3 名标注员交叉验证（Fleiss' κ ≈ 0.55，中等一致性）
3. 人工审核低置信度样本

## 引用

如使用本数据集，请引用：
```
@dataset{{carla_driving_action_2026,
  title={{CARLA Driving Action Classification Dataset}},
  year={{2026}},
  note={{Simulated dataset for autonomous driving research}}
}}
```
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(card)
    print(f"Dataset Card: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="演示常用操作")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("构建 DatasetDict ...")
    ds = build_dataset_dict()

    for split, d in ds.items():
        print(f"  {split}: {len(d)} 条  features={list(d.features.keys())}")

    # 保存为 Arrow 格式
    ds.save_to_disk(str(out_dir))
    print(f"\n数据集已保存: {out_dir}")

    # 验证可以重新加载
    from datasets import load_from_disk
    ds2 = load_from_disk(str(out_dir))
    print(f"重新加载验证: train={len(ds2['train'])}  val={len(ds2['validation'])}  test={len(ds2['test'])}")

    # Dataset Card
    generate_dataset_card(ds, out_dir / "README.md")

    # 演示操作
    if args.demo:
        demo_operations(ds)

    # 打印摘要
    print(f"\n{'='*52}")
    print(f"  HuggingFace Datasets 格式转换完成")
    print(f"{'='*52}")
    print(f"  保存路径:  {out_dir}")
    print(f"  总样本数:  {sum(len(ds[s]) for s in ds)}")
    print(f"  标签类型:  {ds['train'].features['label']}")
    print(f"  场景类型:  {ds['train'].features['scene']}")
    print(f"\n  加载方式:")
    print(f"  from datasets import load_from_disk")
    print(f"  ds = load_from_disk('{out_dir}')")
    print(f"{'='*52}")


if __name__ == "__main__":
    main()
