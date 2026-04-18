"""
18_data_card.py — 数据卡片自动生成

符合 HuggingFace / Croissant 规范的数据卡片，
自动从各数据集文件读取统计信息后生成：
  - README.md（Markdown，HuggingFace 格式）
  - data_card.html（HTML 可视化版本）
  - croissant.json（机器可读的元数据，Google Croissant 规范）

覆盖数据集：
  1. 具身智能评测集（embodied_bench）
  2. CARLA 多模态场景数据集
  3. SFT 指令微调数据集
  4. 合并标注数据集（merged_dataset）

用法：
  python 18_data_card.py
  python 18_data_card.py --dataset embodied_bench  # 只生成指定数据集卡片
"""
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

OUT_DIR = Path("data/cards")

DATASET_CONFIGS = {
    "embodied_bench": {
        "path": "../opencompass/data/embodied_bench/embodied_bench.jsonl",
        "name": "具身智能场景理解评测集",
        "name_en": "EmbodiedBench",
        "task": "multiple-choice-qa",
        "language": "zh",
        "license": "cc-by-4.0",
        "description": (
            "面向机器人与自动驾驶的单项选择题评测集，覆盖场景理解、"
            "运动规划、传感器感知、强化学习训练、数据标注五个核心类别，"
            "共三个难度等级。"
        ),
        "intended_use": "用于评估大语言模型在具身智能领域的知识掌握程度。",
        "out_of_scope": "不适用于连续控制任务或真实机器人部署评估。",
    },
    "carla_multimodal": {
        "path": "data/multimodal/metadata.jsonl",
        "name": "CARLA 自动驾驶多模态场景数据集",
        "name_en": "CARLA-MultiModal-Driving",
        "task": "text-classification",
        "language": "zh",
        "license": "mit",
        "description": (
            "基于 CARLA 仿真环境生成的自动驾驶场景数据集，"
            "包含 8 种城市场景、6 种天气条件、6 种障碍物类型的组合，"
            "每条记录含场景图像（224×224）和自然语言描述。"
        ),
        "intended_use": "用于训练自动驾驶场景理解和动作预测模型。",
        "out_of_scope": "不代表真实道路分布，仅用于仿真研究。",
    },
    "sft_embodied": {
        "path": "data/sft/chatml.jsonl",
        "name": "具身智能 SFT 指令微调数据集",
        "name_en": "EmbodiedSFT",
        "task": "instruction-following",
        "language": "zh",
        "license": "cc-by-nc-4.0",
        "description": (
            "基于具身智能评测集构建的指令微调数据，"
            "包含 CoT 推理链和多轮对话，支持 Alpaca/ShareGPT/ChatML/OpenAI 格式。"
            "注意：本数据集与评测集存在 N-gram 重叠，不可用于评测。"
        ),
        "intended_use": "用于具身智能领域的 LLM 指令微调（SFT）。",
        "out_of_scope": "不可作为独立评测集使用（存在数据污染风险）。",
    },
    "merged_annotation": {
        "path": "data/multimodal/merged_dataset.jsonl",
        "name": "合并标注数据集（数据飞轮输出）",
        "name_en": "MergedAnnotation-Flywheel",
        "task": "text-classification",
        "language": "zh",
        "license": "mit",
        "description": (
            "经过 3 轮数据飞轮迭代后的合并标注数据集，"
            "包含自动标注（置信度 ≥ 0.75）和人工审核标注，"
            "标注一致性 Fleiss' κ ≈ 0.55。"
        ),
        "intended_use": "用于自动驾驶动作分类模型的训练。",
        "out_of_scope": "人工审核样本比例较低（~15%），高精度任务需补充标注。",
    },
}


def load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    records = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_dataset_stats(records: list[dict], dataset_key: str) -> dict:
    """计算数据集统计信息。"""
    stats = {"count": len(records)}
    if not records:
        return stats

    # 根据数据集类型计算不同统计
    if dataset_key in ("embodied_bench",):
        cats = Counter(r.get("category", "") for r in records)
        diffs = Counter(r.get("difficulty", "") for r in records)
        stats["categories"] = dict(cats)
        stats["difficulties"] = dict(diffs)
        stats["avg_question_len"] = round(
            sum(len(r.get("question", "")) for r in records) / len(records), 1)

    elif dataset_key in ("carla_multimodal",):
        scenes = Counter(r.get("scene", "") for r in records)
        weathers = Counter(r.get("weather", "") for r in records)
        diffs = Counter(r.get("difficulty", "") for r in records)
        stats["scenes"] = dict(scenes)
        stats["weathers"] = dict(weathers)
        stats["difficulties"] = dict(diffs)
        stats["image_size"] = "224×224"
        stats["avg_desc_len"] = round(
            sum(len(r.get("description", "")) for r in records) / len(records), 1)

    elif dataset_key == "sft_embodied":
        # ChatML 格式
        lengths = []
        for r in records:
            msgs = r.get("messages", [])
            assistant = next(
                (m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            lengths.append(len(assistant))
        stats["avg_output_len"] = round(sum(lengths) / len(lengths), 1) if lengths else 0
        cats = Counter(r.get("metadata", {}).get("category", "unknown") for r in records)
        stats["categories"] = dict(cats)
        stats["format"] = "ChatML"

    elif dataset_key == "merged_annotation":
        sources = Counter(r.get("label_source", "") for r in records)
        diffs = Counter(r.get("difficulty", "") for r in records)
        stats["label_sources"] = dict(sources)
        stats["difficulties"] = dict(diffs)
        labels = Counter(r.get("final_label", "") for r in records)
        stats["label_dist"] = dict(labels)

    return stats


def generate_readme(cfg: dict, stats: dict, dataset_key: str) -> str:
    """生成 HuggingFace 格式的 README.md。"""
    name = cfg["name"]
    name_en = cfg["name_en"]
    desc = cfg["description"]
    task = cfg["task"]
    lang = cfg["language"]
    license_ = cfg["license"]
    count = stats.get("count", 0)

    # YAML frontmatter
    size_cat = "n<1K" if count < 1000 else "1K<n<10K" if count < 10000 else "10K<n<100K"

    frontmatter = f"""---
language:
- {lang}
task_categories:
- {task}
license: {license_}
size_categories:
- {size_cat}
tags:
- embodied-ai
- autonomous-driving
- chinese
- robotics
---
"""
    # 统计表格
    stats_section = ""
    if "categories" in stats:
        stats_section += "\n### 类别分布\n\n| 类别 | 数量 |\n|------|------|\n"
        for cat, cnt in sorted(stats["categories"].items()):
            stats_section += f"| {cat} | {cnt} |\n"

    if "difficulties" in stats:
        stats_section += "\n### 难度分布\n\n| 难度 | 数量 |\n|------|------|\n"
        for diff in ["easy", "medium", "hard"]:
            cnt = stats["difficulties"].get(diff, 0)
            stats_section += f"| {diff} | {cnt} |\n"

    if "label_sources" in stats:
        stats_section += "\n### 标注来源\n\n| 来源 | 数量 |\n|------|------|\n"
        for src, cnt in stats["label_sources"].items():
            stats_section += f"| {src} | {cnt} |\n"

    # 加载示例
    load_example = f"""```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="{cfg['path']}")
print(dataset["train"][0])
```"""

    return f"""{frontmatter}
# {name}

## 数据集简介

{desc}

**创建时间**: {datetime.now().strftime('%Y-%m-%d')}
**数据量**: {count} 条
**语言**: {'中文' if lang == 'zh' else 'English'}
**许可证**: {license_}

## 数据集结构

### 数据量

| 分割 | 数量 |
|------|------|
| train | {count} |

{stats_section}

## 使用方法

### 加载数据集

{load_example}

## 预期用途

{cfg['intended_use']}

## 超出范围

{cfg['out_of_scope']}

## 数据收集与标注

数据通过以下流程构建：
1. 原始数据生成（CARLA 仿真 / 人工编写）
2. QA 流水线清洗（格式校验 / PII 去除 / 内容安全过滤）
3. 标注一致性验证（IAA: Fleiss' κ ≥ 0.40）
4. 污染检测（13-gram 重叠率 < 30%）

## 引用

```bibtex
@dataset{{{dataset_key}_2026,
  title = {{{name_en}}},
  year = {{2026}},
  language = {{{lang}}},
  license = {{{license_}}},
  note = {{Simulated dataset for embodied AI research}}
}}
```
"""


def generate_croissant(cfg: dict, stats: dict, dataset_key: str) -> dict:
    """生成 Google Croissant 格式的机器可读元数据。"""
    return {
        "@context": {"@vocab": "https://schema.org/", "cr": "http://mlcommons.org/croissant/"},
        "@type": "cr:Dataset",
        "name": cfg["name_en"],
        "description": cfg["description"],
        "license": cfg["license"],
        "inLanguage": cfg["language"],
        "dateCreated": datetime.now().strftime("%Y-%m-%d"),
        "cr:recordSet": [
            {
                "@type": "cr:RecordSet",
                "name": "train",
                "description": f"{cfg['name']} 训练集",
                "cr:field": [
                    {"@type": "cr:Field", "name": "id", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "text", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "label", "dataType": "sc:Text"},
                ],
            }
        ],
        "cr:statistics": {
            "totalExamples": stats.get("count", 0),
            "features": list(stats.keys()),
        },
    }


def generate_html_card(all_datasets: dict) -> str:
    """生成整合所有数据集的 HTML 卡片页面。"""
    dataset_cards = ""
    for key, (cfg, stats) in all_datasets.items():
        count = stats.get("count", 0)
        # 统计概览
        stat_items = ""
        for k, v in stats.items():
            if k == "count":
                continue
            if isinstance(v, dict):
                top = sorted(v.items(), key=lambda x: -x[1])[:3]
                v_str = " / ".join(f"{k_}:{n}" for k_, n in top)
            else:
                v_str = str(v)
            stat_items += f"<li><b>{k}</b>: {v_str}</li>"

        dataset_cards += f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:start">
            <div>
              <h3 style="margin:0 0 6px;color:#2c3e50">{cfg['name']}</h3>
              <span style="font-size:.8em;color:#888">{cfg['name_en']} · {cfg['license']} · {cfg['language']}</span>
            </div>
            <div style="background:#3498db;color:white;border-radius:8px;padding:8px 16px;text-align:center">
              <div style="font-size:1.5em;font-weight:bold">{count}</div>
              <div style="font-size:.75em">条记录</div>
            </div>
          </div>
          <p style="color:#555;margin:12px 0;font-size:.9em">{cfg['description']}</p>
          <ul style="color:#666;font-size:.85em;margin:0;padding-left:20px">{stat_items}</ul>
          <p style="color:#e67e22;font-size:.82em;margin:10px 0 0;border-top:1px solid #eee;padding-top:8px">
            ⚠ 超出范围：{cfg['out_of_scope']}
          </p>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据集卡片</title>
<style>
body{{font-family:"PingFang SC","Microsoft YaHei",sans-serif;padding:24px;background:#f8f9fa;color:#333;max-width:900px;margin:0 auto}}
h1{{color:#2c3e50}}h2{{color:#34495e;border-left:4px solid #e67e22;padding-left:10px;font-size:1.1em}}
.card{{background:white;border-radius:12px;padding:20px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
</style></head><body>
<h1>数据集卡片汇总</h1>
<p style="color:#888">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')} | 数据集总数: {len(all_datasets)}</p>
<div class="card">
<h2>数据集列表</h2>
<ul>{"".join(f"<li><b>{v[0]['name']}</b>（{v[1].get('count',0)} 条）</li>" for v in all_datasets.values())}</ul>
</div>
{dataset_cards}
</body></html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all",
                        choices=["all"] + list(DATASET_CONFIGS.keys()))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets_to_process = (
        list(DATASET_CONFIGS.keys()) if args.dataset == "all"
        else [args.dataset]
    )

    all_datasets = {}
    for key in datasets_to_process:
        cfg = DATASET_CONFIGS[key]
        records = load_jsonl(cfg["path"])
        stats = compute_dataset_stats(records, key)
        all_datasets[key] = (cfg, stats)

        # 生成 README.md
        readme = generate_readme(cfg, stats, key)
        readme_path = OUT_DIR / f"{key}_README.md"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme)

        # 生成 Croissant JSON
        croissant = generate_croissant(cfg, stats, key)
        croissant_path = OUT_DIR / f"{key}_croissant.json"
        with open(croissant_path, "w", encoding="utf-8") as f:
            json.dump(croissant, f, ensure_ascii=False, indent=2)

        print(f"  [{key}]  {stats['count']} 条  "
              f"→ {readme_path.name} + {croissant_path.name}")

    # 生成整合 HTML 卡片
    html = generate_html_card(all_datasets)
    html_path = OUT_DIR / "data_cards.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n{'='*52}")
    print(f"  数据卡片生成完成")
    print(f"{'='*52}")
    print(f"  覆盖数据集:  {len(all_datasets)} 个")
    print(f"  输出目录:    {OUT_DIR}")
    print(f"  HTML 卡片:   {html_path}")
    for key in datasets_to_process:
        print(f"    {key}_README.md")
        print(f"    {key}_croissant.json")
    print(f"{'='*52}")


if __name__ == "__main__":
    main()
