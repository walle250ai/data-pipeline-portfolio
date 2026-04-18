"""
data_toolkit.py — 统一 CLI 工具集入口

涵盖 Week 1-4 全部工具：
  数据处理:   convert / validate / dedup / stats
  质量控制:   pii / safety / qa
  多模态:     gen-mock / pack / unpack
  主动学习:   active-learn / flywheel
  评测:       opencompass (调用 run.py)

用法:
  python data_toolkit.py <command> [options]
  python data_toolkit.py --help
  python data_toolkit.py qa --help

示例:
  python data_toolkit.py convert --input data/raw/carla_annotated.jsonl
  python data_toolkit.py dedup   --input data/processed/clean.jsonl
  python data_toolkit.py pack    --shard-size 500
  python data_toolkit.py active-learn --budget 50
  python data_toolkit.py flywheel --rounds 3
  python data_toolkit.py status         # 显示所有数据文件状态
"""
import sys
import argparse
import subprocess
from pathlib import Path

PYTHON = sys.executable

# ── 命令注册表 ────────────────────────────────────────────────
COMMANDS = {
    # ── Week 1 ──
    "convert": {
        "script": "01_format_convert.py",
        "desc": "Label Studio JSONL → 清洗格式（JSONL + Parquet）",
        "extra_args": True,
    },
    "validate": {
        "script": "02_validate.py",
        "desc": "数据字段校验（图像URL、标签合法性）",
        "extra_args": True,
    },
    "dedup": {
        "script": "03_dedup.py",
        "desc": "精确（SHA256）+ 近似（MinHash）去重",
        "extra_args": True,
    },
    "stats": {
        "script": "04_stats.py",
        "desc": "标签分布、缺失率、标注时长统计",
        "extra_args": True,
    },
    # ── Week 2 ──
    "pii": {
        "script": "05_pii_detect.py",
        "desc": "PII 检测与匿名化（手机号、身份证、姓名）",
        "extra_args": True,
    },
    "safety": {
        "script": "06_content_safety.py",
        "desc": "内容安全检测（暴力/色情/仇恨/隐私）",
        "extra_args": True,
    },
    "qa": {
        "script": "qa_pipeline.py",
        "desc": "完整 QA 流水线（convert→validate→dedup→pii→safety）",
        "extra_args": True,
    },
    # ── Week 4 ──
    "gen-mock": {
        "script": "gen_multimodal_mock.py",
        "desc": "生成模拟多模态数据集（CARLA 场景图像+文本）",
        "extra_args": True,
    },
    "pack": {
        "script": "07_webdataset_pack.py",
        "desc": "打包多模态数据为 WebDataset (.tar) 格式",
        "extra_args": True,
    },
    "unpack": {
        "script": "07_webdataset_unpack.py",
        "desc": "流式验证 WebDataset shard，统计数据质量",
        "extra_args": True,
    },
    "active-learn": {
        "script": "08_active_learn.py",
        "desc": "主动学习采样（不确定性 + 多样性）",
        "extra_args": True,
    },
    "flywheel": {
        "script": "09_data_flywheel.py",
        "desc": "数据飞轮：半自动标注 → 人工审核 → 迭代合并",
        "extra_args": True,
    },
    # ── Week 5 ──
    "iaa": {
        "script": "10_iaa_metrics.py",
        "desc": "标注一致性评估（Cohen / Fleiss / Krippendorff）",
        "extra_args": True,
    },
    "hf-dataset": {
        "script": "11_hf_dataset.py",
        "desc": "转换为 HuggingFace DatasetDict + Dataset Card",
        "extra_args": True,
    },
    "ray-process": {
        "script": "12_ray_process.py",
        "desc": "Ray 并行大规模数据处理（含性能基准）",
        "extra_args": True,
    },
    "showcase": {
        "script": "project_showcase.py",
        "desc": "生成项目成果 Dashboard HTML",
        "extra_args": True,
    },
    # ── Week 6 ──
    "augment": {
        "script": "13_data_augment.py",
        "desc": "数据合成与增强（同义词/模板/LLM）",
        "extra_args": True,
    },
    "drift": {
        "script": "14_drift_detect.py",
        "desc": "数据漂移检测（KL/χ²/JS散度）",
        "extra_args": True,
    },
    "ci-validate": {
        "script": "15_ci_validate.py",
        "desc": "CI/CD 数据质量门禁（8个检查项）",
        "extra_args": True,
    },
    # ── Week 7 ──
    "sft-build": {
        "script": "16_sft_data_build.py",
        "desc": "SFT 训练数据构建（Alpaca/ShareGPT/ChatML/OpenAI）",
        "extra_args": True,
    },
    "contamination": {
        "script": "17_contamination_check.py",
        "desc": "训练/评测集污染检测（MD5/n-gram/MinHash）",
        "extra_args": True,
    },
    "data-card": {
        "script": "18_data_card.py",
        "desc": "数据卡片自动生成（HuggingFace + Croissant 规范）",
        "extra_args": True,
    },
    "interview": {
        "script": "interview_prep.py",
        "desc": "面试准备资料生成（亮点 + STAR 题 + 技能标签）",
        "extra_args": True,
    },
}


def cmd_help():
    print("\n  data_toolkit.py — 数据标注与评测工具集\n")
    print(f"  {'命令':<16} {'说明'}")
    print(f"  {'─'*16} {'─'*44}")
    groups = [
        ("Week 1 · 数据处理", ["convert", "validate", "dedup", "stats"]),
        ("Week 2 · 质量控制", ["pii", "safety", "qa"]),
        ("Week 4 · 多模态",   ["gen-mock", "pack", "unpack"]),
        ("Week 4 · 主动学习", ["active-learn", "flywheel"]),
        ("Week 5 · 质量/规模", ["iaa", "hf-dataset", "ray-process", "showcase"]),
        ("Week 6 · 工程化",   ["augment", "drift", "ci-validate"]),
        ("Week 7 · LLM数据",  ["sft-build", "contamination", "data-card", "interview", "showcase"]),
    ]
    for group_name, cmds in groups:
        print(f"\n  [{group_name}]")
        for c in cmds:
            info = COMMANDS[c]
            print(f"    {c:<16} {info['desc']}")
    print(f"\n  {'status':<16} 显示所有数据文件状态摘要")
    print(f"\n  用法: python data_toolkit.py <命令> [--help]\n")


def cmd_status():
    """显示所有关键数据文件的状态。"""
    files = {
        "原始数据":    ["data/raw/carla_annotated.jsonl"],
        "处理结果":    ["data/processed/clean.jsonl", "data/processed/clean.parquet",
                       "data/processed/deduped.jsonl"],
        "QA 输出":    ["data/qa_output/qa_output.jsonl", "data/qa_output/pipeline_report.json",
                       "data/qa_output/report.html"],
        "多模态":      ["data/multimodal/metadata.jsonl",
                       "data/multimodal/packed/split_index.json"],
        "主动学习":    ["data/multimodal/active_learn_queue.jsonl",
                       "data/multimodal/auto_labeled.jsonl"],
        "数据飞轮":    ["data/multimodal/merged_dataset.jsonl",
                       "data/multimodal/flywheel_dashboard.html"],
        "OpenCompass": ["../opencompass/data/embodied_bench/embodied_bench.jsonl"],
        "Week 5 · IAA": ["data/iaa/annotations_raw.jsonl",
                         "data/iaa/iaa_report.json", "data/iaa/iaa_report.html"],
        "Week 5 · HuggingFace": ["data/hf_dataset/dataset_dict.json",
                                  "data/hf_dataset/README.md"],
        "Week 5 · Ray": ["data/ray_output/processed_5k.jsonl",
                         "data/ray_output/ray_report.json"],
        "Week 5 · Showcase": ["project_showcase.html"],
        "Week 6 · 增强":     ["data/augmented/embodied_bench_aug.jsonl",
                               "data/augmented/augment_report.json"],
        "Week 6 · 漂移":     ["data/drift/drift_report.json",
                               "data/drift/drift_report.html"],
        "Week 6 · CI/CD":    ["ci_report.json",
                               ".github/workflows/data_quality.yml",
                               "dvc.yaml"],
        "Week 7 · SFT":      ["data/sft/alpaca.jsonl",
                               "data/sft/chatml.jsonl",
                               "data/sft/sharegpt.jsonl",
                               "data/sft/openai.jsonl"],
        "Week 7 · 污染检测":  ["data/contamination/contamination_report.json",
                               "data/contamination/clean_eval.jsonl"],
        "Week 7 · 数据卡片":  ["data/cards/data_cards.html",
                               "data/cards/embodied_bench_README.md",
                               "data/cards/carla_multimodal_README.md"],
        "Week 7 · 面试准备":  ["data/interview/interview_prep.html",
                               "data/interview/interview_prep.json"],
    }

    print(f"\n  {'─'*56}")
    print(f"  数据文件状态")
    print(f"  {'─'*56}")
    for group, paths in files.items():
        print(f"\n  [{group}]")
        for p in paths:
            fp = Path(p)
            if fp.exists():
                size = fp.stat().st_size
                if size > 1024 * 1024:
                    size_str = f"{size/1024/1024:.1f} MB"
                elif size > 1024:
                    size_str = f"{size/1024:.1f} KB"
                else:
                    size_str = f"{size} B"
                # 行数
                if fp.suffix == ".jsonl":
                    lines = sum(1 for _ in open(fp, encoding="utf-8") if _.strip())
                    print(f"    ✓  {fp.name:<40} {size_str:>8}  {lines} 条")
                else:
                    print(f"    ✓  {fp.name:<40} {size_str:>8}")
            else:
                print(f"    ✗  {fp.name:<40} (不存在)")
    print(f"\n  {'─'*56}\n")


def run_script(script: str, extra_args: list):
    script_path = Path(script)
    if not script_path.exists():
        print(f"错误: 脚本 {script} 不存在")
        sys.exit(1)
    cmd = [PYTHON, str(script_path)] + extra_args
    print(f"执行: {' '.join(cmd)}\n{'─'*50}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        cmd_help()
        return

    command = sys.argv[1]
    extra_args = sys.argv[2:]

    if command == "status":
        cmd_status()
        return

    if command not in COMMANDS:
        print(f"未知命令: {command}")
        cmd_help()
        sys.exit(1)

    info = COMMANDS[command]
    run_script(info["script"], extra_args)


if __name__ == "__main__":
    main()
