"""
16_sft_data_build.py — SFT 指令微调数据构建

将具身智能评测集 + 多模态场景描述转换为 LLM 训练格式：
  - Alpaca      {"instruction": ..., "input": ..., "output": ...}
  - ShareGPT    {"conversations": [{"from": "human", ...}, {"from": "gpt", ...}]}
  - ChatML      {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
  - OpenAI JSONL {"messages": [...]}（兼容 OpenAI fine-tuning API）

数据来源：
  A. 具身评测集（49题）→ 单轮问答 + CoT 推理链 + 多轮对话
  B. 多模态场景描述（1000条）→ 场景分析指令数据
  C. 跨格式转换演示

输出：
  data/sft/alpaca.jsonl
  data/sft/sharegpt.jsonl
  data/sft/chatml.jsonl
  data/sft/openai.jsonl
  data/sft/sft_report.json

用法：
  python 16_sft_data_build.py
  python 16_sft_data_build.py --format alpaca     # 只输出 Alpaca
  python 16_sft_data_build.py --with-cot          # 加入 CoT 推理链
  python 16_sft_data_build.py --multi-turn        # 生成多轮对话版本
"""
import json
import random
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter

random.seed(2026)

EMBODIED_AUG_PATH = "data/augmented/embodied_bench_aug.jsonl"
MULTIMODAL_PATH = "data/multimodal/metadata.jsonl"
OUT_DIR = Path("data/sft")

SYSTEM_PROMPT = (
    "你是一位具身智能与自动驾驶领域的专家助手，擅长分析机器人感知、"
    "运动规划、传感器数据以及强化学习训练中的问题，并给出专业、准确的解答。"
)

# 各类别的角色扮演系统提示（增加多样性）
CATEGORY_SYSTEM_PROMPTS = {
    "scene_understanding": "你是一位自动驾驶感知系统工程师，负责分析传感器数据和场景语义理解。",
    "motion_planning":     "你是一位机器人运动规划专家，熟悉 A*、RRT、MPC 等路径规划算法。",
    "sensor_perception":   "你是一位多传感器融合工程师，熟悉激光雷达、摄像头、IMU、毫米波雷达的特性。",
    "rl_training":         "你是一位深度强化学习研究员，专注于 IsaacLab 和 MuJoCo 平台的机器人训练。",
    "data_annotation":     "你是一位 ML 数据工程师，负责设计数据标注流程、质量控制和数据集构建。",
}

# CoT 思维链模板（按类别）
COT_TEMPLATES = {
    "scene_understanding": "让我逐步分析这个场景：\n1. 首先确认传感器读数的含义\n2. 对照正常参数范围判断状态\n3. 排除其他可能性\n4. 得出结论：",
    "motion_planning":     "分析路径规划问题：\n1. 明确起点、终点和障碍物约束\n2. 分析各候选路径的代价函数\n3. 比较启发函数值\n4. 选择最优路径：",
    "sensor_perception":   "分析传感器数据特征：\n1. 识别点云/信号的几何特征\n2. 对照已知目标的尺寸规格\n3. 排除干扰因素\n4. 判断目标类型：",
    "rl_training":         "诊断训练问题：\n1. 观察奖励曲线和 episode 长度的变化趋势\n2. 分析奖励函数设计是否合理\n3. 检查常见训练失败原因\n4. 定位问题根因：",
    "data_annotation":     "评估标注方案：\n1. 明确标注任务的目标和用途\n2. 比较各方案的效率和质量指标\n3. 考虑成本和可扩展性\n4. 推荐最佳方案：",
}

# 追问模板（用于生成多轮对话）
FOLLOW_UP_TEMPLATES = [
    ("为什么选项 {wrong} 是错误的？", "选项 {wrong} 不正确，因为{reason}"),
    ("这道题考察的核心知识点是什么？", "这道题的核心考点是{knowledge_point}，具体来说{explanation}"),
    ("在实际工程中，这个问题会如何处理？", "在真实的{domain}工程实践中，{practical_advice}"),
    ("如果条件改变为{variant}，答案会变化吗？", "如果{variant}，那么{changed_analysis}"),
]

DOMAIN_MAP = {
    "scene_understanding": "自动驾驶感知",
    "motion_planning": "机器人运动规划",
    "sensor_perception": "传感器融合",
    "rl_training": "强化学习",
    "data_annotation": "数据工程",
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


# ── 格式化选项文本 ────────────────────────────────────────────
def format_choices(choices: dict) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted(choices.items()))


def build_question_text(record: dict) -> str:
    return (
        f"{record['question']}\n\n"
        f"{format_choices(record['choices'])}"
    )


def build_answer_text(record: dict, with_cot: bool = False) -> str:
    answer = record["answer"]
    answer_text = record["choices"][answer]
    explanation = record.get("explanation", "")

    if with_cot:
        cat = record.get("category", "scene_understanding")
        cot = COT_TEMPLATES.get(cat, "分析：")
        return (
            f"{cot}\n"
            f"答案是 **{answer}**（{answer_text}）。\n\n"
            f"详细解析：{explanation}"
        )
    else:
        return f"答案是 **{answer}**（{answer_text}）。\n\n{explanation}"


# ── Alpaca 格式 ───────────────────────────────────────────────
def to_alpaca(record: dict, with_cot: bool = False) -> dict:
    return {
        "instruction": (
            "请回答以下关于机器人与自动驾驶的单项选择题，"
            "只输出选项字母及详细解析。"
        ),
        "input": build_question_text(record),
        "output": build_answer_text(record, with_cot),
        "category": record.get("category", ""),
        "difficulty": record.get("difficulty", ""),
        "source_id": record.get("id", ""),
    }


# ── ShareGPT 格式 ─────────────────────────────────────────────
def to_sharegpt(record: dict, with_cot: bool = False,
                multi_turn: bool = False) -> dict:
    cat = record.get("category", "scene_understanding")
    sys_prompt = CATEGORY_SYSTEM_PROMPTS.get(cat, SYSTEM_PROMPT)

    conversations = [
        {"from": "system", "value": sys_prompt},
        {"from": "human", "value": build_question_text(record)},
        {"from": "gpt",   "value": build_answer_text(record, with_cot)},
    ]

    if multi_turn:
        # 添加一轮追问
        wrong_options = [k for k in "ABCD" if k != record["answer"]]
        if wrong_options:
            wrong = random.choice(wrong_options)
            wrong_text = record["choices"].get(wrong, "")
            follow_q = f"为什么选项 {wrong}（{wrong_text}）是错误的？"
            explanation = record.get("explanation", "")
            follow_a = (
                f"选项 {wrong} 不正确，因为：{explanation}\n"
                f"而选项 {record['answer']} 更准确，因为它直接对应了题目中的核心特征。"
            )
            conversations += [
                {"from": "human", "value": follow_q},
                {"from": "gpt",   "value": follow_a},
            ]

    return {
        "id": record.get("id", ""),
        "conversations": conversations,
        "category": cat,
        "difficulty": record.get("difficulty", ""),
    }


# ── ChatML 格式 ───────────────────────────────────────────────
def to_chatml(record: dict, with_cot: bool = False) -> dict:
    cat = record.get("category", "scene_understanding")
    sys_prompt = CATEGORY_SYSTEM_PROMPTS.get(cat, SYSTEM_PROMPT)

    return {
        "messages": [
            {"role": "system",    "content": sys_prompt},
            {"role": "user",      "content": build_question_text(record)},
            {"role": "assistant", "content": build_answer_text(record, with_cot)},
        ],
        "metadata": {
            "source_id": record.get("id", ""),
            "category": cat,
            "difficulty": record.get("difficulty", ""),
            "augmented": record.get("augmented", False),
        },
    }


# ── OpenAI Fine-tuning 格式 ───────────────────────────────────
def to_openai(record: dict, with_cot: bool = False) -> dict:
    cat = record.get("category", "scene_understanding")
    sys_prompt = CATEGORY_SYSTEM_PROMPTS.get(cat, SYSTEM_PROMPT)

    return {
        "messages": [
            {"role": "system",    "content": sys_prompt},
            {"role": "user",      "content": build_question_text(record)},
            {"role": "assistant", "content": build_answer_text(record, with_cot)},
        ]
    }


# ── 从多模态场景描述生成指令数据 ─────────────────────────────
SCENE_INSTRUCT_TEMPLATES = [
    {
        "instruction": "根据以下自动驾驶场景描述，分析该场景的危险等级并给出驾驶建议。",
        "output_template": (
            "**场景分析**：{desc}\n\n"
            "**危险等级**：{level}\n\n"
            "**驾驶建议**：在{scene_cn}场景下，{weather}条件中遭遇{obstacle}，"
            "建议执行\"{action}\"操作。{rationale}"
        ),
    },
    {
        "instruction": "作为自动驾驶感知系统，请识别以下场景并输出结构化的场景理解结果。",
        "output_template": (
            "```json\n"
            '{{"scene_type": "{scene}", "weather_condition": "{weather}", '
            '"detected_obstacle": "{obstacle}", "recommended_action": "{action}", '
            '"difficulty": "{difficulty}"}}\n'
            "```\n\n"
            "场景解析：{desc}"
        ),
    },
    {
        "instruction": "请判断以下自动驾驶场景中，系统的推荐动作是否合理，并说明理由。",
        "output_template": (
            "**推荐动作**：{action}\n\n"
            "**合理性分析**：在{scene_cn}（{weather}）场景下，"
            "检测到{obstacle}时，执行\"{action}\"是{verdict}的选择。\n"
            "{rationale}"
        ),
    },
]

RATIONALE_MAP = {
    "减速": "减速可以增加反应时间和制动距离，是标准的防御性驾驶策略。",
    "停车": "完全停车是最保守也是最安全的应对方案，适用于高不确定性场景。",
    "直行": "在无障碍、条件良好的场景下，保持直行效率最高。",
    "变道": "及时变道可以规避前方障碍，但需提前确认目标车道安全。",
    "左转": "按规划路线执行转向动作，需注意让行规则。",
    "右转": "执行右转前需确认非机动车和行人通行优先权。",
}

DIFFICULTY_LEVEL = {"easy": "低", "medium": "中", "hard": "高"}


def multimodal_to_sft(records: list[dict], n: int = 200) -> list[dict]:
    """将多模态场景描述转为指令数据。"""
    samples = random.sample(records, min(n, len(records)))
    sft_records = []

    for rec in samples:
        tmpl = random.choice(SCENE_INSTRUCT_TEMPLATES)
        rationale = RATIONALE_MAP.get(rec.get("action", ""), "需根据具体情境判断。")
        verdict = "合理" if rec.get("difficulty") in ("easy", "medium") else "谨慎"

        output = tmpl["output_template"].format(
            desc=rec.get("description", ""),
            scene=rec.get("scene", ""),
            scene_cn=rec.get("scene_cn", ""),
            weather=rec.get("weather", ""),
            obstacle=rec.get("obstacle", ""),
            action=rec.get("action", ""),
            difficulty=rec.get("difficulty", ""),
            level=DIFFICULTY_LEVEL.get(rec.get("difficulty", "medium"), "中"),
            rationale=rationale,
            verdict=verdict,
        )

        sft_records.append({
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": f"{tmpl['instruction']}\n\n{rec['description']}"},
                {"role": "assistant", "content": output},
            ],
            "metadata": {
                "source_id": rec["id"],
                "source": "multimodal_scene",
                "scene": rec.get("scene", ""),
                "difficulty": rec.get("difficulty", ""),
            },
        })

    return sft_records


# ── 质量过滤 ─────────────────────────────────────────────────
def quality_filter(records: list[dict], fmt: str) -> list[dict]:
    """过滤低质量条目：输出过短、缺字段等。"""
    filtered = []
    for r in records:
        if fmt == "alpaca":
            if len(r.get("output", "")) < 10:
                continue
        elif fmt in ("sharegpt", "chatml", "openai"):
            msgs = r.get("conversations", r.get("messages", []))
            # 找 assistant/gpt 的回复
            assistant_content = next(
                (m.get("value", m.get("content", ""))
                 for m in msgs
                 if m.get("from") in ("gpt", "assistant") or m.get("role") == "assistant"),
                ""
            )
            if len(assistant_content) < 10:
                continue
        filtered.append(r)
    return filtered


# ── 统计 & 报告 ───────────────────────────────────────────────
def compute_stats(records: list[dict], fmt: str) -> dict:
    if fmt == "alpaca":
        lengths = [len(r.get("output", "")) for r in records]
        cats = Counter(r.get("category", "") for r in records)
    else:
        key = "conversations" if fmt == "sharegpt" else "messages"
        lengths = []
        cats = Counter()
        for r in records:
            msgs = r.get(key, [])
            assistant = next(
                (m.get("value", m.get("content", ""))
                 for m in msgs
                 if m.get("from") in ("gpt", "assistant") or m.get("role") == "assistant"),
                ""
            )
            lengths.append(len(assistant))
            meta = r.get("metadata", {})
            cats[meta.get("category", meta.get("source", "unknown"))] += 1

    return {
        "count": len(records),
        "avg_output_len": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_output_len": min(lengths) if lengths else 0,
        "max_output_len": max(lengths) if lengths else 0,
        "category_dist": dict(cats),
    }


def print_report(stats_by_fmt: dict):
    print(f"\n{'='*60}")
    print(f"  SFT 数据构建报告")
    print(f"{'='*60}")
    total = sum(s["count"] for s in stats_by_fmt.values())
    print(f"\n  总样本数（所有格式）: {total}\n")
    for fmt, stats in stats_by_fmt.items():
        print(f"  [{fmt}]  {stats['count']} 条  "
              f"输出均长 {stats['avg_output_len']:.0f} chars  "
              f"(min={stats['min_output_len']}, max={stats['max_output_len']})")
        for cat, cnt in sorted(stats["category_dist"].items()):
            print(f"    {cat:<28} {cnt} 条")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="all",
                        choices=["all", "alpaca", "sharegpt", "chatml", "openai"])
    parser.add_argument("--with-cot", action="store_true", help="加入 CoT 推理链")
    parser.add_argument("--multi-turn", action="store_true", help="生成多轮对话")
    parser.add_argument("--include-multimodal", action="store_true",
                        help="包含多模态场景描述数据")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载数据
    eval_records = load_jsonl(EMBODIED_AUG_PATH)
    print(f"具身评测集: {len(eval_records)} 条")

    mm_records = []
    if args.include_multimodal:
        mm_records = load_jsonl(MULTIMODAL_PATH)
        print(f"多模态场景: {len(mm_records)} 条")

    formats = ["alpaca", "sharegpt", "chatml", "openai"] \
        if args.format == "all" else [args.format]

    stats_by_fmt = {}

    for fmt in formats:
        print(f"\n构建 {fmt} 格式...")

        if fmt == "alpaca":
            converted = [to_alpaca(r, args.with_cot) for r in eval_records]
        elif fmt == "sharegpt":
            converted = [to_sharegpt(r, args.with_cot, args.multi_turn)
                         for r in eval_records]
        elif fmt == "chatml":
            converted = [to_chatml(r, args.with_cot) for r in eval_records]
            if mm_records:
                converted += multimodal_to_sft(mm_records, n=200)
        elif fmt == "openai":
            converted = [to_openai(r, args.with_cot) for r in eval_records]
            if mm_records:
                converted += multimodal_to_sft(mm_records, n=100)

        # 质量过滤
        before = len(converted)
        converted = quality_filter(converted, fmt)
        if before != len(converted):
            print(f"  质量过滤: {before} → {len(converted)} 条")

        # 保存
        out_path = OUT_DIR / f"{fmt}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in converted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  已保存: {out_path}  ({len(converted)} 条)")

        stats_by_fmt[fmt] = compute_stats(converted, fmt)

    print_report(stats_by_fmt)

    # 保存报告
    report = {
        "timestamp": datetime.now().isoformat(),
        "with_cot": args.with_cot,
        "multi_turn": args.multi_turn,
        "formats": stats_by_fmt,
    }
    with open(OUT_DIR / "sft_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n  报告: {OUT_DIR / 'sft_report.json'}")
    print(f"\n  快速加载示例（ChatML/OpenAI 格式）:")
    print(f"  from datasets import load_dataset")
    print(f"  ds = load_dataset('json', data_files='{OUT_DIR}/chatml.jsonl')")


if __name__ == "__main__":
    main()
