"""
13_data_augment.py — 数据合成与增强

功能：
  1. 规则增强（句式变换 / 数字扰动 / 同义替换）
  2. 模板生成（基于已有题目结构生成新题）
  3. LLM 辅助生成（Qwen2.5-0.5B，可选）
  4. 增强后去重 + 质量过滤

对象：
  A. 具身智能评测集（15题 → 60题）
  B. 多模态描述文本（1000条 → 数据增强）

输出：
  data/augmented/embodied_bench_aug.jsonl  — 扩充后评测集
  data/augmented/multimodal_aug.jsonl      — 增强后多模态描述
  data/augmented/augment_report.json       — 统计报告

用法：
  python 13_data_augment.py
  python 13_data_augment.py --model /home/walle/models/qwen2.5-0.5b  # LLM 生成
  python 13_data_augment.py --target 60  # 目标题数
"""
import json
import re
import random
import hashlib
import argparse
from pathlib import Path
from copy import deepcopy
from datetime import datetime
from collections import Counter

random.seed(2026)

EMBODIED_BENCH_PATH = "../opencompass/data/embodied_bench/embodied_bench.jsonl"
MULTIMODAL_META_PATH = "data/multimodal/metadata.jsonl"
OUT_DIR = Path("data/augmented")

# ── 同义词/近义替换表 ────────────────────────────────────────
SYNONYMS = {
    "机器人": ["仿人机器人", "双足机器人", "移动机器人"],
    "自动驾驶": ["无人驾驶", "自动驾驶系统", "ADS"],
    "传感器": ["感知模块", "传感设备"],
    "激光雷达": ["LiDAR", "激光扫描仪"],
    "摄像头": ["相机", "视觉传感器", "RGB摄像头"],
    "行走": ["步行", "行进", "运动"],
    "路径": ["轨迹", "路线", "路径规划结果"],
    "障碍物": ["障碍", "阻碍物"],
    "检测": ["识别", "感知", "探测"],
    "执行": ["运行", "实施", "执行操作"],
}

# ── 数字扰动（小幅变换数值，保持答案不变）───────────────────
NUMBER_VARIANTS = {
    "0.808": ["0.810", "0.807", "0.809"],
    "0.3m": ["0.30m", "约0.3m"],
    "8米": ["约8m", "8m处"],
    "1.5m-1.8m": ["1.50m至1.80m", "150cm-180cm"],
    "60km/h": ["60 km/h", "时速60千米"],
    "50m": ["约50米", "50米"],
    "30m": ["约30米", "30米"],
    "25m": ["约25m", "25米"],
}

# ── 具身场景新题模板 ─────────────────────────────────────────
NEW_QUESTION_TEMPLATES = [
    # scene_understanding
    {
        "category": "scene_understanding",
        "difficulty": "easy",
        "template": "一个双足机器人在平地行走，步频为{freq}步/秒，步长{step}m。机器人当前运动速度约为多少？",
        "params": [
            {"freq": "1.5", "step": "0.6", "answer": "B",
             "choices": {"A": "0.5 m/s", "B": "0.9 m/s", "C": "1.5 m/s", "D": "2.0 m/s"},
             "explanation": "速度 = 步频 × 步长 = 1.5 × 0.6 = 0.9 m/s"},
            {"freq": "2.0", "step": "0.5", "answer": "C",
             "choices": {"A": "0.5 m/s", "B": "0.8 m/s", "C": "1.0 m/s", "D": "1.5 m/s"},
             "explanation": "速度 = 2.0 × 0.5 = 1.0 m/s"},
        ],
    },
    {
        "category": "scene_understanding",
        "difficulty": "medium",
        "template": "CARLA仿真中，前方{dist}m处出现{color}灯信号。自动驾驶系统应如何响应？",
        "params": [
            {"dist": "30", "color": "黄色交通",
             "answer": "B",
             "choices": {"A": "立即加速通过", "B": "准备减速，判断是否能安全通过", "C": "紧急刹车", "D": "保持原速"},
             "explanation": "黄灯表示信号即将变红，需要减速并判断能否安全通过路口，而非立即停车或加速。"},
            {"dist": "50", "color": "绿色交通",
             "answer": "D",
             "choices": {"A": "停车等待", "B": "鸣喇叭", "C": "减速", "D": "按当前速度安全通行"},
             "explanation": "绿灯表示允许通行，在安全速度下正常通过即可。"},
        ],
    },
    # motion_planning
    {
        "category": "motion_planning",
        "difficulty": "easy",
        "template": "移动机器人使用贪心算法导航，当前位置(0,0)，目标(3,3)，{obstacle}。机器人优先选择哪个方向移动？",
        "params": [
            {"obstacle": "无障碍物",
             "answer": "C",
             "choices": {"A": "向左", "B": "向下", "C": "沿对角线向右上方", "D": "原地等待"},
             "explanation": "贪心算法选择最接近目标的方向，对角线移动同时减少x和y距离。"},
        ],
    },
    {
        "category": "motion_planning",
        "difficulty": "hard",
        "template": "RRT*算法在{dim}维空间中规划路径。与RRT相比，RRT*的主要优势是什么？",
        "params": [
            {"dim": "2",
             "answer": "A",
             "choices": {
                 "A": "渐近最优：随采样增多，路径趋近最优解",
                 "B": "速度更快：每次迭代计算量更少",
                 "C": "内存更省：不需要存储树结构",
                 "D": "确定性更强：相同输入总给出相同路径"
             },
             "explanation": "RRT*在RRT基础上增加了rewiring步骤，使得路径质量随采样数增加而趋近最优，代价是每步计算量略大。"},
        ],
    },
    # sensor_perception
    {
        "category": "sensor_perception",
        "difficulty": "medium",
        "template": "自动驾驶车辆使用{sensor}传感器，在雨天环境中感知能力会如何变化？",
        "params": [
            {"sensor": "激光雷达(LiDAR)",
             "answer": "B",
             "choices": {
                 "A": "完全失效，无法工作",
                 "B": "探测距离减小，雨滴会产生噪点回波",
                 "C": "性能不受影响",
                 "D": "精度提高，雨水反射增强信号"
             },
             "explanation": "雨天雨滴会对激光束产生散射和吸收，导致有效探测距离减小，同时产生噪声点云，但不会完全失效。"},
            {"sensor": "毫米波雷达",
             "answer": "C",
             "choices": {
                 "A": "完全失效",
                 "B": "探测距离减半",
                 "C": "基本不受影响，雨天穿透性强",
                 "D": "精度大幅下降"
             },
             "explanation": "毫米波雷达（77GHz）对雨、雾、烟尘穿透性强，雨天性能基本不受影响，这是其相比激光雷达的优势之一。"},
        ],
    },
    # rl_training
    {
        "category": "rl_training",
        "difficulty": "medium",
        "template": "在IsaacLab训练双足机器人，奖励函数包含前向速度奖励（权重{w1}）和能量惩罚（权重{w2}）。当w2过大时，机器人最可能出现什么行为？",
        "params": [
            {"w1": "1.0", "w2": "5.0",
             "answer": "B",
             "choices": {
                 "A": "跑得更快",
                 "B": "几乎不动，以最小能耗保持静止",
                 "C": "频繁跌倒",
                 "D": "步伐变大"
             },
             "explanation": "能量惩罚权重过大时，策略会学到'最省能量'的解——静止不动，这导致前向速度奖励无法有效激励运动。需要平衡两个奖励项的权重。"},
        ],
    },
    # data_annotation
    {
        "category": "data_annotation",
        "difficulty": "easy",
        "template": "对自动驾驶视频数据进行标注，需要标注每一帧中所有车辆的位置和类别。最适合的标注类型是？",
        "params": [
            {"answer": "C",
             "choices": {
                 "A": "图像分类",
                 "B": "关键点检测",
                 "C": "目标检测（2D Bounding Box）",
                 "D": "图像描述生成"
             },
             "explanation": "目标检测标注用矩形框定位每个目标并分配类别标签，适合自动驾驶中的车辆、行人检测任务，效率和精度的最佳平衡点。"},
        ],
    },
    {
        "category": "data_annotation",
        "difficulty": "hard",
        "template": "构建机器人操作的偏好数据集（用于RLHF），需要标注员对同一任务的两个机器人轨迹进行偏好排序。以下哪个标注指南最合理？",
        "params": [
            {"answer": "B",
             "choices": {
                 "A": "选择完成速度更快的轨迹",
                 "B": "综合考虑任务完成度、运动流畅性、安全性，三项加权评分后选优",
                 "C": "随机选择，避免标注员偏见",
                 "D": "只选择末端执行器路径更短的轨迹"
             },
             "explanation": "RLHF偏好数据的质量直接影响RLHF训练效果。标注指南需要明确评价维度（任务完成度、流畅性、安全性）及权重，确保标注一致性，避免单一指标导致的偏颇。"},
        ],
    },
]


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


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


# ── 增强方法 1：同义词替换 ────────────────────────────────────
def synonym_replace(text: str, n_replace: int = 2) -> str:
    result = text
    candidates = [(k, v) for k, v in SYNONYMS.items() if k in text]
    random.shuffle(candidates)
    for orig, syns in candidates[:n_replace]:
        replacement = random.choice(syns)
        result = result.replace(orig, replacement, 1)
    return result


# ── 增强方法 2：数字扰动 ─────────────────────────────────────
def number_perturb(text: str) -> str:
    result = text
    for orig, variants in NUMBER_VARIANTS.items():
        if orig in result:
            result = result.replace(orig, random.choice(variants), 1)
    return result


# ── 增强方法 3：句式变换 ─────────────────────────────────────
def rephrase_question(question: str) -> str:
    """简单的句式变换：把"...是什么？"变成"以下关于...的描述，正确的是？"等"""
    transforms = [
        (r"(.+)应(执行|采取)什么操作？", r"以下关于\1的操作，最合理的是？"),
        (r"(.+)最可能(是|出现)(.+)？", r"关于\1，以下哪个描述最准确？"),
        (r"最(合理|优)的(.+)是？", r"以下哪个\2方案最合适？"),
        (r"(.+)最关键的是？", r"在\1中，下列哪项最关键？"),
    ]
    for pattern, repl in transforms:
        new_q = re.sub(pattern, repl, question)
        if new_q != question:
            return new_q
    return question


# ── 从原题生成增强版 ─────────────────────────────────────────
def augment_embodied_record(record: dict, aug_id: str, method: str) -> dict | None:
    new_rec = deepcopy(record)
    new_rec["id"] = aug_id
    new_rec["augmented"] = True
    new_rec["aug_method"] = method
    new_rec["source_id"] = record["id"]

    if method == "synonym":
        new_q = synonym_replace(record["question"])
        if new_q == record["question"]:
            return None
        new_rec["question"] = new_q

    elif method == "number_perturb":
        new_q = number_perturb(record["question"])
        if new_q == record["question"]:
            return None
        new_rec["question"] = new_q
        # 同时扰动选项中的数字
        new_choices = {}
        for k, v in record["choices"].items():
            new_choices[k] = number_perturb(v)
        new_rec["choices"] = new_choices

    elif method == "rephrase":
        new_q = rephrase_question(record["question"])
        if new_q == record["question"]:
            return None
        new_rec["question"] = new_q

    # 答案不变（增强保持语义等价）
    return new_rec


# ── 从模板生成新题 ──────────────────────────────────────────
def generate_from_templates() -> list[dict]:
    new_records = []
    counter = {}  # category -> count

    for tmpl in NEW_QUESTION_TEMPLATES:
        cat = tmpl["category"]
        for param in tmpl["params"]:
            counter[cat] = counter.get(cat, 0) + 1
            q = tmpl["template"].format(**{k: v for k, v in param.items()
                                           if k not in ("answer", "choices", "explanation")})
            rec_id = f"eb_aug_{cat[:4]}_{counter[cat]:03d}"
            new_records.append({
                "id": rec_id,
                "category": cat,
                "difficulty": tmpl["difficulty"],
                "question": q,
                "choices": param["choices"],
                "answer": param["answer"],
                "explanation": param["explanation"],
                "augmented": True,
                "aug_method": "template",
                "source_id": None,
            })

    return new_records


# ── LLM 辅助生成（可选）────────────────────────────────────
def llm_generate(records: list[dict], model_path: str, n: int = 5) -> list[dict]:
    """
    用 Qwen2.5-0.5B 为已有题目生成解释的扩写版本。
    注意：0.5B 生成质量有限，主要用于演示流程。
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"  加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.float32, device_map="cpu"
    )
    model.eval()

    generated = []
    samples = random.sample(records, min(n, len(records)))

    for i, rec in enumerate(samples):
        prompt = (
            f"以下是一道具身智能选择题：\n"
            f"题目：{rec['question']}\n"
            f"正确答案：{rec['answer']}。{rec['choices'][rec['answer']]}\n"
            f"解析：{rec.get('explanation', '')}\n\n"
            f"请用一句话重新表达这道题的核心考点（不超过30字）："
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        response = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()[:80]

        new_rec = deepcopy(rec)
        new_rec["id"] = f"{rec['id']}_llm_{i:02d}"
        new_rec["augmented"] = True
        new_rec["aug_method"] = "llm_rephrase"
        new_rec["source_id"] = rec["id"]
        new_rec["llm_summary"] = response
        generated.append(new_rec)
        print(f"    [{i+1}/{len(samples)}] {rec['id']} → {response[:40]}...")

    return generated


# ── 多模态描述增强 ──────────────────────────────────────────
def augment_multimodal(records: list[dict], ratio: float = 0.3) -> list[dict]:
    """对多模态描述文本做同义词替换增强，生成 ratio 比例的新样本。"""
    n = int(len(records) * ratio)
    samples = random.sample(records, min(n, len(records)))
    augmented = []
    for rec in samples:
        new_desc = synonym_replace(rec["description"], n_replace=1)
        if new_desc != rec["description"]:
            new_rec = deepcopy(rec)
            new_rec["id"] = rec["id"] + "_aug"
            new_rec["description"] = new_desc
            new_rec["augmented"] = True
            augmented.append(new_rec)
    return augmented


# ── 去重（基于题目文本 hash）────────────────────────────────
def dedup_records(records: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for r in records:
        h = text_hash(r["question"])
        if h not in seen:
            seen.add(h)
            result.append(r)
    return result


def print_report(original: list, augmented: list, final: list):
    aug_cnt = Counter(r.get("aug_method", "original") for r in augmented)
    cat_cnt = Counter(r["category"] for r in final)
    diff_cnt = Counter(r["difficulty"] for r in final)

    print(f"\n{'='*58}")
    print(f"  数据合成与增强报告")
    print(f"{'='*58}")
    print(f"  原始题目:  {len(original)} 道")
    print(f"  增强生成:  {len(augmented)} 道")
    print(f"  去重后合计: {len(final)} 道\n")

    print("  增强方法分布:")
    for method, cnt in aug_cnt.items():
        print(f"    {method:<20} {cnt} 道")

    print("\n  类别分布（最终）:")
    for cat, cnt in sorted(cat_cnt.items()):
        bar = "█" * (cnt * 20 // max(cat_cnt.values()))
        print(f"    {cat:<22} {cnt:3d}  {bar}")

    print("\n  难度分布（最终）:")
    for diff in ["easy", "medium", "hard"]:
        cnt = diff_cnt.get(diff, 0)
        print(f"    {diff:<8} {cnt:3d}  ({cnt/len(final)*100:.1f}%)")

    print(f"{'='*58}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=60,
                        help="目标题目数（默认60）")
    parser.add_argument("--model", default=None,
                        help="HuggingFace 模型路径（LLM生成，可选）")
    parser.add_argument("--aug-multimodal", action="store_true",
                        help="同时增强多模态描述文本")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 具身评测集扩充 ────────────────────────────────────────
    original = load_jsonl(EMBODIED_BENCH_PATH)
    if not original:
        print(f"错误：找不到 {EMBODIED_BENCH_PATH}")
        return
    print(f"原始评测集: {len(original)} 道")

    augmented = []

    # 方法1：从模板生成新题
    template_recs = generate_from_templates()
    augmented.extend(template_recs)
    print(f"  模板生成: {len(template_recs)} 道")

    # 方法2：同义词替换
    for rec in original:
        new_rec = augment_embodied_record(rec, f"{rec['id']}_syn", "synonym")
        if new_rec:
            augmented.append(new_rec)
    syn_cnt = sum(1 for r in augmented if r.get("aug_method") == "synonym")
    print(f"  同义词替换: {syn_cnt} 道")

    # 方法3：数字扰动
    for rec in original:
        new_rec = augment_embodied_record(rec, f"{rec['id']}_num", "number_perturb")
        if new_rec:
            augmented.append(new_rec)
    num_cnt = sum(1 for r in augmented if r.get("aug_method") == "number_perturb")
    print(f"  数字扰动: {num_cnt} 道")

    # 方法4：句式变换
    for rec in original:
        new_rec = augment_embodied_record(rec, f"{rec['id']}_reph", "rephrase")
        if new_rec:
            augmented.append(new_rec)
    reph_cnt = sum(1 for r in augmented if r.get("aug_method") == "rephrase")
    print(f"  句式变换: {reph_cnt} 道")

    # 方法5：LLM 生成（可选）
    if args.model:
        print(f"  LLM 生成（{args.model}）...")
        llm_recs = llm_generate(original, args.model, n=5)
        augmented.extend(llm_recs)
        print(f"  LLM 生成: {len(llm_recs)} 道")

    # 合并 + 去重
    all_records = original + augmented
    final = dedup_records(all_records)

    # 截断到目标数量（优先保留原始题）
    if len(final) > args.target:
        orig_set = set(r["id"] for r in original)
        orig_recs = [r for r in final if r["id"] in orig_set]
        aug_recs = [r for r in final if r["id"] not in orig_set]
        random.shuffle(aug_recs)
        final = orig_recs + aug_recs[: args.target - len(orig_recs)]

    print(f"\n最终题目数: {len(final)} 道（目标：{args.target}）")

    # 保存
    out_path = OUT_DIR / "embodied_bench_aug.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"评测集已保存: {out_path}")

    # ── 多模态描述增强（可选）────────────────────────────────
    if args.aug_multimodal:
        mm_records = load_jsonl(MULTIMODAL_META_PATH)
        mm_aug = augment_multimodal(mm_records, ratio=0.3)
        mm_out_path = OUT_DIR / "multimodal_aug.jsonl"
        with open(mm_out_path, "w", encoding="utf-8") as f:
            for r in mm_records + mm_aug:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"多模态增强: {len(mm_records)} + {len(mm_aug)} = "
              f"{len(mm_records)+len(mm_aug)} 条 → {mm_out_path}")

    print_report(original, augmented, final)

    # 保存报告
    report = {
        "timestamp": datetime.now().isoformat(),
        "original_count": len(original),
        "augmented_count": len(augmented),
        "final_count": len(final),
        "target": args.target,
        "methods": dict(Counter(r.get("aug_method", "original") for r in augmented)),
        "category_dist": dict(Counter(r["category"] for r in final)),
        "difficulty_dist": dict(Counter(r["difficulty"] for r in final)),
    }
    with open(OUT_DIR / "augment_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
