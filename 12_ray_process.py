"""
12_ray_process.py — 用 Ray 并行处理大规模数据集

演示：将 Week 1-2 的 QA 流水线（PII 检测 + 内容安全 + 统计）
     用 Ray 并行化，对比单进程 vs 多进程速度。

模拟规模：先生成 5000 条文本记录，然后并行处理。

处理任务（每条记录）：
  1. 文本清洗（去控制字符、规范化空格）
  2. 长度统计（token 数、字符数）
  3. 语言检测（简单规则：汉字比例）
  4. 敏感词检测（规则匹配）
  5. 质量打分（综合指标）

输出：
  data/ray_output/processed_5k.jsonl   — 处理结果
  data/ray_output/ray_report.json      — 性能对比报告

用法：
  python 12_ray_process.py                   # 5000 条，对比单进程 vs Ray
  python 12_ray_process.py --n 10000         # 1 万条
  python 12_ray_process.py --no-compare      # 只用 Ray，不跑单进程对比
"""
import json
import re
import time
import random
import argparse
from pathlib import Path
from collections import Counter

random.seed(2024)

# ── 生成模拟文本数据 ──────────────────────────────────────────
TEMPLATES_CN = [
    "自动驾驶车辆在{weather}条件下行驶于{scene}，前方发现{obstacle}，系统建议{action}。",
    "传感器检测到{obstacle}，当前天气{weather}，场景{scene}，推荐动作：{action}。",
    "在{scene}环境中，{weather}天气，发现{obstacle}，最优策略是{action}。",
    "机器人导航任务：{scene}，{weather}，障碍物={obstacle}，执行{action}。",
]
TEMPLATES_NOISE = [
    "  {text}  ",
    "{text}\n\n",
    "{text}。。。",
    "手机：1381234{n:04d}，{text}",  # 含 PII
    "{text} 身份证：110101{y:06d}1234",  # 含 PII
]
WEATHERS = ["晴天", "阴天", "小雨", "大雨", "雾天", "夜间"]
SCENES = ["城市十字路口", "高速公路", "停车场", "隧道", "施工区域"]
OBSTACLES = ["行人", "自行车", "摩托车", "卡车", "无障碍物"]
ACTIONS = ["减速", "停车", "变道", "直行", "鸣笛"]

# 敏感词表
SENSITIVE_WORDS = ["危险", "紧急", "爆炸", "攻击", "恶意", "禁止", "违禁", "撞击"]


def gen_records(n: int) -> list[dict]:
    records = []
    for i in range(n):
        template = random.choice(TEMPLATES_CN)
        text = template.format(
            weather=random.choice(WEATHERS),
            scene=random.choice(SCENES),
            obstacle=random.choice(OBSTACLES),
            action=random.choice(ACTIONS),
        )
        # 10% 概率加噪声（含 PII 或多余空格）
        if random.random() < 0.10:
            noise_tmpl = random.choice(TEMPLATES_NOISE)
            text = noise_tmpl.format(text=text, n=i, y=random.randint(700101, 991231))

        records.append({
            "id": f"rec_{i:05d}",
            "text": text,
            "source": random.choice(["carla_sim", "real_world", "synthetic"]),
            "category": random.choice(["driving", "navigation", "perception"]),
        })
    return records


# ── 单条记录处理函数（纯 Python，无外部依赖）────────────────────
PHONE_RE = re.compile(r"1[3-9]\d{9}")
ID_RE = re.compile(r"\d{17}[\dX]")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


_HEAVY_MODE = False  # 全局标志，由 main() 设置


def process_record(record: dict) -> dict:
    text = record["text"]

    # 模拟重型处理（如模型推理）
    if _HEAVY_MODE:
        import time as _t
        _t.sleep(0.0002)  # 0.2ms / 条 ≈ 5000 条/s 单进程

    # 1. 清洗
    cleaned = CTRL_RE.sub(" ", text).strip()
    cleaned = re.sub(r" {2,}", " ", cleaned)

    # 2. 统计
    char_count = len(cleaned)
    cn_chars = sum(1 for c in cleaned if "\u4e00" <= c <= "\u9fff")
    lang = "zh" if cn_chars / max(char_count, 1) > 0.3 else "en"

    # 3. 敏感词
    found_sensitive = [w for w in SENSITIVE_WORDS if w in cleaned]

    # 4. PII 检测
    phones = PHONE_RE.findall(cleaned)
    id_cards = ID_RE.findall(cleaned)
    has_pii = bool(phones or id_cards)

    # PII 脱敏
    anonymized = PHONE_RE.sub("<PHONE>", cleaned)
    anonymized = ID_RE.sub("<ID_CARD>", anonymized)

    # 5. 质量打分 (0-100)
    score = 100
    if char_count < 10:
        score -= 30
    if has_pii:
        score -= 20
    if found_sensitive:
        score -= 15 * len(found_sensitive)
    if lang != "zh":
        score -= 10
    score = max(0, score)

    return {
        **record,
        "cleaned_text": anonymized,
        "char_count": char_count,
        "language": lang,
        "has_pii": has_pii,
        "pii_types": (["phone"] * len(phones) + ["id_card"] * len(id_cards)) or [],
        "sensitive_words": found_sensitive,
        "quality_score": score,
        "passed": score >= 60 and not has_pii,
    }


# ── 单进程批量处理 ────────────────────────────────────────────
def process_sequential(records: list[dict]) -> list[dict]:
    return [process_record(r) for r in records]


# ── Ray 并行处理 ──────────────────────────────────────────────
def process_with_ray(records: list[dict], num_cpus: int = 4) -> list[dict]:
    import ray

    ray.init(num_cpus=num_cpus, ignore_reinit_error=True,
             log_to_driver=False, include_dashboard=False)

    @ray.remote
    def process_batch(batch: list[dict]) -> list[dict]:
        return [process_record(r) for r in batch]

    # 切分批次
    batch_size = max(1, len(records) // num_cpus)
    batches = [records[i: i + batch_size] for i in range(0, len(records), batch_size)]

    futures = [process_batch.remote(batch) for batch in batches]
    results_nested = ray.get(futures)
    ray.shutdown()

    return [item for batch_result in results_nested for item in batch_result]


def print_stats(results: list[dict], elapsed: float, mode: str):
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pii = sum(1 for r in results if r["has_pii"])
    sensitive = sum(1 for r in results if r["sensitive_words"])
    avg_score = sum(r["quality_score"] for r in results) / total

    throughput = total / elapsed

    print(f"\n  [{mode}]  {total} 条  耗时 {elapsed:.2f}s  "
          f"吞吐量 {throughput:.0f} 条/s")
    print(f"  通过率: {passed/total*100:.1f}%  "
          f"PII: {pii} 条  敏感词: {sensitive} 条  "
          f"平均质量分: {avg_score:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000, help="生成记录数")
    parser.add_argument("--num-cpus", type=int, default=4)
    parser.add_argument("--no-compare", action="store_true",
                        help="只跑 Ray，不做单进程对比")
    parser.add_argument("--heavy", action="store_true",
                        help="模拟重型处理（0.2ms/条，模拟模型推理延迟）")
    parser.add_argument("--out-dir", default="data/ray_output")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global _HEAVY_MODE
    _HEAVY_MODE = args.heavy
    if args.heavy:
        print(f"[重型模式] 每条记录模拟 0.2ms 处理延迟（≈ 模型推理场景）")

    print(f"生成 {args.n} 条模拟文本记录...")
    records = gen_records(args.n)

    report = {"n": args.n, "num_cpus": args.num_cpus}

    # ── 单进程基准 ────────────────────────────────────────────
    if not args.no_compare:
        print("单进程处理...")
        t0 = time.time()
        seq_results = process_sequential(records)
        seq_time = time.time() - t0
        print_stats(seq_results, seq_time, "单进程")
        report["sequential_time"] = round(seq_time, 3)
        report["sequential_throughput"] = round(args.n / seq_time, 1)

    # ── Ray 并行处理 ──────────────────────────────────────────
    print(f"\nRay 并行处理（{args.num_cpus} workers）...")
    t0 = time.time()
    ray_results = process_with_ray(records, num_cpus=args.num_cpus)
    ray_time = time.time() - t0
    print_stats(ray_results, ray_time, f"Ray × {args.num_cpus}")
    report["ray_time"] = round(ray_time, 3)
    report["ray_throughput"] = round(args.n / ray_time, 1)

    if not args.no_compare:
        speedup = report["sequential_time"] / report["ray_time"]
        report["speedup"] = round(speedup, 2)
        print(f"\n  加速比: {speedup:.2f}x  "
              f"({'提升' if speedup > 1 else '未提升，Ray 启动开销较大，建议数据量 > 50K'})")

    # ── 保存结果 ──────────────────────────────────────────────
    out_path = out_dir / f"processed_{args.n//1000}k.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in ray_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计摘要
    total = len(ray_results)
    passed = sum(1 for r in ray_results if r["passed"])
    pii_cnt = sum(1 for r in ray_results if r["has_pii"])
    lang_cnt = Counter(r["language"] for r in ray_results)
    score_buckets = Counter()
    for r in ray_results:
        s = r["quality_score"]
        if s >= 90:
            score_buckets["90-100"] += 1
        elif s >= 70:
            score_buckets["70-89"] += 1
        elif s >= 50:
            score_buckets["50-69"] += 1
        else:
            score_buckets["<50"] += 1

    report["stats"] = {
        "total": total, "passed": passed,
        "pass_rate": round(passed / total * 100, 1),
        "pii_count": pii_cnt,
        "language_dist": dict(lang_cnt),
        "quality_score_dist": dict(score_buckets),
    }

    report_path = out_dir / "ray_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*56}")
    print(f"  Ray 并行处理完成")
    print(f"{'='*56}")
    print(f"  结果文件:  {out_path}  ({total} 条)")
    print(f"  通过率:    {passed}/{total} = {passed/total*100:.1f}%")
    print(f"  PII 发现:  {pii_cnt} 条 → 已脱敏")
    print(f"  语言分布:  {dict(lang_cnt)}")
    print(f"  质量分布:  {dict(score_buckets)}")
    if "speedup" in report:
        print(f"  加速比:    {report['speedup']}x")
    print(f"  报告:      {report_path}")
    print(f"{'='*56}")


if __name__ == "__main__":
    main()
