"""
04_stats.py — 数据集统计报告

输出: 标签分布、缺失率、标注时长分布、时间线

用法:
  python 04_stats.py --input data/processed/deduped.jsonl
  python 04_stats.py --input data/processed/clean.jsonl --output data/processed/stats.json
"""

import json
import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_stats(records: list[dict]) -> dict:
    total = len(records)
    if total == 0:
        return {"total": 0}

    # 标签分布
    label_counts = Counter(r.get("label", "__missing__") for r in records)

    # 缺失率
    fields = ["id", "image_url", "label", "note", "lead_time_sec", "annotated_at"]
    missing_rates = {}
    for field in fields:
        missing = sum(1 for r in records if not r.get(field) and r.get(field) != 0)
        missing_rates[field] = round(missing / total * 100, 1)

    # 标注时长统计
    lead_times = [r["lead_time_sec"] for r in records if isinstance(r.get("lead_time_sec"), (int, float))]
    lead_stats = {}
    if lead_times:
        lead_stats = {
            "min": round(min(lead_times), 2),
            "max": round(max(lead_times), 2),
            "mean": round(sum(lead_times) / len(lead_times), 2),
            "median": round(sorted(lead_times)[len(lead_times) // 2], 2),
        }

    # 时间线（按日统计标注量）
    date_counts = Counter()
    for r in records:
        ts = r.get("annotated_at", "")
        if ts:
            try:
                date_counts[ts[:10]] += 1
            except Exception:
                pass

    return {
        "total": total,
        "label_distribution": dict(label_counts.most_common()),
        "label_count": len(label_counts),
        "missing_rate_pct": missing_rates,
        "lead_time_stats_sec": lead_stats,
        "annotations_by_date": dict(sorted(date_counts.items())),
    }


def print_report(stats: dict):
    print("\n" + "=" * 50)
    print(f"数据集统计报告")
    print("=" * 50)
    print(f"总条数: {stats['total']}")

    print(f"\n标签分布 ({stats['label_count']} 类):")
    total = stats["total"]
    for label, count in stats["label_distribution"].items():
        bar = "█" * int(count / total * 30)
        print(f"  {label:<15} {count:>3} 条  {count/total*100:5.1f}%  {bar}")

    print("\n字段缺失率:")
    for field, rate in stats["missing_rate_pct"].items():
        flag = " ⚠" if rate > 0 else ""
        print(f"  {field:<20} {rate:5.1f}%{flag}")

    if stats.get("lead_time_stats_sec"):
        lt = stats["lead_time_stats_sec"]
        print(f"\n标注时长 (秒):")
        print(f"  最短 {lt['min']}s  最长 {lt['max']}s  均值 {lt['mean']}s  中位数 {lt['median']}s")

    if stats.get("annotations_by_date"):
        print("\n按日标注量:")
        for date, count in stats["annotations_by_date"].items():
            print(f"  {date}  {count} 条")

    print("=" * 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/deduped.jsonl")
    parser.add_argument("--output", default=None, help="同时保存 JSON 报告到此路径")
    args = parser.parse_args()

    records = load_jsonl(Path(args.input))
    stats = compute_stats(records)
    print_report(stats)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已保存: {args.output}")


if __name__ == "__main__":
    main()
