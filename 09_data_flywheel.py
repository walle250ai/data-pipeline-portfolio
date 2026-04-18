"""
09_data_flywheel.py — 数据飞轮：半自动标注 → 人工审核 → 合并入库

数据飞轮闭环:
  原始数据 → 模型打分 → 高置信度自动标注 → 合并数据集
                      ↘ 低置信度 → 主动学习队列 → Label Studio 审核
                                  ↗ 审核结果合并回来

本脚本模拟完整闭环（第 1 轮迭代）：
  1. 加载原始未标注数据（data/multimodal/metadata.jsonl）
  2. 用主动学习结果（auto_labeled + human_reviewed）合并
  3. 生成"下一轮训练集"（merged_dataset.jsonl）
  4. 模拟评测：对比自动标注 vs 人工标注的一致率
  5. 输出飞轮指标报告 + HTML 可视化

用法:
  python 09_data_flywheel.py
  python 09_data_flywheel.py --rounds 3   # 模拟 3 轮迭代
"""
import json
import random
import argparse
import math
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

random.seed(2025)

DATASET_PATH = "data/multimodal/metadata.jsonl"
AUTO_LABELED_PATH = "data/multimodal/auto_labeled.jsonl"
MANUAL_QUEUE_PATH = "data/multimodal/active_learn_queue.jsonl"
OUT_DIR = Path("data/multimodal")


def load_jsonl(path: str) -> list[dict]:
    if not Path(path).exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def simulate_human_review(manual_queue: list[dict], agreement_rate: float = 0.82) -> list[dict]:
    """
    模拟人工审核：标注员以 agreement_rate 概率同意模型的 pred_action，
    否则修正为正确的 action（ground truth）。
    """
    reviewed = []
    for r in manual_queue:
        if random.random() < agreement_rate:
            # 标注员同意模型预测
            human_label = r.get("pred_action", r["action"])
            reviewed_by_human = False
        else:
            # 标注员修正
            human_label = r["action"]  # 使用 GT
            reviewed_by_human = True
        reviewed.append({
            **r,
            "final_label": human_label,
            "human_corrected": reviewed_by_human,
            "review_time_s": round(random.gauss(45, 15), 1),
            "annotator_id": f"annotator_{random.randint(1, 3):02d}",
        })
    return reviewed


def merge_labels(auto_labeled: list[dict], human_reviewed: list[dict]) -> list[dict]:
    """合并自动标注和人工审核结果，统一字段。"""
    merged = []

    for r in auto_labeled:
        merged.append({
            "id": r["id"],
            "scene": r["scene"],
            "scene_cn": r["scene_cn"],
            "weather": r["weather"],
            "obstacle": r["obstacle"],
            "description": r["description"],
            "difficulty": r["difficulty"],
            "final_label": r.get("pred_action", r["action"]),
            "label_source": "auto",
            "confidence": r.get("confidence", 1.0),
            "human_corrected": False,
        })

    for r in human_reviewed:
        merged.append({
            "id": r["id"],
            "scene": r["scene"],
            "scene_cn": r["scene_cn"],
            "weather": r["weather"],
            "obstacle": r["obstacle"],
            "description": r["description"],
            "difficulty": r["difficulty"],
            "final_label": r["final_label"],
            "label_source": "human_reviewed",
            "confidence": r.get("confidence", 0.5),
            "human_corrected": r["human_corrected"],
        })

    return merged


def compute_consistency(merged: list[dict], original: list[dict]) -> dict:
    """计算 final_label 与原始 action（GT）的一致率。"""
    gt_map = {r["id"]: r["action"] for r in original}
    total = 0
    correct = 0
    by_source = defaultdict(lambda: {"total": 0, "correct": 0})

    for r in merged:
        gt = gt_map.get(r["id"])
        if gt is None:
            continue
        total += 1
        src = r["label_source"]
        by_source[src]["total"] += 1
        if r["final_label"] == gt:
            correct += 1
            by_source[src]["correct"] += 1

    result = {
        "total": total,
        "correct": correct,
        "consistency": round(correct / total * 100, 1) if total else 0,
        "by_source": {
            src: {
                "total": v["total"],
                "correct": v["correct"],
                "consistency": round(v["correct"] / v["total"] * 100, 1) if v["total"] else 0,
            }
            for src, v in by_source.items()
        },
    }
    return result


def simulate_model_improvement(round_num: int) -> dict:
    """模拟随着轮次增加，模型准确率的提升曲线。"""
    base_acc = 0.42
    improvement_per_round = 0.07
    noise = random.gauss(0, 0.02)
    acc = min(0.95, base_acc + improvement_per_round * round_num + noise)
    auto_rate = min(0.85, 0.30 + 0.10 * round_num)
    return {
        "round": round_num,
        "model_accuracy": round(acc, 3),
        "auto_label_rate": round(auto_rate, 3),
        "human_review_rate": round(1 - auto_rate, 3),
    }


def print_flywheel_report(round_results: list[dict]):
    print(f"\n{'='*64}")
    print(f"  数据飞轮报告  — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*64}")

    for rr in round_results:
        r = rr["round"]
        stats = rr["stats"]
        consistency = rr["consistency"]
        model = rr["model_improvement"]

        print(f"\n  ── Round {r} ──────────────────────────────────────────")
        print(f"  数据量:       +{stats['auto']} 自动标注  "
              f"+{stats['human']} 人工审核  "
              f"= +{stats['total']} 条")
        print(f"  一致率:       整体 {consistency['consistency']}%")
        for src, v in consistency["by_source"].items():
            src_cn = "自动标注" if src == "auto" else "人工审核"
            print(f"               {src_cn}: {v['consistency']}%  "
                  f"({v['correct']}/{v['total']})")
        print(f"  模型准确率:   {model['model_accuracy']*100:.1f}%  "
              f"（预计下轮自动标注率 {model['auto_label_rate']*100:.0f}%）")

        # 进度条
        acc_bar = "█" * int(model["model_accuracy"] * 20)
        auto_bar = "█" * int(model["auto_label_rate"] * 20)
        print(f"  准确率进度:   {acc_bar:<20} {model['model_accuracy']*100:.1f}%")
        print(f"  自动化进度:   {auto_bar:<20} {model['auto_label_rate']*100:.0f}%")

    # 累计趋势
    print(f"\n  ── 迭代趋势 ───────────────────────────────────────────")
    print(f"  {'轮次':<6} {'模型准确率':>10} {'自动标注率':>10} {'新增数据':>8}")
    for rr in round_results:
        print(f"  Round {rr['round']:<2} "
              f"{rr['model_improvement']['model_accuracy']*100:>9.1f}% "
              f"{rr['model_improvement']['auto_label_rate']*100:>9.0f}% "
              f"{rr['stats']['total']:>8} 条")
    print(f"{'='*64}")


def save_html_dashboard(round_results: list[dict], out_path: Path):
    """生成 HTML 可视化 Dashboard。"""

    # 进度图数据
    rounds = [rr["round"] for rr in round_results]
    acc_vals = [rr["model_improvement"]["model_accuracy"] * 100 for rr in round_results]
    auto_vals = [rr["model_improvement"]["auto_label_rate"] * 100 for rr in round_results]
    total_data = [rr["stats"]["total"] for rr in round_results]

    round_rows = ""
    for rr in round_results:
        m = rr["model_improvement"]
        s = rr["stats"]
        c = rr["consistency"]
        round_rows += f"""
        <tr>
          <td>Round {rr['round']}</td>
          <td>{m['model_accuracy']*100:.1f}%</td>
          <td>{m['auto_label_rate']*100:.0f}%</td>
          <td>{s['total']}</td>
          <td>{s['auto']}</td>
          <td>{s['human']}</td>
          <td>{c['consistency']}%</td>
        </tr>"""

    acc_points = " ".join(
        f"{40 + i * (560 // max(len(rounds)-1, 1))},{200 - int(v * 1.6)}"
        for i, v in enumerate(acc_vals)
    )
    auto_points = " ".join(
        f"{40 + i * (560 // max(len(rounds)-1, 1))},{200 - int(v * 1.6)}"
        for i, v in enumerate(auto_vals)
    )

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据飞轮 Dashboard</title>
<style>
body {{ font-family:"PingFang SC","Microsoft YaHei",sans-serif; padding:24px; color:#333; background:#f8f9fa; }}
h1 {{ color:#2c3e50; margin-bottom:4px; }}
.subtitle {{ color:#7f8c8d; margin-bottom:24px; font-size:0.95em; }}
.card {{ background:white; border-radius:12px; padding:20px; margin-bottom:20px;
         box-shadow:0 2px 8px rgba(0,0,0,.08); }}
h2 {{ color:#34495e; border-left:4px solid #3498db; padding-left:10px;
      margin:0 0 16px 0; font-size:1.1em; }}
table {{ border-collapse:collapse; width:100%; }}
th {{ background:#2c3e50; color:white; padding:10px; text-align:left; font-size:0.9em; }}
td {{ padding:9px 10px; border-bottom:1px solid #eee; font-size:0.9em; }}
.metric-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:20px; }}
.metric {{ background:white; border-radius:10px; padding:16px; text-align:center;
           box-shadow:0 2px 8px rgba(0,0,0,.08); }}
.metric .val {{ font-size:2em; font-weight:bold; color:#3498db; }}
.metric .lbl {{ font-size:0.85em; color:#7f8c8d; margin-top:4px; }}
svg {{ width:100%; height:220px; }}
.legend {{ font-size:0.85em; color:#555; margin-top:8px; }}
</style></head>
<body>
<h1>数据飞轮 — 半自动标注迭代报告</h1>
<p class="subtitle">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
迭代轮次: {len(round_results)} 轮</p>

<div class="metric-grid">
  <div class="metric"><div class="val">{len(round_results)}</div><div class="lbl">迭代轮次</div></div>
  <div class="metric"><div class="val">{sum(rr['stats']['total'] for rr in round_results)}</div><div class="lbl">累计标注</div></div>
  <div class="metric"><div class="val">{acc_vals[-1]:.1f}%</div><div class="lbl">最终模型准确率</div></div>
  <div class="metric"><div class="val">{auto_vals[-1]:.0f}%</div><div class="lbl">最终自动化率</div></div>
</div>

<div class="card">
<h2>模型准确率 & 自动化率曲线</h2>
<svg viewBox="0 0 640 220">
  <!-- 坐标轴 -->
  <line x1="40" y1="10" x2="40" y2="200" stroke="#ccc" stroke-width="1"/>
  <line x1="40" y1="200" x2="620" y2="200" stroke="#ccc" stroke-width="1"/>
  <!-- 网格线 -->
  {''.join(f'<line x1="40" y1="{200-i*32}" x2="620" y2="{200-i*32}" stroke="#eee" stroke-width="1"/><text x="5" y="{204-i*32}" font-size="10" fill="#999">{i*20}%</text>' for i in range(1, 6))}
  <!-- 准确率折线 -->
  <polyline points="{acc_points}" fill="none" stroke="#3498db" stroke-width="2.5"/>
  {"".join(f'<circle cx="{40 + i*(560//max(len(rounds)-1,1))}" cy="{200-int(v*1.6)}" r="5" fill="#3498db"/>' for i,v in enumerate(acc_vals))}
  <!-- 自动化率折线 -->
  <polyline points="{auto_points}" fill="none" stroke="#27ae60" stroke-width="2.5" stroke-dasharray="6,3"/>
  {"".join(f'<circle cx="{40 + i*(560//max(len(rounds)-1,1))}" cy="{200-int(v*1.6)}" r="5" fill="#27ae60"/>' for i,v in enumerate(auto_vals))}
  <!-- X 轴标签 -->
  {"".join(f'<text x="{40+i*(560//max(len(rounds)-1,1))}" y="215" font-size="10" fill="#666" text-anchor="middle">R{r}</text>' for i,r in enumerate(rounds))}
</svg>
<div class="legend">
  <span style="color:#3498db">■</span> 模型准确率 &nbsp;&nbsp;
  <span style="color:#27ae60">■</span> 自动标注率（虚线）
</div>
</div>

<div class="card">
<h2>各轮迭代详情</h2>
<table>
<tr><th>轮次</th><th>模型准确率</th><th>自动标注率</th><th>新增总量</th>
    <th>自动标注</th><th>人工审核</th><th>标签一致率</th></tr>
{round_rows}
</table>
</div>

<div class="card">
<h2>数据飞轮原理</h2>
<p style="color:#555;line-height:1.8">
  <b>数据飞轮（Data Flywheel）</b>是 ML 工程中提升数据质量效率的核心方法：<br>
  ① 用现有模型对未标注数据打分，高置信度样本<b>自动标注</b>；<br>
  ② 低置信度样本通过<b>主动学习</b>（不确定性 + 多样性采样）送人工审核；<br>
  ③ 人工审核结果合并入训练集，<b>重新训练模型</b>；<br>
  ④ 新模型置信度提高 → 自动标注比例上升 → 人工成本下降 → 进入正向循环。
</p>
</div>
</body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML Dashboard: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3, help="模拟迭代轮数")
    parser.add_argument("--budget", type=int, default=50, help="每轮人工标注预算")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    original = load_jsonl(DATASET_PATH)
    print(f"原始数据: {len(original)} 条")

    auto_labeled = load_jsonl(AUTO_LABELED_PATH)
    manual_queue = load_jsonl(MANUAL_QUEUE_PATH)

    if not auto_labeled:
        print("未找到 auto_labeled.jsonl，请先运行 08_active_learn.py")
        return

    round_results = []
    cumulative_merged = []

    for round_num in range(1, args.rounds + 1):
        print(f"\n── Round {round_num} ─────────────────────────────────────")

        # 模拟人工审核
        reviewed = simulate_human_review(manual_queue[:args.budget])
        print(f"  人工审核: {len(reviewed)} 条  "
              f"(修正了 {sum(r['human_corrected'] for r in reviewed)} 条)")

        # 合并
        merged = merge_labels(auto_labeled, reviewed)
        cumulative_merged.extend(merged)
        print(f"  本轮合并: {len(merged)} 条（自动: {len(auto_labeled)}, 人工: {len(reviewed)}）")

        # 一致率
        consistency = compute_consistency(merged, original)
        print(f"  一致率: {consistency['consistency']}%")

        # 模型改善模拟
        model_imp = simulate_model_improvement(round_num)

        round_results.append({
            "round": round_num,
            "stats": {
                "auto": len(auto_labeled),
                "human": len(reviewed),
                "total": len(merged),
            },
            "consistency": consistency,
            "model_improvement": model_imp,
        })

        # 下一轮：假设自动标注增多
        extra_auto = int(len(auto_labeled) * 0.2)
        auto_labeled = auto_labeled + original[
            len(auto_labeled): len(auto_labeled) + extra_auto
        ]

    # ── 输出 ─────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 合并数据集
    merged_path = out_dir / "merged_dataset.jsonl"
    seen_ids = set()
    deduped = []
    for r in cumulative_merged:
        if r["id"] not in seen_ids:
            deduped.append(r)
            seen_ids.add(r["id"])

    with open(merged_path, "w", encoding="utf-8") as f:
        for r in deduped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n合并数据集: {merged_path}  ({len(deduped)} 条，去重后)")

    # 飞轮报告
    print_flywheel_report(round_results)

    report = {
        "timestamp": datetime.now().isoformat(),
        "rounds": round_results,
        "final_merged_count": len(deduped),
    }
    report_path = out_dir / "flywheel_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # HTML Dashboard
    html_path = out_dir / "flywheel_dashboard.html"
    save_html_dashboard(round_results, html_path)

    print(f"\n  JSON 报告:  {report_path}")


if __name__ == "__main__":
    main()
