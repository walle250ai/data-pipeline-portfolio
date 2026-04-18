"""
10_iaa_metrics.py — 标注一致性评估 (Inter-Annotator Agreement)

三种 IAA 指标：
  Cohen's Kappa     — 两个标注员，校正随机一致性
  Fleiss' Kappa     — N 个标注员，每样本由相同人数标注
  Krippendorff's α  — 最通用：任意标注员数、缺失值、名义/序数/区间量表

数据来源：模拟 3 名标注员对 500 条具身场景数据的标注结果
          （基于 data/multimodal/metadata.jsonl + 人为引入不一致）

输出：
  data/iaa/annotations_raw.jsonl     — 原始多标注员数据
  data/iaa/iaa_report.json           — 详细指标
  data/iaa/iaa_report.html           — 可视化报告

用法：
  python 10_iaa_metrics.py                # 使用已有多模态数据
  python 10_iaa_metrics.py --n-items 200  # 使用前 200 条
"""
import json
import math
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations

random.seed(2025)

ANNOTATORS = ["annotator_01", "annotator_02", "annotator_03"]

# 标签体系：动作分类（简化为 5 类）
LABEL_MAP = {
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
LABELS = ["go_straight", "turn_left", "turn_right", "slow_down", "stop"]


def load_records(path: str, limit: int = None) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if limit:
        records = records[:limit]
    return records


def simulate_annotations(records: list[dict]) -> list[dict]:
    """
    模拟 3 位标注员的标注结果。
    - annotator_01: 高质量标注员（准确率 92%）
    - annotator_02: 中等质量（准确率 78%）
    - annotator_03: 新手标注员（准确率 65%），对 hard 样本更不稳定
    """
    annotator_config = {
        "annotator_01": {"base_acc": 0.92, "hard_penalty": 0.05},
        "annotator_02": {"base_acc": 0.78, "hard_penalty": 0.12},
        "annotator_03": {"base_acc": 0.65, "hard_penalty": 0.20},
    }

    annotated = []
    for r in records:
        gt_label = LABEL_MAP.get(r.get("action", ""), "go_straight")
        item = {
            "id": r["id"],
            "scene": r.get("scene", ""),
            "difficulty": r.get("difficulty", "medium"),
            "description": r.get("description", ""),
            "gt_label": gt_label,
            "annotations": {},
        }

        for ann, cfg in annotator_config.items():
            acc = cfg["base_acc"]
            if r.get("difficulty") == "hard":
                acc -= cfg["hard_penalty"]
            if r.get("difficulty") == "easy":
                acc = min(0.99, acc + 0.05)

            if random.random() < acc:
                label = gt_label
            else:
                # 错误时倾向于混淆相近标签
                confusion = {
                    "go_straight": ["slow_down", "turn_left"],
                    "slow_down": ["go_straight", "stop"],
                    "stop": ["slow_down", "go_straight"],
                    "turn_left": ["turn_right", "go_straight"],
                    "turn_right": ["turn_left", "go_straight"],
                }
                wrong_pool = confusion.get(gt_label, LABELS)
                label = random.choice([l for l in wrong_pool if l != gt_label] or LABELS)

            item["annotations"][ann] = label

        annotated.append(item)
    return annotated


# ── Cohen's Kappa（两个标注员）────────────────────────────────
def cohen_kappa(labels_a: list, labels_b: list) -> float:
    """
    Cohen's Kappa = (P_o - P_e) / (1 - P_e)
    P_o: 实际一致率
    P_e: 期望一致率（随机）
    """
    assert len(labels_a) == len(labels_b)
    n = len(labels_a)
    if n == 0:
        return 0.0

    # 实际一致率
    p_o = sum(a == b for a, b in zip(labels_a, labels_b)) / n

    # 期望一致率
    cnt_a = Counter(labels_a)
    cnt_b = Counter(labels_b)
    p_e = sum(cnt_a[l] / n * cnt_b[l] / n for l in set(labels_a) | set(labels_b))

    if p_e >= 1.0:
        return 1.0
    return round((p_o - p_e) / (1 - p_e), 4)


# ── Fleiss' Kappa（N 个标注员）───────────────────────────────
def fleiss_kappa(annotations: list[dict[str, str]], annotators: list[str]) -> float:
    """
    Fleiss' Kappa 适用于每个样本有相同数量标注员的情况。
    κ = (P̄ - P̄_e) / (1 - P̄_e)
    """
    n_items = len(annotations)
    n_raters = len(annotators)
    all_labels = sorted(LABELS)
    k = len(all_labels)

    # 构建 n_items × k 矩阵（每格 = 该标注员给该标签的人数）
    matrix = []
    for item in annotations:
        row = {l: 0 for l in all_labels}
        for ann in annotators:
            lbl = item["annotations"].get(ann)
            if lbl in row:
                row[lbl] += 1
        matrix.append([row[l] for l in all_labels])

    # P_i（每个样本内部的一致率）
    P_i_list = []
    for row in matrix:
        n_j_sum = sum(r * (r - 1) for r in row)
        P_i = n_j_sum / (n_raters * (n_raters - 1)) if n_raters > 1 else 0
        P_i_list.append(P_i)
    P_bar = sum(P_i_list) / n_items

    # P_j（每个标签的边际概率）
    total_ratings = n_items * n_raters
    P_j = [sum(matrix[i][j] for i in range(n_items)) / total_ratings for j in range(k)]
    P_e = sum(p ** 2 for p in P_j)

    if P_e >= 1.0:
        return 1.0
    return round((P_bar - P_e) / (1 - P_e), 4)


# ── Krippendorff's Alpha（最通用）────────────────────────────
def krippendorff_alpha(annotations: list[dict[str, str]], annotators: list[str],
                       level: str = "nominal") -> float:
    """
    Krippendorff's α = 1 - D_o / D_e
    D_o: 观测不一致量
    D_e: 期望不一致量（基于标签分布）
    nominal: δ(c,k) = 0 if c==k else 1
    """
    # 构建标注矩阵（保留缺失值）
    items = annotations
    all_labels = sorted(LABELS)
    label2idx = {l: i for i, l in enumerate(all_labels)}

    # 收集所有配对
    D_o = 0.0
    n_pairs_o = 0

    for item in items:
        vals = [item["annotations"].get(ann) for ann in annotators
                if item["annotations"].get(ann) is not None]
        for v1, v2 in combinations(vals, 2):
            if level == "nominal":
                D_o += 0 if v1 == v2 else 1
            n_pairs_o += 1

    # 期望不一致量
    all_vals = []
    for item in items:
        for ann in annotators:
            v = item["annotations"].get(ann)
            if v is not None:
                all_vals.append(v)
    n = len(all_vals)
    cnt = Counter(all_vals)

    D_e = 0.0
    for l1 in all_labels:
        for l2 in all_labels:
            if l1 != l2 or level == "nominal":
                delta = 0 if l1 == l2 else 1
                D_e += delta * cnt[l1] * cnt[l2]
    D_e /= (n * (n - 1)) if n > 1 else 1

    if n_pairs_o == 0 or D_e == 0:
        return 1.0

    D_o_norm = D_o / n_pairs_o
    return round(1 - D_o_norm / D_e, 4)


# ── 差异分析 ─────────────────────────────────────────────────
def disagreement_analysis(annotations: list[dict], annotators: list[str]) -> dict:
    """分析哪些类别、难度、场景的一致性最差。"""
    total = len(annotations)
    full_agree = 0
    by_diff = defaultdict(lambda: {"total": 0, "agree": 0})
    by_scene = defaultdict(lambda: {"total": 0, "agree": 0})
    by_label = defaultdict(lambda: {"total": 0, "agree": 0})
    confusion_pairs = Counter()

    for item in annotations:
        vals = [item["annotations"].get(ann) for ann in annotators]
        vals = [v for v in vals if v is not None]
        all_same = len(set(vals)) == 1

        diff = item.get("difficulty", "medium")
        scene = item.get("scene", "unknown")
        gt = item.get("gt_label", "")

        by_diff[diff]["total"] += 1
        by_scene[scene]["total"] += 1
        by_label[gt]["total"] += 1

        if all_same:
            full_agree += 1
            by_diff[diff]["agree"] += 1
            by_scene[scene]["agree"] += 1
            by_label[gt]["agree"] += 1
        else:
            # 记录冲突对
            for a1, a2 in combinations(annotators, 2):
                v1 = item["annotations"].get(a1)
                v2 = item["annotations"].get(a2)
                if v1 and v2 and v1 != v2:
                    pair = tuple(sorted([v1, v2]))
                    confusion_pairs[pair] += 1

    return {
        "full_agreement_rate": round(full_agree / total * 100, 1) if total else 0,
        "by_difficulty": {
            d: {"rate": round(v["agree"] / v["total"] * 100, 1) if v["total"] else 0, **v}
            for d, v in by_diff.items()
        },
        "by_scene": {
            s: {"rate": round(v["agree"] / v["total"] * 100, 1) if v["total"] else 0, **v}
            for s, v in by_scene.items()
        },
        "by_label": {
            l: {"rate": round(v["agree"] / v["total"] * 100, 1) if v["total"] else 0, **v}
            for l, v in by_label.items()
        },
        "top_confusion_pairs": [
            {"pair": list(p), "count": c}
            for p, c in confusion_pairs.most_common(5)
        ],
    }


# ── 解释 Kappa ───────────────────────────────────────────────
def interpret_kappa(k: float) -> str:
    if k < 0:
        return "差（低于随机）"
    elif k < 0.20:
        return "轻微一致"
    elif k < 0.40:
        return "尚可"
    elif k < 0.60:
        return "中等一致"
    elif k < 0.80:
        return "较好一致"
    elif k < 1.0:
        return "高度一致"
    else:
        return "完全一致"


def print_report(metrics: dict, disagree: dict):
    print(f"\n{'='*60}")
    print(f"  标注一致性评估报告 (IAA)")
    print(f"{'='*60}")
    print(f"\n  样本数: {metrics['n_items']}  标注员: {len(ANNOTATORS)} 名\n")

    print("  ── 总体指标 ──────────────────────────────────────────")
    for ann_pair, kappa in metrics["cohen_kappa"].items():
        interp = interpret_kappa(kappa)
        print(f"  Cohen's κ  ({ann_pair}): {kappa:+.4f}  [{interp}]")

    fk = metrics["fleiss_kappa"]
    print(f"\n  Fleiss'  κ  (3人整体):  {fk:+.4f}  [{interpret_kappa(fk)}]")

    ka = metrics["krippendorff_alpha"]
    print(f"  Krippendorff α:         {ka:+.4f}  [{interpret_kappa(ka)}]")

    print(f"\n  全员一致率: {disagree['full_agreement_rate']}%")

    print("\n  ── 难度维度一致率 ────────────────────────────────────")
    for diff in ["easy", "medium", "hard"]:
        s = disagree["by_difficulty"].get(diff, {})
        if s:
            bar = "█" * int(s["rate"] / 100 * 20)
            print(f"  {diff:<8} {s['rate']:5.1f}%  {bar}  ({s['agree']}/{s['total']})")

    print("\n  ── 最常见冲突标签对 ──────────────────────────────────")
    for p in disagree["top_confusion_pairs"]:
        print(f"  {' vs '.join(p['pair']):<35} {p['count']} 次")

    print(f"\n  ── 标注员个人准确率（vs GT）─────────────────────────")
    for ann, acc in metrics["annotator_accuracy"].items():
        bar = "█" * int(acc / 100 * 20)
        print(f"  {ann}  {acc:5.1f}%  {bar}")
    print(f"{'='*60}")


def save_html_report(metrics: dict, disagree: dict, out_path: Path):
    fk = metrics["fleiss_kappa"]
    ka = metrics["krippendorff_alpha"]
    color = "#27ae60" if fk >= 0.6 else "#e67e22" if fk >= 0.4 else "#e74c3c"

    kappa_rows = ""
    for pair, k in metrics["cohen_kappa"].items():
        interp = interpret_kappa(k)
        k_color = "#27ae60" if k >= 0.6 else "#e67e22" if k >= 0.4 else "#e74c3c"
        kappa_rows += f"<tr><td>{pair}</td><td style='color:{k_color};font-weight:bold'>{k:+.4f}</td><td>{interp}</td></tr>"

    diff_rows = ""
    for diff in ["easy", "medium", "hard"]:
        s = disagree["by_difficulty"].get(diff, {})
        if s:
            bw = int(s["rate"])
            diff_rows += f"<tr><td>{diff}</td><td>{s['agree']}/{s['total']}</td><td><div style='background:#e0e0e0;width:200px;height:16px;border-radius:4px'><div style='background:#3498db;width:{bw}%;height:100%;border-radius:4px'></div></div></td><td>{s['rate']}%</td></tr>"

    acc_rows = ""
    for ann, acc in metrics["annotator_accuracy"].items():
        bw = int(acc)
        acc_color = "#27ae60" if acc >= 85 else "#e67e22" if acc >= 70 else "#e74c3c"
        acc_rows += f"<tr><td>{ann}</td><td><div style='background:#e0e0e0;width:200px;height:16px;border-radius:4px'><div style='background:{acc_color};width:{bw}%;height:100%;border-radius:4px'></div></div></td><td style='color:{acc_color}'>{acc:.1f}%</td></tr>"

    confusion_rows = ""
    for p in disagree["top_confusion_pairs"]:
        confusion_rows += f"<tr><td>{p['pair'][0]}</td><td>{p['pair'][1]}</td><td>{p['count']}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>IAA 标注一致性报告</title>
<style>
body{{font-family:"PingFang SC","Microsoft YaHei",sans-serif;padding:24px;color:#333;background:#f8f9fa}}
h1{{color:#2c3e50}}h2{{color:#34495e;border-left:4px solid #3498db;padding-left:10px;margin:0 0 16px 0;font-size:1.1em}}
.card{{background:white;border-radius:12px;padding:20px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
.metric-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:20px}}
.metric{{background:white;border-radius:10px;padding:16px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
.metric .val{{font-size:2em;font-weight:bold;color:#3498db}}.metric .lbl{{font-size:.85em;color:#7f8c8d;margin-top:4px}}
table{{border-collapse:collapse;width:100%}}
th{{background:#2c3e50;color:white;padding:10px;text-align:left;font-size:.9em}}
td{{padding:9px 10px;border-bottom:1px solid #eee;font-size:.9em}}
.fleiss-box{{display:inline-block;background:{color};color:white;border-radius:12px;padding:16px 32px;font-size:2.5em;font-weight:bold;margin:12px 0}}
</style></head><body>
<h1>IAA 标注一致性评估报告</h1>
<p style="color:#7f8c8d">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')} | 样本数: {metrics['n_items']} | 标注员: {len(ANNOTATORS)} 名</p>

<div class="metric-grid">
  <div class="metric"><div class="val">{metrics['n_items']}</div><div class="lbl">标注样本数</div></div>
  <div class="metric"><div class="val">{len(ANNOTATORS)}</div><div class="lbl">标注员数</div></div>
  <div class="metric"><div class="val" style="color:{color}">{fk:+.3f}</div><div class="lbl">Fleiss' κ</div></div>
  <div class="metric"><div class="val">{disagree['full_agreement_rate']}%</div><div class="lbl">全员一致率</div></div>
</div>

<div class="card">
<h2>核心指标</h2>
<p>Fleiss' Kappa（整体）: <span class="fleiss-box">{fk:+.3f}</span> &nbsp; {interpret_kappa(fk)}</p>
<p>Krippendorff's α: <b>{ka:+.4f}</b> &nbsp; {interpret_kappa(ka)}</p>
<table><tr><th>标注员对</th><th>Cohen's κ</th><th>解释</th></tr>{kappa_rows}</table>
<p style="color:#888;font-size:.85em;margin-top:12px">
κ 解释：&lt;0.20 轻微 | 0.20-0.40 尚可 | 0.40-0.60 中等 | 0.60-0.80 较好 | ≥0.80 高度一致
</p>
</div>

<div class="card">
<h2>难度维度一致率</h2>
<table><tr><th>难度</th><th>一致/总计</th><th>进度</th><th>一致率</th></tr>{diff_rows}</table>
</div>

<div class="card">
<h2>标注员个人准确率（对比 Ground Truth）</h2>
<table><tr><th>标注员</th><th>准确率进度</th><th>准确率</th></tr>{acc_rows}</table>
</div>

<div class="card">
<h2>最常见混淆标签对</h2>
<table><tr><th>标签 A</th><th>标签 B</th><th>冲突次数</th></tr>{confusion_rows}</table>
<p style="color:#888;font-size:.85em;margin-top:8px">这些标签对是最容易混淆的，建议在标注指南中增加具体区分说明。</p>
</div>
</body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 报告: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/multimodal/metadata.jsonl")
    parser.add_argument("--n-items", type=int, default=500)
    parser.add_argument("--out-dir", default="data/iaa")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args.dataset, limit=args.n_items)
    print(f"加载数据: {len(records)} 条")

    print("模拟 3 名标注员的标注结果...")
    annotated = simulate_annotations(records)

    # 保存原始标注数据
    raw_path = out_dir / "annotations_raw.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for item in annotated:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"原始标注: {raw_path}")

    # ── 计算各指标 ───────────────────────────────────────────
    # Cohen's Kappa（两两之间）
    cohen_kappas = {}
    for a1, a2 in combinations(ANNOTATORS, 2):
        labels_a = [item["annotations"].get(a1, "") for item in annotated]
        labels_b = [item["annotations"].get(a2, "") for item in annotated]
        k = cohen_kappa(labels_a, labels_b)
        pair_name = f"{a1[-2:]} vs {a2[-2:]}"
        cohen_kappas[pair_name] = k

    # Fleiss' Kappa
    fk = fleiss_kappa(annotated, ANNOTATORS)

    # Krippendorff's Alpha
    ka = krippendorff_alpha(annotated, ANNOTATORS)

    # 标注员个人准确率
    ann_accuracy = {}
    for ann in ANNOTATORS:
        correct = sum(
            1 for item in annotated
            if item["annotations"].get(ann) == item["gt_label"]
        )
        ann_accuracy[ann] = round(correct / len(annotated) * 100, 1)

    metrics = {
        "n_items": len(annotated),
        "n_annotators": len(ANNOTATORS),
        "cohen_kappa": cohen_kappas,
        "fleiss_kappa": fk,
        "krippendorff_alpha": ka,
        "annotator_accuracy": ann_accuracy,
    }

    # 差异分析
    disagree = disagreement_analysis(annotated, ANNOTATORS)
    metrics["disagreement"] = disagree

    # 保存报告
    report_path = out_dir / "iaa_report.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print_report(metrics, disagree)

    html_path = out_dir / "iaa_report.html"
    save_html_report(metrics, disagree, html_path)
    print(f"JSON 报告: {report_path}")


if __name__ == "__main__":
    main()
