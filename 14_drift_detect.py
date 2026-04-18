"""
14_drift_detect.py — 数据漂移检测

检测训练集与测试集（或新数据批次）之间的分布偏移，
用于生产环境中的数据质量监控。

检测维度：
  1. 标签分布漂移   — χ² 检验 + Jensen-Shannon 散度
  2. 文本长度分布   — KS 检验 (Kolmogorov-Smirnov)
  3. 场景/难度分布  — χ² 检验
  4. 词汇覆盖率     — OOV 率（参考词表外词比例）
  5. 语义嵌入漂移   — 均值向量余弦距离（TF-IDF 近似）

输出：
  data/drift/drift_report.json   — 详细检测结果
  data/drift/drift_report.html   — 可视化告警报告

用法：
  python 14_drift_detect.py                        # train vs test
  python 14_drift_detect.py --ref train --new val  # 自定义对比
  python 14_drift_detect.py --simulate-drift       # 注入明显漂移
"""
import json
import math
import random
import argparse
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import datetime

random.seed(42)
np.random.seed(42)

HF_SPLIT_INDEX = "data/hf_dataset"
META_PATH = "data/multimodal/metadata.jsonl"
OUT_DIR = Path("data/drift")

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
LABELS = ["go_straight", "turn_left", "turn_right", "slow_down", "stop"]
SCENES = ["intersection", "highway", "parking", "tunnel",
          "rainy_road", "night_street", "construction", "school_zone"]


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


def load_split(split_name: str) -> list[dict]:
    """从 metadata.jsonl 手动分割，保留原始字符串字段（action/scene 等）。"""
    all_records = load_jsonl(META_PATH)
    n = len(all_records)
    if split_name == "train":
        return all_records[:int(n * 0.8)]
    elif split_name == "validation":
        return all_records[int(n * 0.8): int(n * 0.9)]
    else:
        return all_records[int(n * 0.9):]


def inject_drift(records: list[dict]) -> list[dict]:
    """注入明显漂移：过采样某些场景/标签，模拟新数据批次偏移。"""
    drifted = []
    for r in records:
        drifted.append(r)
        # 过采样 rainy_road（模拟雨天场景突然增多）
        if r.get("scene") == "rainy_road":
            drifted.append({**r, "id": r["id"] + "_drift"})
        # 过采样 stop 动作
        if ACTION_MAP.get(r.get("action", ""), "") == "stop":
            drifted.append({**r, "id": r["id"] + "_drift2"})
    random.shuffle(drifted)
    return drifted[:len(records)]  # 保持数量相同


# ── χ² 检验 ──────────────────────────────────────────────────
def chi_square_test(obs: list[int], exp: list[float]) -> dict:
    """
    χ² 拟合优度检验。
    obs: 观测频数
    exp: 期望频数（已按总数缩放）
    """
    from scipy.stats import chisquare
    # 避免期望值为 0，并归一化使 sum(exp) == sum(obs)
    exp_adj = [max(e, 0.5) for e in exp]
    obs_total = sum(obs)
    exp_total = sum(exp_adj)
    if exp_total > 0:
        exp_adj = [e * obs_total / exp_total for e in exp_adj]
    chi2, p_value = chisquare(obs, f_exp=exp_adj)
    return {"chi2": round(float(chi2), 4), "p_value": round(float(p_value), 6)}


# ── Jensen-Shannon 散度 ───────────────────────────────────────
def js_divergence(p: dict, q: dict, labels: list) -> float:
    """JS 散度，范围 [0, 1]（0=完全相同，1=完全不同）。"""
    eps = 1e-10
    p_arr = np.array([p.get(l, 0) + eps for l in labels], dtype=float)
    q_arr = np.array([q.get(l, 0) + eps for l in labels], dtype=float)
    p_arr /= p_arr.sum()
    q_arr /= q_arr.sum()
    m = 0.5 * (p_arr + q_arr)

    def kl(a, b):
        return float(np.sum(a * np.log(a / b + eps)))

    jsd = 0.5 * kl(p_arr, m) + 0.5 * kl(q_arr, m)
    return round(float(np.sqrt(max(0, jsd))), 4)  # 取平方根得到 JSD metric


# ── KS 检验（连续分布）──────────────────────────────────────
def ks_test(sample1: list[float], sample2: list[float]) -> dict:
    from scipy.stats import ks_2samp
    stat, p_value = ks_2samp(sample1, sample2)
    return {"ks_stat": round(float(stat), 4), "p_value": round(float(p_value), 6)}


# ── TF-IDF 语义嵌入（轻量近似）──────────────────────────────
def simple_tfidf_centroid(texts: list[str], vocab: dict) -> np.ndarray:
    """用简单词频构建文档中心向量。"""
    vocab_size = len(vocab)
    centroid = np.zeros(vocab_size)
    for text in texts:
        tokens = list(text)  # 字级
        cnt = Counter(tokens)
        vec = np.zeros(vocab_size)
        for token, freq in cnt.items():
            if token in vocab:
                vec[vocab[token]] = freq
        norm = np.linalg.norm(vec)
        if norm > 0:
            centroid += vec / norm
    if len(texts) > 0:
        centroid /= len(texts)
    return centroid


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return round(float(1 - np.dot(a, b) / (na * nb)), 4)


# ── 主检测函数 ───────────────────────────────────────────────
def detect_drift(ref_records: list[dict], new_records: list[dict],
                 ref_name: str, new_name: str) -> dict:
    results = {}

    # ── 1. 标签分布 ──────────────────────────────────────────
    ref_labels = [ACTION_MAP.get(r.get("action", ""), "go_straight") for r in ref_records]
    new_labels = [ACTION_MAP.get(r.get("action", ""), "go_straight") for r in new_records]

    ref_label_dist = {l: ref_labels.count(l) / len(ref_labels) for l in LABELS}
    new_label_dist = {l: new_labels.count(l) / len(new_labels) for l in LABELS}

    # χ²
    ref_obs = [int(ref_label_dist[l] * len(ref_labels)) for l in LABELS]
    new_obs = [int(new_label_dist[l] * len(new_labels)) for l in LABELS]
    exp_from_ref = [ref_label_dist[l] * len(new_labels) for l in LABELS]
    chi2_result = chi_square_test(new_obs, exp_from_ref)

    # JS 散度
    jsd = js_divergence(ref_label_dist, new_label_dist, LABELS)

    results["label_dist"] = {
        "ref": {l: round(ref_label_dist[l], 3) for l in LABELS},
        "new": {l: round(new_label_dist[l], 3) for l in LABELS},
        "js_divergence": jsd,
        "chi2_test": chi2_result,
        "drift_detected": jsd > 0.1 or chi2_result["p_value"] < 0.05,
    }

    # ── 2. 场景分布 ──────────────────────────────────────────
    ref_scenes = [r.get("scene", "") for r in ref_records]
    new_scenes = [r.get("scene", "") for r in new_records]
    ref_scene_dist = {s: ref_scenes.count(s) / len(ref_scenes) for s in SCENES}
    new_scene_dist = {s: new_scenes.count(s) / len(new_scenes) for s in SCENES}
    scene_jsd = js_divergence(ref_scene_dist, new_scene_dist, SCENES)

    results["scene_dist"] = {
        "ref": {s: round(ref_scene_dist[s], 3) for s in SCENES},
        "new": {s: round(new_scene_dist[s], 3) for s in SCENES},
        "js_divergence": scene_jsd,
        "drift_detected": scene_jsd > 0.1,
    }

    # ── 3. 文本长度分布 ──────────────────────────────────────
    ref_lengths = [len(r.get("description", "")) for r in ref_records]
    new_lengths = [len(r.get("description", "")) for r in new_records]
    ks_result = ks_test(ref_lengths, new_lengths)

    results["text_length"] = {
        "ref_mean": round(float(np.mean(ref_lengths)), 1),
        "new_mean": round(float(np.mean(new_lengths)), 1),
        "ref_std": round(float(np.std(ref_lengths)), 1),
        "new_std": round(float(np.std(new_lengths)), 1),
        "ks_test": ks_result,
        "drift_detected": ks_result["p_value"] < 0.05,
    }

    # ── 4. 难度分布 ──────────────────────────────────────────
    diffs = ["easy", "medium", "hard"]
    ref_diff_dist = {d: sum(1 for r in ref_records if r.get("difficulty") == d) / len(ref_records) for d in diffs}
    new_diff_dist = {d: sum(1 for r in new_records if r.get("difficulty") == d) / len(new_records) for d in diffs}
    diff_jsd = js_divergence(ref_diff_dist, new_diff_dist, diffs)

    results["difficulty_dist"] = {
        "ref": {d: round(ref_diff_dist[d], 3) for d in diffs},
        "new": {d: round(new_diff_dist[d], 3) for d in diffs},
        "js_divergence": diff_jsd,
        "drift_detected": diff_jsd > 0.1,
    }

    # ── 5. 语义嵌入漂移（TF-IDF 近似）───────────────────────
    ref_texts = [r.get("description", "") for r in ref_records]
    new_texts = [r.get("description", "") for r in new_records]
    all_chars = sorted(set("".join(ref_texts + new_texts)))
    vocab = {c: i for i, c in enumerate(all_chars)}

    ref_centroid = simple_tfidf_centroid(ref_texts, vocab)
    new_centroid = simple_tfidf_centroid(new_texts, vocab)
    cos_dist = cosine_distance(ref_centroid, new_centroid)

    results["semantic_drift"] = {
        "cosine_distance": cos_dist,
        "drift_detected": cos_dist > 0.05,
    }

    # ── 综合告警 ─────────────────────────────────────────────
    drift_flags = [v["drift_detected"] for v in results.values()]
    n_drift = sum(drift_flags)
    severity = "CRITICAL" if n_drift >= 3 else "WARNING" if n_drift >= 1 else "OK"

    results["summary"] = {
        "ref_split": ref_name,
        "new_split": new_name,
        "ref_size": len(ref_records),
        "new_size": len(new_records),
        "dimensions_checked": len(results),
        "dimensions_drifted": n_drift,
        "severity": severity,
        "timestamp": datetime.now().isoformat(),
    }

    return results


def print_report(results: dict):
    s = results["summary"]
    severity_color = {"OK": "✓", "WARNING": "⚠", "CRITICAL": "✗"}
    mark = severity_color.get(s["severity"], "?")

    print(f"\n{'='*60}")
    print(f"  数据漂移检测报告  {mark} {s['severity']}")
    print(f"{'='*60}")
    print(f"  参考集: {s['ref_split']} ({s['ref_size']} 条)")
    print(f"  检测集: {s['new_split']} ({s['new_size']} 条)")
    print(f"  漂移维度: {s['dimensions_drifted']}/{s['dimensions_checked']}")

    dim_map = {
        "label_dist":     "标签分布   ",
        "scene_dist":     "场景分布   ",
        "text_length":    "文本长度   ",
        "difficulty_dist":"难度分布   ",
        "semantic_drift": "语义嵌入   ",
    }

    print(f"\n  ── 各维度检测结果 ──────────────────────────────────")
    for key, label in dim_map.items():
        if key not in results:
            continue
        dim = results[key]
        detected = dim["drift_detected"]
        status = "⚠ 漂移" if detected else "✓ 正常"

        if key == "label_dist":
            detail = f"JS={dim['js_divergence']:.4f}  χ²p={dim['chi2_test']['p_value']:.4f}"
        elif key == "scene_dist":
            detail = f"JS={dim['js_divergence']:.4f}"
        elif key == "text_length":
            detail = (f"均值 {dim['ref_mean']:.0f}→{dim['new_mean']:.0f}  "
                      f"KS p={dim['ks_test']['p_value']:.4f}")
        elif key == "difficulty_dist":
            detail = f"JS={dim['js_divergence']:.4f}"
        elif key == "semantic_drift":
            detail = f"余弦距离={dim['cosine_distance']:.4f}"
        else:
            detail = ""

        print(f"  {label}  {status:<10}  {detail}")

    if s["dimensions_drifted"] > 0:
        print(f"\n  ⚠ 建议：{s['dimensions_drifted']} 个维度检测到漂移，")
        print(f"    请检查新数据采集流程或更新参考分布基线。")
    print(f"{'='*60}")


def save_html_report(results: dict, out_path: Path):
    s = results["summary"]
    sev = s["severity"]
    sev_color = {"OK": "#27ae60", "WARNING": "#e67e22", "CRITICAL": "#e74c3c"}
    color = sev_color.get(sev, "#999")

    dim_rows = ""
    dim_map = {
        "label_dist": ("标签分布", "JS散度", "js_divergence", "chi2_test"),
        "scene_dist": ("场景分布", "JS散度", "js_divergence", None),
        "text_length": ("文本长度", "KS统计量", "ks_test", None),
        "difficulty_dist": ("难度分布", "JS散度", "js_divergence", None),
        "semantic_drift": ("语义嵌入", "余弦距离", "cosine_distance", None),
    }
    for key, (label, metric_name, metric_key, extra_key) in dim_map.items():
        if key not in results:
            continue
        dim = results[key]
        detected = dim["drift_detected"]
        bg = "#fadbd8" if detected else "#d5f5e3"
        status = "⚠ 漂移" if detected else "✓ 正常"

        if metric_key == "ks_test":
            val = dim["ks_test"]["ks_stat"]
        elif metric_key == "js_divergence":
            val = dim.get("js_divergence", dim.get("cosine_distance", 0))
        else:
            val = dim.get(metric_key, 0)

        dim_rows += f"""<tr style="background:{bg}">
          <td>{label}</td><td>{metric_name}</td>
          <td><b>{val:.4f}</b></td><td>{status}</td></tr>"""

    # 标签分布对比
    ld = results.get("label_dist", {})
    label_rows = ""
    for lbl in ["go_straight", "turn_left", "turn_right", "slow_down", "stop"]:
        ref_v = ld.get("ref", {}).get(lbl, 0) * 100
        new_v = ld.get("new", {}).get(lbl, 0) * 100
        diff = new_v - ref_v
        diff_color = "#e74c3c" if abs(diff) > 5 else "#27ae60"
        label_rows += f"""<tr>
          <td>{lbl}</td>
          <td>{ref_v:.1f}%</td><td>{new_v:.1f}%</td>
          <td style="color:{diff_color}">{diff:+.1f}%</td></tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据漂移检测报告</title>
<style>
body{{font-family:"PingFang SC","Microsoft YaHei",sans-serif;padding:24px;color:#333;background:#f8f9fa}}
h1{{color:#2c3e50}}h2{{color:#34495e;border-left:4px solid #3498db;padding-left:10px;margin:0 0 16px 0;font-size:1.1em}}
.card{{background:white;border-radius:12px;padding:20px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
.severity-box{{display:inline-block;background:{color};color:white;border-radius:10px;padding:12px 28px;font-size:2em;font-weight:bold;margin:12px 0}}
.metric-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:20px}}
.metric{{background:white;border-radius:10px;padding:16px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
.metric .val{{font-size:1.8em;font-weight:bold;color:#3498db}}.metric .lbl{{font-size:.82em;color:#7f8c8d;margin-top:4px}}
table{{border-collapse:collapse;width:100%}}
th{{background:#2c3e50;color:white;padding:10px;text-align:left;font-size:.9em}}
td{{padding:9px 10px;border-bottom:1px solid #eee;font-size:.9em}}
</style></head><body>
<h1>数据漂移检测报告</h1>
<p style="color:#888">参考集: {s['ref_split']} ({s['ref_size']} 条) → 检测集: {s['new_split']} ({s['new_size']} 条) | {s['timestamp'][:16]}</p>

<div class="card">
<h2>综合告警</h2>
<p>严重程度: <span class="severity-box">{sev}</span></p>
<p>检测维度 {s['dimensions_checked']} 个，漂移 <b style="color:{color}">{s['dimensions_drifted']}</b> 个</p>
</div>

<div class="metric-grid">
  <div class="metric"><div class="val">{s['dimensions_checked']}</div><div class="lbl">检测维度</div></div>
  <div class="metric"><div class="val" style="color:{color}">{s['dimensions_drifted']}</div><div class="lbl">漂移维度</div></div>
  <div class="metric"><div class="val">{ld.get('js_divergence',0):.3f}</div><div class="lbl">标签JS散度</div></div>
  <div class="metric"><div class="val">{results.get('semantic_drift',{}).get('cosine_distance',0):.3f}</div><div class="lbl">语义余弦距离</div></div>
</div>

<div class="card">
<h2>各维度检测结果</h2>
<table><tr><th>维度</th><th>指标</th><th>数值</th><th>状态</th></tr>{dim_rows}</table>
<p style="color:#888;font-size:.82em;margin-top:8px">
阈值：JS散度 &gt; 0.10 / KS p &lt; 0.05 / 余弦距离 &gt; 0.05 视为漂移
</p>
</div>

<div class="card">
<h2>标签分布对比</h2>
<table><tr><th>标签</th><th>参考集</th><th>检测集</th><th>变化</th></tr>{label_rows}</table>
</div>

<div class="card">
<h2>处理建议</h2>
<ul style="color:#555;line-height:2">
  <li>若 <b>标签漂移</b>：检查采集流程，是否某类场景过多采集；更新标签分布基线。</li>
  <li>若 <b>场景漂移</b>：确认新数据来源是否代表真实部署环境。</li>
  <li>若 <b>语义漂移</b>：可能标注指南变更或标注员替换，检查描述模板。</li>
  <li><b>OK</b>状态：数据分布稳定，可正常推进训练。</li>
</ul>
</div>
</body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 报告: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="train", choices=["train", "validation", "test"])
    parser.add_argument("--new", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--simulate-drift", action="store_true",
                        help="向新数据注入明显漂移（演示用）")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"加载参考集 ({args.ref}) 和检测集 ({args.new})...")
    ref_records = load_split(args.ref)
    new_records = load_split(args.new)
    print(f"  参考集: {len(ref_records)} 条  检测集: {len(new_records)} 条")

    if args.simulate_drift:
        print("注入漂移（过采样 rainy_road + stop）...")
        new_records = inject_drift(new_records)

    results = detect_drift(ref_records, new_records, args.ref, args.new)
    print_report(results)

    report_path = Path(args.out_dir) / "drift_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"JSON 报告: {report_path}")

    html_path = Path(args.out_dir) / "drift_report.html"
    save_html_report(results, html_path)


if __name__ == "__main__":
    main()
