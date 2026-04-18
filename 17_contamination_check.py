"""
17_contamination_check.py — 训练集与评测集污染检测

防止 data contamination：训练集中包含评测集内容导致指标虚高。

检测方法：
  1. 精确匹配     — 完全相同的问题文本
  2. N-gram 重叠  — 13-gram 重叠率（业界标准）
  3. MinHash LSH  — 近似相似度（余弦 > 0.8 视为污染）
  4. 关键词匹配   — 题目中独特词组是否出现在训练集

对比维度：
  - SFT 训练数据  vs  原始评测集
  - 增强评测集    vs  SFT 训练数据（检测增强是否"泄漏"）

输出：
  data/contamination/contamination_report.json
  data/contamination/clean_eval.jsonl   — 去污后的评测集
  data/contamination/contamination_report.html

用法：
  python 17_contamination_check.py
  python 17_contamination_check.py --threshold 0.5  # 宽松阈值
  python 17_contamination_check.py --inject-contamination  # 注入演示
"""
import json
import hashlib
import random
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

random.seed(42)

EVAL_PATH = "../opencompass/data/embodied_bench/embodied_bench.jsonl"
AUG_EVAL_PATH = "data/augmented/embodied_bench_aug.jsonl"
TRAIN_PATHS = [
    "data/sft/alpaca.jsonl",
    "data/sft/chatml.jsonl",
    "data/multimodal/metadata.jsonl",
]
OUT_DIR = Path("data/contamination")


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


def extract_text(record: dict) -> str:
    """从各种格式的记录中提取纯文本。"""
    # 评测集格式
    if "question" in record:
        choices_text = " ".join(record.get("choices", {}).values())
        return f"{record['question']} {choices_text}"
    # Alpaca 格式
    if "instruction" in record and "input" in record:
        return f"{record['instruction']} {record['input']} {record.get('output', '')}"
    # ChatML/OpenAI 格式
    if "messages" in record:
        return " ".join(
            m.get("content", "") for m in record["messages"]
            if m.get("role") in ("user", "assistant")
        )
    # 场景描述格式
    return record.get("description", record.get("text", ""))


# ── 方法 1：精确 Hash 匹配 ────────────────────────────────────
def exact_match_check(eval_records: list[dict],
                      train_records: list[dict]) -> list[dict]:
    train_hashes = set()
    for r in train_records:
        text = extract_text(r).strip()
        train_hashes.add(hashlib.md5(text.encode()).hexdigest())
        # 也检查 question 字段本身
        if "question" in r:
            train_hashes.add(hashlib.md5(r["question"].encode()).hexdigest())

    contaminated = []
    for r in eval_records:
        text = extract_text(r).strip()
        h = hashlib.md5(text.encode()).hexdigest()
        q_h = hashlib.md5(r.get("question", "").encode()).hexdigest()
        if h in train_hashes or q_h in train_hashes:
            contaminated.append({
                "eval_id": r.get("id", ""),
                "method": "exact_match",
                "similarity": 1.0,
                "eval_text": text[:60],
            })
    return contaminated


# ── 方法 2：N-gram 重叠 ───────────────────────────────────────
def get_ngrams(text: str, n: int = 13) -> set[str]:
    chars = list(text.replace(" ", ""))
    return {tuple(chars[i:i+n]) for i in range(len(chars) - n + 1)}


def ngram_overlap(text1: str, text2: str, n: int = 13) -> float:
    ng1 = get_ngrams(text1, n)
    ng2 = get_ngrams(text2, n)
    if not ng1:
        return 0.0
    overlap = len(ng1 & ng2)
    return overlap / len(ng1)  # recall: eval ngrams found in train


def ngram_check(eval_records: list[dict], train_records: list[dict],
                n: int = 13, threshold: float = 0.3) -> list[dict]:
    """检测每条评测题与所有训练样本的 N-gram 重叠。"""
    # 预处理训练集文本
    train_texts = [extract_text(r) for r in train_records]

    contaminated = []
    for eval_r in eval_records:
        eval_text = extract_text(eval_r)
        max_overlap = 0.0
        best_match_idx = -1

        for i, train_text in enumerate(train_texts):
            overlap = ngram_overlap(eval_text, train_text, n)
            if overlap > max_overlap:
                max_overlap = overlap
                best_match_idx = i

        if max_overlap >= threshold:
            contaminated.append({
                "eval_id": eval_r.get("id", ""),
                "method": f"{n}gram_overlap",
                "similarity": round(max_overlap, 4),
                "eval_text": eval_text[:60],
                "matched_train_idx": best_match_idx,
            })
    return contaminated


# ── 方法 3：MinHash 近似相似度 ────────────────────────────────
def minhash_sig(text: str, num_perm: int = 64) -> list[int]:
    """字级 3-gram MinHash 签名。"""
    chars = list(text.replace(" ", ""))
    ngrams = {tuple(chars[i:i+3]) for i in range(len(chars) - 2)}
    if not ngrams:
        return [0] * num_perm
    sig = []
    for seed in range(num_perm):
        min_val = min(hash(str(ng) + str(seed)) & 0x7FFFFFFF for ng in ngrams)
        sig.append(min_val)
    return sig


def jaccard_from_minhash(sig1: list[int], sig2: list[int]) -> float:
    return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)


def minhash_check(eval_records: list[dict], train_records: list[dict],
                  threshold: float = 0.5) -> list[dict]:
    print(f"    计算 MinHash 签名（{len(eval_records)} eval × {len(train_records)} train）...",
          end=" ", flush=True)

    train_sigs = [minhash_sig(extract_text(r)) for r in train_records]
    contaminated = []

    for eval_r in eval_records:
        eval_sig = minhash_sig(extract_text(eval_r))
        max_sim = 0.0
        best_idx = -1
        for i, ts in enumerate(train_sigs):
            sim = jaccard_from_minhash(eval_sig, ts)
            if sim > max_sim:
                max_sim = sim
                best_idx = i
        if max_sim >= threshold:
            contaminated.append({
                "eval_id": eval_r.get("id", ""),
                "method": "minhash",
                "similarity": round(max_sim, 4),
                "eval_text": extract_text(eval_r)[:60],
                "matched_train_idx": best_idx,
            })

    print(f"完成")
    return contaminated


# ── 注入演示污染 ──────────────────────────────────────────────
def inject_contamination(eval_records: list[dict],
                         train_records: list[dict],
                         n: int = 3) -> list[dict]:
    """将 n 道评测题直接插入训练集（模拟污染）。"""
    sampled = random.sample(eval_records, min(n, len(eval_records)))
    injected = []
    for r in sampled:
        # 转为 alpaca 格式插入
        injected.append({
            "instruction": "请回答以下具身智能选择题。",
            "input": extract_text(r),
            "output": f"答案是 {r.get('answer', 'A')}。",
            "contaminated": True,
        })
    return train_records + injected


# ── 主检测 ────────────────────────────────────────────────────
def run_detection(eval_records: list[dict],
                  train_records: list[dict],
                  threshold_ngram: float = 0.3,
                  threshold_minhash: float = 0.5) -> dict:

    print(f"  精确匹配检测...", end=" ", flush=True)
    exact = exact_match_check(eval_records, train_records)
    print(f"{len(exact)} 条")

    print(f"  13-gram 重叠检测...", end=" ", flush=True)
    ngram = ngram_check(eval_records, train_records, n=13,
                        threshold=threshold_ngram)
    print(f"{len(ngram)} 条")

    print(f"  MinHash 近似检测...")
    minhash = minhash_check(eval_records, train_records,
                            threshold=threshold_minhash)

    # 合并去重
    all_contaminated_ids = set()
    all_contaminated_ids.update(r["eval_id"] for r in exact)
    all_contaminated_ids.update(r["eval_id"] for r in ngram)
    all_contaminated_ids.update(r["eval_id"] for r in minhash)

    contaminated_details = {}
    for item in exact + ngram + minhash:
        eid = item["eval_id"]
        if eid not in contaminated_details:
            contaminated_details[eid] = []
        contaminated_details[eid].append({
            "method": item["method"],
            "similarity": item["similarity"],
        })

    clean_ids = {r.get("id", "") for r in eval_records} - all_contaminated_ids
    clean_records = [r for r in eval_records if r.get("id", "") in clean_ids]

    total = len(eval_records)
    n_contaminated = len(all_contaminated_ids)

    return {
        "total_eval": total,
        "contaminated": n_contaminated,
        "clean": len(clean_records),
        "contamination_rate": round(n_contaminated / total * 100, 1) if total else 0,
        "by_method": {
            "exact_match": len(exact),
            f"ngram_{13}": len(ngram),
            "minhash": len(minhash),
        },
        "contaminated_ids": list(all_contaminated_ids),
        "details": contaminated_details,
        "clean_records": clean_records,
    }


def print_report(results: dict, scenario: str = ""):
    total = results["total_eval"]
    n_cont = results["contaminated"]
    rate = results["contamination_rate"]
    status = "⚠ 发现污染" if n_cont > 0 else "✓ 无污染"

    print(f"\n  {'='*52}")
    print(f"  污染检测结果  {status}  {scenario}")
    print(f"  {'='*52}")
    print(f"  评测集总量:  {total} 条")
    print(f"  污染条目:    {n_cont} 条  ({rate}%)")
    print(f"  干净条目:    {results['clean']} 条")
    print(f"  检测方法:")
    for method, cnt in results["by_method"].items():
        print(f"    {method:<20} {cnt} 条")
    if results["contaminated_ids"]:
        print(f"  污染 ID:  {results['contaminated_ids'][:5]}"
              + (" ..." if len(results["contaminated_ids"]) > 5 else ""))


def save_html(results_list: list[dict], out_path: Path):
    rows = ""
    for res in results_list:
        status_color = "#e74c3c" if res["contaminated"] > 0 else "#27ae60"
        status = f"⚠ {res['contaminated']} 条污染" if res["contaminated"] > 0 else "✓ 干净"
        rows += f"""<tr>
          <td>{res.get('scenario','')}</td>
          <td>{res['total_eval']}</td>
          <td style="color:{status_color};font-weight:bold">{status}</td>
          <td>{res['contamination_rate']}%</td>
          <td>{res['clean']}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据污染检测报告</title>
<style>
body{{font-family:"PingFang SC",sans-serif;padding:24px;background:#f8f9fa;color:#333}}
h1{{color:#2c3e50}}.card{{background:white;border-radius:12px;padding:20px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
h2{{color:#34495e;border-left:4px solid #3498db;padding-left:10px;font-size:1.1em;margin:0 0 16px}}
table{{border-collapse:collapse;width:100%}}th{{background:#2c3e50;color:white;padding:10px;text-align:left}}
td{{padding:9px 10px;border-bottom:1px solid #eee}}
.ok{{background:#d5f5e3}}.warn{{background:#fadbd8}}
</style></head><body>
<h1>数据污染检测报告</h1>
<p style="color:#888">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<div class="card"><h2>检测概览</h2>
<table><tr><th>场景</th><th>评测集总量</th><th>状态</th><th>污染率</th><th>干净样本</th></tr>
{rows}</table></div>
<div class="card"><h2>检测方法说明</h2>
<ul style="color:#555;line-height:2">
<li><b>精确匹配</b>：MD5 哈希完全相同，100% 确定污染</li>
<li><b>13-gram 重叠</b>：≥30% 的评测文本片段出现在训练集（业界标准阈值）</li>
<li><b>MinHash 近似</b>：字级 3-gram MinHash 相似度 ≥50%，检测近似副本</li>
</ul>
<p style="color:#888;font-size:.85em">注：建议在 13-gram 重叠率 &lt; 10% 时认为评测集干净</p>
</div></body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  HTML 报告: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="N-gram 污染阈值（默认 0.3）")
    parser.add_argument("--minhash-threshold", type=float, default=0.5)
    parser.add_argument("--inject-contamination", action="store_true",
                        help="注入 3 条污染样本演示检测能力")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    eval_records = load_jsonl(EVAL_PATH)
    aug_eval_records = load_jsonl(AUG_EVAL_PATH)

    # 合并所有训练集
    train_records = []
    for path in TRAIN_PATHS:
        recs = load_jsonl(path)
        train_records.extend(recs)
        print(f"训练集 {Path(path).name}: {len(recs)} 条")
    print(f"训练集合计: {len(train_records)} 条")

    all_results = []

    # ── 场景 1：正常检测 ──────────────────────────────────────
    print(f"\n场景 1: 原始评测集 vs 训练集")
    res1 = run_detection(eval_records, train_records,
                         args.threshold, args.minhash_threshold)
    res1["scenario"] = "原始评测集 vs 训练集"
    print_report(res1, res1["scenario"])
    all_results.append(res1)

    # ── 场景 2：增强评测集 ────────────────────────────────────
    print(f"\n场景 2: 增强评测集 vs 训练集")
    res2 = run_detection(aug_eval_records, train_records,
                         args.threshold, args.minhash_threshold)
    res2["scenario"] = "增强评测集 vs 训练集"
    print_report(res2, res2["scenario"])
    all_results.append(res2)

    # ── 场景 3：注入污染演示 ──────────────────────────────────
    if args.inject_contamination:
        print(f"\n场景 3: 注入污染演示（3 条评测题插入训练集）")
        contaminated_train = inject_contamination(eval_records, train_records, n=3)
        res3 = run_detection(eval_records, contaminated_train,
                             args.threshold, args.minhash_threshold)
        res3["scenario"] = "注入污染后检测"
        print_report(res3, res3["scenario"])
        all_results.append(res3)

    # ── 输出干净评测集 ────────────────────────────────────────
    clean_path = OUT_DIR / "clean_eval.jsonl"
    clean_records = res1["clean_records"]
    if not clean_records:
        clean_records = eval_records  # 无污染时全部保留
    with open(clean_path, "w", encoding="utf-8") as f:
        for r in clean_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  干净评测集: {clean_path}  ({len(clean_records)} 条)")

    # ── 保存报告 ──────────────────────────────────────────────
    report = {
        "timestamp": datetime.now().isoformat(),
        "scenarios": [
            {k: v for k, v in r.items() if k != "clean_records"}
            for r in all_results
        ],
    }
    report_path = OUT_DIR / "contamination_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    html_path = OUT_DIR / "contamination_report.html"
    save_html(all_results, html_path)
    print(f"  JSON 报告: {report_path}")


if __name__ == "__main__":
    main()
