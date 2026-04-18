"""
08_active_learn.py — 主动学习采样：选择最值得人工标注的样本

策略:
  1. Uncertainty Sampling — 用模型 log-probability 判断置信度
     置信度低（熵高）的样本 → 最需要人工审核
  2. Diversity Sampling   — 基于文本 MinHash，避免选相似样本
  3. Combined Score       — uncertainty × diversity 综合排序

数据源: data/multimodal/metadata.jsonl（1000 条，含 description 字段）
模型:   Qwen2.5-0.5B（CPU 推理，用于计算分类置信度）

输出:
  data/multimodal/active_learn_queue.jsonl  — 推荐人工标注的 N 条
  data/multimodal/auto_labeled.jsonl        — 高置信度自动标注的 M 条
  data/multimodal/active_learn_report.json  — 详细统计

用法:
  python 08_active_learn.py --budget 50     # 选 50 条送人工标注
  python 08_active_learn.py --model /home/walle/models/qwen2.5-0.5b  # 真实推理
  python 08_active_learn.py --mock          # mock 模式（快速演示）
"""
import json
import math
import random
import argparse
import time
from pathlib import Path
from collections import defaultdict

random.seed(2024)

# 动作标签集合（分类任务）
ACTIONS = ["直行", "左转", "右转", "停车", "保持车道", "变道左", "变道右",
           "减速", "倒车入库", "前进入库", "驶出", "寻找车位", "保持速度",
           "开灯", "紧急停车", "减速通过", "按指示绕行", "停车等待", "掉头",
           "减速至30", "礼让行人", "缓慢通过", "保持距离", "开雨刮", "减速慢行",
           "靠边停车", "开远光", "开近光", "停车观察"]

DATASET_PATH = "data/multimodal/metadata.jsonl"


def load_records(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Mock 推理：模拟置信度分布 ────────────────────────────────
def mock_confidence(records: list[dict]) -> list[dict]:
    """
    模拟每条记录的置信度。
    easy → 高置信度，hard → 低置信度，有噪声。
    """
    results = []
    diff_conf = {"easy": (0.80, 0.12), "medium": (0.55, 0.15), "hard": (0.35, 0.18)}
    for r in records:
        mu, sigma = diff_conf.get(r.get("difficulty", "medium"), (0.55, 0.15))
        conf = max(0.01, min(0.99, random.gauss(mu, sigma)))
        # 模拟 top-4 logits（softmax 近似）
        top_conf = conf
        remaining = 1.0 - top_conf
        other_confs = sorted([random.random() for _ in range(3)], reverse=True)
        s = sum(other_confs)
        other_confs = [v / s * remaining for v in other_confs]
        probs = [top_conf] + other_confs
        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        results.append({
            **r,
            "pred_action": r["action"] if conf > 0.5 else random.choice(ACTIONS),
            "confidence": round(conf, 4),
            "entropy": round(entropy, 4),
            "probs": [round(p, 4) for p in probs],
        })
    return results


# ── 真实推理：Qwen2.5-0.5B ──────────────────────────────────
def hf_confidence(records: list[dict], model_path: str) -> list[dict]:
    """
    用模型对每条 description 进行动作分类，计算 token-level 置信度。
    prompt: "描述: {description}\n推荐动作（一词）："
    对每个候选 action 取 tokenized 第一 token 的 log-prob 作为 score。
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.float32, device_map="cpu"
    )
    model.eval()

    results = []
    # 只取前 50 条避免太慢（演示用）
    subset = records[:50]
    print(f"推理 {len(subset)} 条（subset）...")

    for i, r in enumerate(subset):
        prompt = (f"自动驾驶场景描述：{r['description']}\n"
                  f"从以下动作中选一个最合适的（只输出动作词）：\n"
                  f"{', '.join(ACTIONS[:10])}\n"
                  f"答案：")

        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
            logits = out.logits[0, -1, :]  # 最后一个 token 的 logits
            probs = torch.softmax(logits, dim=-1)

        # 对每个候选 action 的第一个 token 取概率
        action_scores = {}
        for act in ACTIONS[:10]:
            tok = tokenizer.encode(act, add_special_tokens=False)
            if tok:
                action_scores[act] = probs[tok[0]].item()

        best_action = max(action_scores, key=action_scores.get)
        best_conf = action_scores[best_action]
        total = sum(action_scores.values())
        norm_probs = {a: v / (total + 1e-12) for a, v in action_scores.items()}
        entropy = -sum(p * math.log(p + 1e-12) for p in norm_probs.values())

        results.append({
            **r,
            "pred_action": best_action,
            "confidence": round(best_conf, 4),
            "entropy": round(entropy, 4),
            "probs": [round(norm_probs.get(a, 0), 4) for a in ACTIONS[:10]],
        })
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(subset)}")

    # 剩余样本用 mock 补全
    if len(records) > 50:
        rest = mock_confidence(records[50:])
        results.extend(rest)

    return results


# ── Diversity Sampling（MinHash）────────────────────────────
def compute_minhash(text: str, num_perm: int = 64) -> list[int]:
    """简单 MinHash：用多个哈希函数取最小值。"""
    ngrams = set()
    tokens = text.split()
    for j in range(len(tokens) - 1):
        ngrams.add(tokens[j] + "_" + tokens[j + 1])
    if not ngrams:
        ngrams = set(text)

    sig = []
    for seed in range(num_perm):
        min_val = float("inf")
        for ng in ngrams:
            h = hash(ng + str(seed)) & 0x7FFFFFFF
            min_val = min(min_val, h)
        sig.append(min_val if min_val != float("inf") else 0)
    return sig


def jaccard_approx(sig1: list[int], sig2: list[int]) -> float:
    return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)


def diversity_select(candidates: list[dict], budget: int, sim_threshold: float = 0.5) -> list[dict]:
    """
    贪心多样性选择：每次选 entropy 最高的，但跳过与已选样本相似的。
    """
    # 按 entropy 降序排列（entropy 越高 → 模型越不确定）
    sorted_cands = sorted(candidates, key=lambda x: x["entropy"], reverse=True)

    selected = []
    selected_sigs = []

    for item in sorted_cands:
        if len(selected) >= budget:
            break
        sig = compute_minhash(item["description"])
        # 检查与已选样本的相似度
        too_similar = any(
            jaccard_approx(sig, s) > sim_threshold for s in selected_sigs
        )
        if not too_similar:
            item["minhash_sig"] = sig  # 仅内部用
            selected.append(item)
            selected_sigs.append(sig)

    # fallback：若多样性过滤后数量不足，放宽相似度阈值补充
    if len(selected) < budget:
        remaining = [x for x in sorted_cands if x not in selected]
        for item in remaining:
            if len(selected) >= budget:
                break
            item.setdefault("minhash_sig", compute_minhash(item["description"]))
            selected.append(item)

    return selected


# ── 报告 ─────────────────────────────────────────────────────
def print_report(manual_queue: list[dict], auto_labeled: list[dict], all_records: list[dict]):
    total = len(all_records)
    print(f"\n{'='*60}")
    print("  主动学习采样报告")
    print(f"{'='*60}")
    print(f"\n  总样本数:       {total}")
    print(f"  人工标注队列:   {len(manual_queue)} 条  "
          f"(置信度 < 阈值 + 多样性选择)")
    print(f"  自动标注:       {len(auto_labeled)} 条  "
          f"(置信度 ≥ 阈值)")
    print(f"  未处理:         {total - len(manual_queue) - len(auto_labeled)} 条")

    # 置信度分布
    confs = [r["confidence"] for r in all_records]
    buckets = {"<0.3": 0, "0.3-0.5": 0, "0.5-0.7": 0, "0.7-0.9": 0, "≥0.9": 0}
    for c in confs:
        if c < 0.3:
            buckets["<0.3"] += 1
        elif c < 0.5:
            buckets["0.3-0.5"] += 1
        elif c < 0.7:
            buckets["0.5-0.7"] += 1
        elif c < 0.9:
            buckets["0.7-0.9"] += 1
        else:
            buckets["≥0.9"] += 1

    print("\n  置信度分布:")
    for bucket, cnt in buckets.items():
        bar = "█" * (cnt * 20 // total)
        print(f"    {bucket:<10}  {cnt:4d}  {bar}")

    print("\n  人工队列（前 5 条，按 entropy 排序）:")
    for r in manual_queue[:5]:
        print(f"    [{r['id']}] conf={r['confidence']:.3f}  "
              f"entropy={r['entropy']:.3f}  "
              f"场景={r['scene_cn']}  难度={r['difficulty']}")

    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET_PATH)
    parser.add_argument("--model", default=None, help="HuggingFace 模型路径，不指定则用 mock")
    parser.add_argument("--mock", action="store_true", help="强制使用 mock 模式")
    parser.add_argument("--budget", type=int, default=50, help="人工标注预算（条数）")
    parser.add_argument("--conf-threshold", type=float, default=0.75,
                        help="自动标注阈值：置信度 ≥ 此值则自动接受")
    parser.add_argument("--out-dir", default="data/multimodal")
    args = parser.parse_args()

    records = load_records(args.dataset)
    print(f"加载数据集: {len(records)} 条")

    t0 = time.time()
    if args.model and not args.mock:
        scored = hf_confidence(records, args.model)
    else:
        print("运行 mock 置信度打分...")
        scored = mock_confidence(records)
    print(f"打分完成，耗时 {time.time() - t0:.1f}s")

    # ── 分流：高置信度 → 自动标注；低置信度 → 人工候选 ──────
    auto_labeled = [r for r in scored if r["confidence"] >= args.conf_threshold]
    uncertain = [r for r in scored if r["confidence"] < args.conf_threshold]

    # 对不确定样本做多样性选择
    print(f"不确定样本: {len(uncertain)} 条，从中选 {args.budget} 条...")
    manual_queue = diversity_select(uncertain, budget=args.budget)

    # ── 输出 ─────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    queue_path = out_dir / "active_learn_queue.jsonl"
    with open(queue_path, "w", encoding="utf-8") as f:
        for r in manual_queue:
            r_out = {k: v for k, v in r.items() if k != "minhash_sig"}
            f.write(json.dumps(r_out, ensure_ascii=False) + "\n")

    auto_path = out_dir / "auto_labeled.jsonl"
    with open(auto_path, "w", encoding="utf-8") as f:
        for r in auto_labeled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "total": len(records),
        "manual_queue": len(manual_queue),
        "auto_labeled": len(auto_labeled),
        "conf_threshold": args.conf_threshold,
        "budget": args.budget,
        "avg_confidence": round(sum(r["confidence"] for r in scored) / len(scored), 4),
        "avg_entropy": round(sum(r["entropy"] for r in scored) / len(scored), 4),
    }
    report_path = out_dir / "active_learn_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print_report(manual_queue, auto_labeled, scored)
    print(f"\n  人工标注队列: {queue_path}")
    print(f"  自动标注结果: {auto_path}")
    print(f"  报告:         {report_path}")


if __name__ == "__main__":
    main()
