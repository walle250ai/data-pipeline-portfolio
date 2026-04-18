"""
03_dedup.py — 精确去重 (SHA256) + 近似去重 (MinHash)

精确去重: 对 image_url 做 hash，相同 URL 只保留一条
近似去重: 对 note 字段做 MinHash，Jaccard 相似度 > 阈值则视为重复

用法:
  python 03_dedup.py --input data/processed/clean.jsonl
  python 03_dedup.py --input data/processed/clean.jsonl --minhash-threshold 0.5
"""

import json
import hashlib
import argparse
from pathlib import Path
from datasketch import MinHash, MinHashLSH


def sha256_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def text_to_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    # 以 3-gram 为单位构建签名（比词级别对短文本更鲁棒）
    tokens = {text[i:i+3] for i in range(len(text) - 2)} if len(text) >= 3 else {text}
    for token in tokens:
        m.update(token.encode())
    return m


def exact_dedup(records: list[dict]) -> tuple[list[dict], int]:
    """按 image_url 精确去重，保留首次出现的记录。"""
    seen = set()
    deduped = []
    removed = 0
    for r in records:
        key = sha256_key(r.get("image_url", ""))
        if key in seen:
            removed += 1
        else:
            seen.add(key)
            deduped.append(r)
    return deduped, removed


def approx_dedup(records: list[dict], threshold: float, num_perm: int = 128) -> tuple[list[dict], int]:
    """用 MinHash LSH 对 note 字段做近似去重。"""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept = []
    removed = 0

    for r in records:
        rid = str(r["id"])
        note = r.get("note", "") or ""
        m = text_to_minhash(note, num_perm)

        # query 返回已存入且相似度 > threshold 的 key 列表
        neighbors = lsh.query(m)
        if neighbors:
            removed += 1
            print(f"  [近似重复] id={rid} note={note!r} 与 id={neighbors[0]} 相似，跳过")
        else:
            lsh.insert(rid, m)
            kept.append(r)

    return kept, removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/clean.jsonl")
    parser.add_argument("--minhash-threshold", type=float, default=0.7,
                        help="Jaccard 相似度阈值，超过则视为重复 (default: 0.7)")
    args = parser.parse_args()

    out_dir = Path("data/processed")
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"输入: {len(records)} 条\n")

    # Step 1: 精确去重
    after_exact, exact_removed = exact_dedup(records)
    print(f"[精确去重] 移除 {exact_removed} 条 (相同 image_url)，剩余 {len(after_exact)} 条")

    # Step 2: 近似去重
    print(f"\n[近似去重] 阈值={args.minhash_threshold}")
    after_approx, approx_removed = approx_dedup(after_exact, args.minhash_threshold)
    print(f"移除 {approx_removed} 条 (note 高度相似)，剩余 {len(after_approx)} 条")

    # 保存结果
    output_path = out_dir / "deduped.jsonl"
    with open(output_path, "w") as f:
        for r in after_approx:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_removed = exact_removed + approx_removed
    print(f"\n总计移除: {total_removed} 条，最终保留: {len(after_approx)} 条")
    print(f"输出: {output_path}")


if __name__ == "__main__":
    main()
