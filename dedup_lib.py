"""去重核心函数（供 qa_pipeline.py 复用）"""
import hashlib
from datasketch import MinHash, MinHashLSH


def sha256_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def text_to_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    tokens = {text[i:i+3] for i in range(len(text) - 2)} if len(text) >= 3 else {text}
    for token in tokens:
        m.update(token.encode())
    return m


def exact_dedup(records: list[dict]) -> tuple[list[dict], int]:
    seen = set()
    deduped, removed = [], 0
    for r in records:
        key = sha256_key(r.get("image_url", ""))
        if key in seen:
            removed += 1
        else:
            seen.add(key)
            deduped.append(r)
    return deduped, removed


def approx_dedup(records: list[dict], threshold: float, num_perm: int = 128) -> tuple[list[dict], int]:
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept, removed = [], 0
    for r in records:
        rid = str(r["id"])
        m = text_to_minhash(r.get("note", "") or "", num_perm)
        if lsh.query(m):
            removed += 1
        else:
            lsh.insert(rid, m)
            kept.append(r)
    return kept, removed
