"""
07_webdataset_unpack.py — 流式读取 WebDataset，验证并统计

功能:
  1. 流式遍历所有 shard（不全量加载进内存）
  2. 验证每个样本的完整性（图像可解码 + JSON 字段齐全）
  3. 统计场景/天气/难度分布，输出报告
  4. --sample N: 随机抽 N 条，展示样本内容

用法:
  python 07_webdataset_unpack.py                  # 验证所有 split
  python 07_webdataset_unpack.py --split train    # 只验证 train
  python 07_webdataset_unpack.py --sample 5       # 展示 5 个样本
"""
import json
import tarfile
import argparse
import io
import random
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

REQUIRED_FIELDS = {"id", "scene", "weather", "obstacle", "action", "description", "difficulty"}


def iter_samples(tar_path: Path):
    """从单个 tar 文件中流式 yield 样本 dict（含解码后的图像尺寸）。"""
    buffer = {}

    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if "." not in member.name:
                continue
            stem, ext = member.name.rsplit(".", 1)
            f = tf.extractfile(member)
            if f is None:
                continue
            raw = f.read()

            if ext == "jpg":
                try:
                    img = Image.open(io.BytesIO(raw))
                    buffer.setdefault(stem, {})["image_size"] = img.size
                    buffer[stem]["image_ok"] = True
                except Exception as e:
                    buffer.setdefault(stem, {})["image_ok"] = False
                    buffer[stem]["image_error"] = str(e)

            elif ext == "json":
                try:
                    meta = json.loads(raw.decode("utf-8"))
                    buffer.setdefault(stem, {}).update(meta)
                    buffer[stem]["json_ok"] = True
                except Exception as e:
                    buffer.setdefault(stem, {})["json_ok"] = False
                    buffer[stem]["json_error"] = str(e)

            # 当 jpg 和 json 都就绪时，yield 并清理
            if stem in buffer:
                s = buffer[stem]
                if "image_ok" in s and "json_ok" in s:
                    yield stem, buffer.pop(stem)

    # 未配对的残留
    for stem, s in buffer.items():
        yield stem, s


def validate_sample(stem: str, sample: dict) -> list[str]:
    """返回该样本的错误列表（空列表 = 无误）。"""
    errors = []
    if not sample.get("image_ok", False):
        errors.append(f"image_decode_fail: {sample.get('image_error', 'unknown')}")
    if not sample.get("json_ok", False):
        errors.append(f"json_parse_fail: {sample.get('json_error', 'unknown')}")
    missing = REQUIRED_FIELDS - set(sample.keys())
    if missing:
        errors.append(f"missing_fields: {missing}")
    return errors


def process_split(tar_paths: list[Path], split_name: str, sample_n: int = 0) -> dict:
    """验证并统计一个 split 的所有 shard。"""
    stats = {
        "total": 0, "valid": 0, "errors": 0,
        "scene": Counter(), "weather": Counter(),
        "difficulty": Counter(), "obstacle": Counter(),
    }
    error_log = []
    samples_pool = []

    for tar_path in tar_paths:
        print(f"  处理 {tar_path.name} ...", end=" ", flush=True)
        shard_count = 0

        for stem, sample in iter_samples(tar_path):
            stats["total"] += 1
            shard_count += 1
            errs = validate_sample(stem, sample)

            if errs:
                stats["errors"] += 1
                error_log.append({"id": stem, "errors": errs})
            else:
                stats["valid"] += 1
                stats["scene"][sample.get("scene", "unknown")] += 1
                stats["weather"][sample.get("weather", "unknown")] += 1
                stats["difficulty"][sample.get("difficulty", "unknown")] += 1
                stats["obstacle"][sample.get("obstacle", "unknown")] += 1
                if sample_n > 0:
                    samples_pool.append(sample)

        print(f"{shard_count} 条")

    # 随机抽样展示
    if sample_n > 0 and samples_pool:
        shown = random.sample(samples_pool, min(sample_n, len(samples_pool)))
        print(f"\n  ── 随机抽样 {len(shown)} 条 ──")
        for s in shown:
            print(f"  [{s['id']}] {s['scene_cn']} | {s['weather']} | "
                  f"障碍:{s['obstacle']} | 动作:{s['action']}")
            print(f"    描述: {s['description']}")
            print(f"    难度: {s['difficulty']}  图像: {s.get('image_size', 'N/A')}")

    return stats, error_log


def print_report(all_stats: dict[str, tuple]):
    print(f"\n{'='*60}")
    print("  WebDataset 读取验证报告")
    print(f"{'='*60}")

    for split_name, (stats, error_log) in all_stats.items():
        total = stats["total"]
        valid = stats["valid"]
        errors = stats["errors"]
        rate = valid / total * 100 if total else 0

        print(f"\n[{split_name}]  总计:{total}  有效:{valid}  错误:{errors}  "
              f"通过率:{rate:.1f}%")

        print("  场景分布:")
        for scene, cnt in stats["scene"].most_common():
            bar = "█" * (cnt * 20 // max(stats["scene"].values(), default=1))
            print(f"    {scene:<20} {cnt:4d}  {bar}")

        print("  难度分布:")
        for diff in ["easy", "medium", "hard"]:
            cnt = stats["difficulty"].get(diff, 0)
            print(f"    {diff:<8} {cnt:4d}  ({cnt/valid*100:.1f}%)" if valid else "")

        if error_log:
            print(f"  错误样本（前5条）:")
            for e in error_log[:5]:
                print(f"    {e['id']}: {e['errors']}")

    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-dir", default="data/multimodal/packed")
    parser.add_argument("--split", default=None, choices=["train", "val", "test"],
                        help="只验证指定 split，不指定则全部验证")
    parser.add_argument("--sample", type=int, default=0, help="随机展示 N 条样本")
    args = parser.parse_args()

    packed_dir = Path(args.packed_dir)
    index_path = packed_dir / "split_index.json"

    if not index_path.exists():
        print(f"错误: 找不到 {index_path}，请先运行 07_webdataset_pack.py")
        return

    with open(index_path) as f:
        index = json.load(f)

    splits_to_check = [args.split] if args.split else ["train", "val", "test"]

    all_stats = {}
    for split_name in splits_to_check:
        tar_list = [Path(p) for p in index.get(split_name, []) if Path(p).exists()]
        if not tar_list:
            print(f"跳过 {split_name}（无文件）")
            continue

        print(f"\n验证 {split_name} split ({len(tar_list)} shard):")
        stats, error_log = process_split(tar_list, split_name, args.sample)
        all_stats[split_name] = (stats, error_log)

    print_report(all_stats)


if __name__ == "__main__":
    main()
