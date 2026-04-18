"""
07_webdataset_pack.py — 将图像+文本对打包成 WebDataset (.tar) 格式

WebDataset 是工业界大规模多模态训练的标准格式：
  - 每个样本一组文件：000000.jpg + 000000.json
  - 按 shard 切分，每个 shard 约 1000 条
  - 支持流式读取，内存友好，适合 TB 级数据集

用法:
  python 07_webdataset_pack.py                          # 默认打包 data/multimodal/
  python 07_webdataset_pack.py --shard-size 500         # 每 shard 500 条
  python 07_webdataset_pack.py --split 0.8 0.1 0.1      # train/val/test 分割

输出: data/multimodal/packed/train-{000..NNN}.tar
             ...                  val-000.tar
             ...                  test-000.tar
"""
import json
import tarfile
import argparse
import random
import io
from pathlib import Path
from collections import defaultdict

random.seed(42)


def load_metadata(meta_path: str) -> list[dict]:
    records = []
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def split_records(records: list[dict], ratios: list[float]) -> dict[str, list]:
    """按比例分割数据集，保证每个 scene 类别在各分割中均匀分布（stratified split）。"""
    assert abs(sum(ratios) - 1.0) < 1e-6, "分割比例之和必须为 1"

    # 按 scene 分层
    by_scene = defaultdict(list)
    for r in records:
        by_scene[r["scene"]].append(r)

    splits = {"train": [], "val": [], "test": []}
    split_names = ["train", "val", "test"][: len(ratios)]

    for scene, items in by_scene.items():
        random.shuffle(items)
        n = len(items)
        boundaries = [0]
        for ratio in ratios[:-1]:
            boundaries.append(boundaries[-1] + int(n * ratio))
        boundaries.append(n)

        for i, name in enumerate(split_names):
            splits[name].extend(items[boundaries[i] : boundaries[i + 1]])

    for name in splits:
        random.shuffle(splits[name])

    return splits


def pack_to_tar(
    records: list[dict],
    out_dir: Path,
    split_name: str,
    shard_size: int,
    base_dir: Path,
) -> list[Path]:
    """将 records 打包为若干 .tar shard，返回生成的 tar 文件列表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_files = []
    total_written = 0

    for shard_idx, start in enumerate(range(0, len(records), shard_size)):
        chunk = records[start : start + shard_size]
        tar_path = out_dir / f"{split_name}-{shard_idx:03d}.tar"

        with tarfile.open(tar_path, "w") as tf:
            for rec in chunk:
                key = rec["id"]  # e.g. mm_00042

                # ── 图像文件 ──────────────────────────────────────
                img_path = base_dir / rec["image_path"]
                if img_path.exists():
                    tf.add(img_path, arcname=f"{key}.jpg")
                else:
                    # 图像缺失时写占位符（1x1 白图）
                    from PIL import Image
                    buf = io.BytesIO()
                    Image.new("RGB", (1, 1), (255, 255, 255)).save(buf, "JPEG")
                    info = tarfile.TarInfo(name=f"{key}.jpg")
                    info.size = len(buf.getvalue())
                    buf.seek(0)
                    tf.addfile(info, buf)

                # ── JSON 元数据 ───────────────────────────────────
                meta = {k: v for k, v in rec.items() if k != "image_path"}
                meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                info = tarfile.TarInfo(name=f"{key}.json")
                info.size = len(meta_bytes)
                tf.addfile(info, io.BytesIO(meta_bytes))

                total_written += 1

        tar_files.append(tar_path)

    return tar_files, total_written


def verify_tar(tar_path: Path, verbose: bool = False) -> dict:
    """验证 tar 文件：检查每个样本的 .jpg 和 .json 是否配对。"""
    members = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            stem, ext = m.name.rsplit(".", 1)
            if stem not in members:
                members[stem] = set()
            members[stem].add(ext)

    ok = sum(1 for exts in members.values() if {"jpg", "json"} <= exts)
    broken = [k for k, exts in members.items() if not ({"jpg", "json"} <= exts)]

    if verbose and broken:
        print(f"  缺失配对: {broken[:5]}")

    return {"total_samples": len(members), "complete_pairs": ok, "broken": len(broken)}


def print_summary(splits_info: dict, tar_map: dict):
    print(f"\n{'='*56}")
    print(f"  WebDataset 打包完成")
    print(f"{'='*56}")
    for split_name, records in splits_info.items():
        tars = tar_map.get(split_name, [])
        total_size = sum(t.stat().st_size for t in tars) / 1024 / 1024
        print(f"\n  {split_name:<8} {len(records):5d} 条  "
              f"{len(tars):2d} shard(s)  {total_size:.1f} MB")
        for t in tars:
            info = verify_tar(t)
            status = "✓" if info["broken"] == 0 else f"✗ {info['broken']} broken"
            print(f"    {t.name:<30}  {info['complete_pairs']:4d} 对  [{status}]")
    print(f"{'='*56}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="data/multimodal/metadata.jsonl")
    parser.add_argument("--out-dir", default="data/multimodal/packed")
    parser.add_argument("--base-dir", default=".", help="图像路径的根目录")
    parser.add_argument("--shard-size", type=int, default=500, help="每个 shard 的样本数")
    parser.add_argument("--split", nargs="+", type=float, default=[0.8, 0.1, 0.1],
                        help="train/val/test 分割比例（共 3 个，和为 1）")
    args = parser.parse_args()

    assert len(args.split) == 3, "--split 需要 3 个数字（train val test）"

    records = load_metadata(args.meta)
    print(f"加载元数据: {len(records)} 条")

    splits = split_records(records, args.split)
    for name, recs in splits.items():
        print(f"  {name}: {len(recs)} 条")

    out_dir = Path(args.out_dir)
    base_dir = Path(args.base_dir)
    tar_map = {}
    splits_info = {}

    for split_name, recs in splits.items():
        if not recs:
            continue
        tar_files, written = pack_to_tar(recs, out_dir, split_name,
                                          args.shard_size, base_dir)
        tar_map[split_name] = tar_files
        splits_info[split_name] = recs
        print(f"  [{split_name}] 写入 {written} 条 → {len(tar_files)} 个 shard")

    print_summary(splits_info, tar_map)

    # 保存分割索引
    index_path = out_dir / "split_index.json"
    index = {
        name: [str(t) for t in tar_map.get(name, [])]
        for name in ["train", "val", "test"]
    }
    index["total"] = len(records)
    index["shard_size"] = args.shard_size
    index["split_ratios"] = args.split
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"\n分割索引: {index_path}")


if __name__ == "__main__":
    main()
