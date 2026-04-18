"""
01_format_convert.py — 格式转换
Label Studio JSONL → 标准训练格式 → Parquet

用法:
  python 01_format_convert.py --input data/raw/carla_annotated.jsonl
"""

import json
import argparse
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def parse_labelstudio_record(record: dict) -> dict | None:
    """把 Label Studio 单条记录拆解为干净的训练格式。"""
    annotations = record.get("annotations", [])
    if not annotations:
        return None

    # 取第一条标注的 choices 结果
    label = None
    for result in annotations[0].get("result", []):
        if result.get("type") == "choices":
            choices = result["value"].get("choices", [])
            if choices:
                label = choices[0]
                break

    if label is None:
        return None

    return {
        "id": record["id"],
        "image_url": record["data"].get("image", ""),
        "note": record["data"].get("note", ""),
        "label": label,
        "lead_time_sec": annotations[0].get("lead_time", 0.0),
        "annotated_at": annotations[0].get("updated_at", ""),
    }


def jsonl_to_clean(input_path: Path) -> list[dict]:
    records = []
    skipped = 0
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            parsed = parse_labelstudio_record(raw)
            if parsed:
                records.append(parsed)
            else:
                skipped += 1
    print(f"解析完成: {len(records)} 条有效, {skipped} 条跳过（无标注）")
    return records


def save_jsonl(records: list[dict], output_path: Path):
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"JSONL 已保存: {output_path}")


def save_parquet(records: list[dict], output_path: Path):
    df = pd.DataFrame(records)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)
    print(f"Parquet 已保存: {output_path}  ({output_path.stat().st_size} bytes)")


def load_parquet(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/carla_annotated.jsonl")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = jsonl_to_clean(input_path)

    save_jsonl(records, out_dir / "clean.jsonl")
    save_parquet(records, out_dir / "clean.parquet")

    # 验证 Parquet 可读
    df = load_parquet(out_dir / "clean.parquet")
    print(f"\nParquet 读取验证:\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
