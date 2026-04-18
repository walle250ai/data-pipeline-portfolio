"""格式转换核心函数（供 qa_pipeline.py 复用）"""
import json
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def parse_labelstudio_record(record: dict) -> dict | None:
    annotations = record.get("annotations", [])
    if not annotations:
        return None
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
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            parsed = parse_labelstudio_record(raw)
            if parsed:
                records.append(parsed)
    return records


def save_jsonl(records: list[dict], output_path: Path):
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_parquet(records: list[dict], output_path: Path):
    df = pd.DataFrame(records)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)
