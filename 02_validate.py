"""
02_validate.py — 字段完整性校验 + 类型检查

用法:
  python 02_validate.py --input data/processed/clean.jsonl
"""

import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from urllib.parse import urlparse


VALID_LABELS = {"road", "vehicle", "pedestrian", "building"}

@dataclass
class ValidationResult:
    total: int = 0
    passed: int = 0
    errors: list[dict] = field(default_factory=list)

    def add_error(self, record_id, error_type: str, detail: str):
        self.errors.append({"id": record_id, "type": error_type, "detail": detail})

    @property
    def failed(self):
        return len(self.errors)

    def report(self):
        print(f"\n{'='*50}")
        print(f"校验结果: {self.total} 条总计")
        print(f"  通过: {self.passed}")
        print(f"  失败: {self.failed}")
        if self.errors:
            print("\n错误详情:")
            for e in self.errors:
                print(f"  [id={e['id']}] {e['type']}: {e['detail']}")
        print(f"{'='*50}")


def validate_record(record: dict, result: ValidationResult):
    rid = record.get("id", "?")
    result.total += 1
    has_error = False

    # 1. 必填字段
    for required in ("id", "image_url", "label", "annotated_at"):
        if required not in record:
            result.add_error(rid, "MISSING_FIELD", f"缺少字段: {required}")
            has_error = True

    # 2. image_url 非空且格式合法
    image_url = record.get("image_url", "")
    if not image_url:
        result.add_error(rid, "EMPTY_IMAGE_URL", "image_url 为空")
        has_error = True
    else:
        parsed = urlparse(image_url)
        if parsed.scheme not in ("http", "https", "file", "s3"):
            result.add_error(rid, "INVALID_URL_SCHEME", f"不支持的 URL scheme: {parsed.scheme!r}")
            has_error = True

    # 3. label 值域检查
    label = record.get("label", "")
    if label not in VALID_LABELS:
        result.add_error(rid, "INVALID_LABEL", f"标签 {label!r} 不在合法集合 {VALID_LABELS} 中")
        has_error = True

    # 4. lead_time 类型检查
    lead_time = record.get("lead_time_sec")
    if lead_time is not None and not isinstance(lead_time, (int, float)):
        result.add_error(rid, "TYPE_ERROR", f"lead_time_sec 应为数字, 实际: {type(lead_time).__name__}")
        has_error = True

    if not has_error:
        result.passed += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/clean.jsonl")
    args = parser.parse_args()

    result = ValidationResult()

    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            validate_record(record, result)

    result.report()

    # 非零退出码方便 CI 检测
    if result.failed > 0:
        exit(1)


if __name__ == "__main__":
    main()
