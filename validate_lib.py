"""校验核心函数（供 qa_pipeline.py 复用）"""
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


def validate_record(record: dict, result: ValidationResult):
    rid = record.get("id", "?")
    result.total += 1
    has_error = False
    for required in ("id", "image_url", "label", "annotated_at"):
        if required not in record:
            result.add_error(rid, "MISSING_FIELD", f"缺少字段: {required}")
            has_error = True
    image_url = record.get("image_url", "")
    if not image_url:
        result.add_error(rid, "EMPTY_IMAGE_URL", "image_url 为空")
        has_error = True
    else:
        parsed = urlparse(image_url)
        if parsed.scheme not in ("http", "https", "file", "s3"):
            result.add_error(rid, "INVALID_URL_SCHEME", f"不支持的 scheme: {parsed.scheme!r}")
            has_error = True
    label = record.get("label", "")
    if label not in VALID_LABELS:
        result.add_error(rid, "INVALID_LABEL", f"标签 {label!r} 不在合法集合中")
        has_error = True
    if not has_error:
        result.passed += 1
