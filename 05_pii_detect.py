"""
05_pii_detect.py — PII 检测与脱敏
支持中英文：手机号、身份证、邮箱、姓名（NER）、IP地址、银行卡号

用法:
  python 05_pii_detect.py --input data/processed/deduped.jsonl
  python 05_pii_detect.py --input data/processed/deduped.jsonl --anonymize
  python 05_pii_detect.py --text "我叫张三，手机 13812345678，邮箱 foo@bar.com"
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


# ── 中文专用正则识别器 ──────────────────────────────────────────

CN_PHONE_PATTERN = Pattern(
    name="cn_phone",
    regex=r"(?<!\d)(1[3-9]\d{9})(?!\d)",
    score=0.9,
)

CN_ID_CARD_PATTERN = Pattern(
    name="cn_id_card",
    regex=r"\b([1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx])\b",
    score=0.95,
)

CN_BANK_CARD_PATTERN = Pattern(
    name="cn_bank_card",
    regex=r"\b(62\d{14,17}|[3-6]\d{15})\b",
    score=0.75,
)


def build_analyzer() -> AnalyzerEngine:
    """构建 PII 分析器，使用已安装的 zh_core_web_sm。"""
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "zh", "model_name": "zh_core_web_sm"}],
    })
    nlp_engine = provider.create_engine()

    analyzer = AnalyzerEngine(
        nlp_engine=nlp_engine,
        supported_languages=["zh", "en"],
    )

    # 注册中文自定义识别器
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CN_PHONE_NUMBER",
                          patterns=[CN_PHONE_PATTERN], supported_language="zh")
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CN_ID_CARD",
                          patterns=[CN_ID_CARD_PATTERN], supported_language="zh")
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CN_BANK_CARD",
                          patterns=[CN_BANK_CARD_PATTERN], supported_language="zh")
    )
    return analyzer


@dataclass
class PiiScanResult:
    text: str
    findings: list  # list of RecognizerResult
    anonymized_text: str | None = None

    @property
    def has_pii(self) -> bool:
        return len(self.findings) > 0

    def summary(self) -> list[dict]:
        return [
            {
                "entity_type": f.entity_type,
                "start": f.start,
                "end": f.end,
                "score": round(f.score, 2),
                "value": self.text[f.start:f.end],
            }
            for f in self.findings
        ]


def scan_text(text: str, analyzer: AnalyzerEngine,
              anonymizer: AnonymizerEngine | None = None,
              language: str = "zh") -> PiiScanResult:
    if not text or not text.strip():
        return PiiScanResult(text=text, findings=[])

    findings = analyzer.analyze(text=text, language=language)
    anonymized_text = None

    if anonymizer and findings:
        operators = {
            "CN_PHONE_NUMBER": OperatorConfig("replace", {"new_value": "<手机号>"}),
            "CN_ID_CARD":      OperatorConfig("replace", {"new_value": "<身份证>"}),
            "CN_BANK_CARD":    OperatorConfig("replace", {"new_value": "<银行卡>"}),
            "EMAIL_ADDRESS":   OperatorConfig("replace", {"new_value": "<邮箱>"}),
            "PERSON":          OperatorConfig("replace", {"new_value": "<姓名>"}),
            "IP_ADDRESS":      OperatorConfig("replace", {"new_value": "<IP>"}),
            "DEFAULT":         OperatorConfig("replace", {"new_value": "<已脱敏>"}),
        }
        result = anonymizer.anonymize(
            text=text, analyzer_results=findings, operators=operators
        )
        anonymized_text = result.text

    return PiiScanResult(text=text, findings=findings, anonymized_text=anonymized_text)


def scan_fields(record: dict, fields: list[str], analyzer: AnalyzerEngine,
                anonymizer: AnonymizerEngine | None) -> dict:
    """扫描记录中指定字段，返回带 pii_report 的增强记录。"""
    report = []
    anonymized_record = dict(record)

    for field in fields:
        value = record.get(field, "")
        if not isinstance(value, str):
            continue
        result = scan_text(value, analyzer, anonymizer)
        if result.has_pii:
            report.extend([{**f, "field": field} for f in result.summary()])
            if anonymizer and result.anonymized_text is not None:
                anonymized_record[field] = result.anonymized_text

    anonymized_record["pii_report"] = report
    return anonymized_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/deduped.jsonl")
    parser.add_argument("--text", help="直接扫描单段文本（不读文件）")
    parser.add_argument("--anonymize", action="store_true", help="同时执行脱敏替换")
    parser.add_argument("--fields", default="note,label", help="扫描的字段名，逗号分隔")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print("加载 NLP 模型...")
    analyzer = build_analyzer()
    anonymizer = AnonymizerEngine() if args.anonymize else None
    print("模型就绪\n")

    # ── 单文本模式 ──
    if args.text:
        result = scan_text(args.text, analyzer, anonymizer)
        print(f"文本: {args.text}")
        if result.has_pii:
            print(f"发现 {len(result.findings)} 项 PII:")
            for item in result.summary():
                print(f"  [{item['entity_type']}] {item['value']!r}  (score={item['score']})")
            if result.anonymized_text:
                print(f"脱敏后: {result.anonymized_text}")
        else:
            print("未发现 PII")
        return

    # ── 批量文件模式 ──
    fields = [f.strip() for f in args.fields.split(",")]
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = [scan_fields(r, fields, analyzer, anonymizer) for r in records]

    pii_count = sum(1 for r in results if r.get("pii_report"))
    total_findings = sum(len(r.get("pii_report", [])) for r in results)
    print(f"扫描完成: {len(results)} 条记录")
    print(f"含 PII 记录: {pii_count} 条，共发现 {total_findings} 项敏感信息\n")

    for r in results:
        if r.get("pii_report"):
            print(f"  [id={r['id']}] {r['pii_report']}")

    if args.output:
        with open(args.output, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n输出已保存: {args.output}")


if __name__ == "__main__":
    main()
