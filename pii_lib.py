"""PII 核心函数（供 qa_pipeline.py 复用）"""
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

CN_PHONE_PATTERN = Pattern("cn_phone", r"(?<!\d)(1[3-9]\d{9})(?!\d)", 0.9)
CN_ID_CARD_PATTERN = Pattern("cn_id_card", r"\b([1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx])\b", 0.95)

_analyzer_cache = None

def build_analyzer() -> AnalyzerEngine:
    global _analyzer_cache
    if _analyzer_cache:
        return _analyzer_cache
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "zh", "model_name": "zh_core_web_sm"}],
    })
    nlp_engine = provider.create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["zh", "en"])
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CN_PHONE_NUMBER",
                          patterns=[CN_PHONE_PATTERN], supported_language="zh"))
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CN_ID_CARD",
                          patterns=[CN_ID_CARD_PATTERN], supported_language="zh"))
    _analyzer_cache = analyzer
    return analyzer


def scan_fields(record: dict, fields: list[str], analyzer: AnalyzerEngine,
                anonymizer: AnonymizerEngine | None) -> dict:
    operators = {
        "CN_PHONE_NUMBER": OperatorConfig("replace", {"new_value": "<手机号>"}),
        "CN_ID_CARD": OperatorConfig("replace", {"new_value": "<身份证>"}),
        "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<邮箱>"}),
        "PERSON": OperatorConfig("replace", {"new_value": "<姓名>"}),
        "DEFAULT": OperatorConfig("replace", {"new_value": "<已脱敏>"}),
    }
    report = []
    result_record = dict(record)
    for field in fields:
        value = record.get(field, "")
        if not isinstance(value, str) or not value:
            continue
        findings = analyzer.analyze(text=value, language="zh")
        if findings:
            report.extend([{
                "field": field,
                "entity_type": f.entity_type,
                "value": value[f.start:f.end],
                "score": round(f.score, 2),
            } for f in findings])
            if anonymizer:
                anon = anonymizer.anonymize(text=value, analyzer_results=findings, operators=operators)
                result_record[field] = anon.text
    result_record["pii_report"] = report
    return result_record
