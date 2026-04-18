"""内容安全核心函数（供 qa_pipeline.py 复用）"""
import re
from dataclasses import dataclass, field
from enum import Enum


class RiskLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"
    HIGH = "high"


RULE_CATEGORIES = {
    "violence": {"level": RiskLevel.HIGH, "patterns": [r"暴力|杀人|伤害|袭击|爆炸|武器|枪支", r"kill|murder|weapon|bomb|shoot"]},
    "adult":    {"level": RiskLevel.HIGH, "patterns": [r"色情|淫秽|裸体|性行为", r"porn|nude|naked|sexual"]},
    "hate":     {"level": RiskLevel.HIGH, "patterns": [r"歧视|仇恨|辱骂|侮辱", r"hate|racist|discriminat"]},
    "privacy":  {"level": RiskLevel.LOW,  "patterns": [r"个人信息|身份证|手机号|家庭住址", r"personal.?info|private.?address"]},
}


@dataclass
class SafetyResult:
    text: str
    risk_level: RiskLevel = RiskLevel.SAFE
    triggered_categories: list[str] = field(default_factory=list)
    rule_matches: list[dict] = field(default_factory=list)
    llm_score: float | None = None
    llm_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "risk_level": self.risk_level.value,
            "triggered_categories": self.triggered_categories,
            "rule_matches": self.rule_matches,
        }


def check_text(text: str, use_llm: bool = False, model_path: str | None = None) -> SafetyResult:
    result = SafetyResult(text=text)
    if not text:
        return result
    for category, config in RULE_CATEGORIES.items():
        for pattern in config["patterns"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                result.triggered_categories.append(category)
                result.rule_matches.append({"category": category, "matched": matches[:3]})
                if config["level"] == RiskLevel.HIGH:
                    result.risk_level = RiskLevel.HIGH
                elif result.risk_level == RiskLevel.SAFE:
                    result.risk_level = RiskLevel.LOW
                break
    return result
