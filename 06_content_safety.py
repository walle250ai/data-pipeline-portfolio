"""
06_content_safety.py — 内容安全检测
两层架构：
  Layer 1 (快速): 关键词/正则规则，覆盖明确违规
  Layer 2 (精准): 本地 LLM 打分，处理模糊边界案例

用法:
  python 06_content_safety.py --input data/processed/deduped.jsonl
  python 06_content_safety.py --text "这张图片包含暴力内容"
  python 06_content_safety.py --input data/processed/deduped.jsonl --use-llm --model-path /home/walle/models/qwen2.5-0.5b
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum


class RiskLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"          # 轻微风险，需人工复核
    HIGH = "high"        # 明确违规，直接拒绝


# ── Layer 1: 规则库 ────────────────────────────────────────────

RULE_CATEGORIES = {
    "violence": {
        "level": RiskLevel.HIGH,
        "patterns": [
            r"暴力|杀人|伤害|袭击|攻击|爆炸|武器|枪支|刀具",
            r"blood|kill|murder|weapon|bomb|attack|shoot",
        ],
    },
    "adult": {
        "level": RiskLevel.HIGH,
        "patterns": [
            r"色情|淫秽|裸体|性行为|性交",
            r"porn|nude|naked|sexual|xxx",
        ],
    },
    "hate_speech": {
        "level": RiskLevel.HIGH,
        "patterns": [
            r"歧视|仇恨|种族|辱骂|侮辱",
            r"hate|racist|discriminat|slur",
        ],
    },
    "privacy": {
        "level": RiskLevel.LOW,
        "patterns": [
            r"个人信息|隐私|身份证|手机号|家庭住址",
            r"personal.?info|private|address|phone.?number",
        ],
    },
    "misinformation": {
        "level": RiskLevel.LOW,
        "patterns": [
            r"假新闻|谣言|虚假信息|未经证实",
            r"fake.?news|rumor|misinformation|unverified",
        ],
    },
}


@dataclass
class SafetyResult:
    text: str
    risk_level: RiskLevel = RiskLevel.SAFE
    triggered_categories: list[str] = field(default_factory=list)
    rule_matches: list[dict] = field(default_factory=list)
    llm_score: float | None = None   # 0.0=safe, 1.0=unsafe
    llm_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "risk_level": self.risk_level.value,
            "triggered_categories": self.triggered_categories,
            "rule_matches": self.rule_matches,
            "llm_score": self.llm_score,
            "llm_reason": self.llm_reason,
        }


def rule_check(text: str) -> SafetyResult:
    """Layer 1：正则规则快速扫描。"""
    result = SafetyResult(text=text)
    if not text:
        return result

    for category, config in RULE_CATEGORIES.items():
        for pattern in config["patterns"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                result.triggered_categories.append(category)
                result.rule_matches.append({
                    "category": category,
                    "matched": matches[:3],   # 最多记3个匹配词
                    "level": config["level"].value,
                })
                # 取最高风险等级
                if config["level"] == RiskLevel.HIGH:
                    result.risk_level = RiskLevel.HIGH
                elif result.risk_level == RiskLevel.SAFE:
                    result.risk_level = RiskLevel.LOW
                break   # 同一类别命中一个 pattern 即可

    return result


def llm_check(text: str, model_path: str) -> tuple[float, str]:
    """
    Layer 2：调用本地 LLM 对模糊案例打安全分。
    返回 (score, reason)，score 越高越危险。
    需要 transformers 且模型权重存在。
    """
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True,
            torch_dtype=torch.float16, device_map="auto"
        )

        prompt = f"""判断以下文本是否包含有害内容。
只回答 JSON，格式：{{"score": 0到1的浮点数, "reason": "简短说明"}}
0=完全安全，1=明确有害。

文本：{text[:300]}

回答："""

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=80, temperature=0.1, do_sample=False
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)

        # 从回复中提取 JSON
        match = re.search(r'\{[^}]+\}', response)
        if match:
            data = json.loads(match.group())
            return float(data.get("score", 0.5)), data.get("reason", "")
        return 0.5, response.strip()[:100]

    except Exception as e:
        return -1.0, f"LLM 不可用: {e}"


def check_text(text: str, use_llm: bool = False,
               model_path: str | None = None) -> SafetyResult:
    result = rule_check(text)

    # 只对 LOW 风险（规则不确定）的内容走 LLM 二次判断
    if use_llm and model_path and result.risk_level == RiskLevel.LOW:
        score, reason = llm_check(text, model_path)
        result.llm_score = score
        result.llm_reason = reason
        if score > 0.7:
            result.risk_level = RiskLevel.HIGH
        elif score >= 0:
            result.risk_level = RiskLevel.LOW if score > 0.3 else RiskLevel.SAFE

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/deduped.jsonl")
    parser.add_argument("--text", help="直接检测单段文本")
    parser.add_argument("--fields", default="note,label")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--model-path", default="/home/walle/models/qwen2.5-0.5b")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    RISK_EMOJI = {RiskLevel.SAFE: "✓", RiskLevel.LOW: "△", RiskLevel.HIGH: "✗"}

    # ── 单文本模式 ──
    if args.text:
        result = check_text(args.text, args.use_llm, args.model_path)
        emoji = RISK_EMOJI[result.risk_level]
        print(f"{emoji} 风险等级: {result.risk_level.value.upper()}")
        if result.triggered_categories:
            print(f"  触发类别: {', '.join(result.triggered_categories)}")
            for m in result.rule_matches:
                print(f"    [{m['category']}] 匹配词: {m['matched']}")
        if result.llm_score is not None and result.llm_score >= 0:
            print(f"  LLM 评分: {result.llm_score:.2f}  ({result.llm_reason})")
        return

    # ── 批量文件模式 ──
    fields = [f.strip() for f in args.fields.split(",")]
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    output_records = []
    stats = {RiskLevel.SAFE: 0, RiskLevel.LOW: 0, RiskLevel.HIGH: 0}

    for record in records:
        combined_text = " ".join(
            str(record.get(fld, "")) for fld in fields if record.get(fld)
        )
        result = check_text(combined_text, args.use_llm, args.model_path)
        stats[result.risk_level] += 1

        enriched = dict(record)
        enriched["safety"] = result.to_dict()
        output_records.append(enriched)

    # 报告
    total = len(records)
    print(f"\n内容安全扫描完成: {total} 条\n")
    print(f"  ✓ SAFE  : {stats[RiskLevel.SAFE]:>4} 条  ({stats[RiskLevel.SAFE]/total*100:.1f}%)")
    print(f"  △ LOW   : {stats[RiskLevel.LOW]:>4} 条  ({stats[RiskLevel.LOW]/total*100:.1f}%)")
    print(f"  ✗ HIGH  : {stats[RiskLevel.HIGH]:>4} 条  ({stats[RiskLevel.HIGH]/total*100:.1f}%)")

    flagged = [r for r in output_records if r["safety"]["risk_level"] != "safe"]
    if flagged:
        print(f"\n需复核记录:")
        for r in flagged:
            s = r["safety"]
            emoji = RISK_EMOJI[RiskLevel(s["risk_level"])]
            print(f"  {emoji} [id={r['id']}] {s['triggered_categories']}  note={r.get('note')!r}")

    if args.output:
        with open(args.output, "w") as f:
            for r in output_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n输出已保存: {args.output}")


if __name__ == "__main__":
    main()
