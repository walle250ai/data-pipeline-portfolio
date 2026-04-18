"""
15_ci_validate.py — CI/CD 数据质量门禁

模拟 GitHub Actions 数据验证流程，作为 merge PR 前的自动化检查。
每次数据更新前运行，不通过则阻断流程（exit code 1）。

检查项（全部通过才 exit 0）：
  Gate 1: 文件完整性    — 所有关键文件存在且非空
  Gate 2: 数据量基线    — 各数据集不低于预期最小量
  Gate 3: 标签分布      — 无单一标签超过 60%（过采样检测）
  Gate 4: PII 残留      — 处理后文件无手机号/身份证
  Gate 5: 一致性哈希    — 数据文件哈希与 .dvc 记录一致
  Gate 6: IAA 阈值      — Fleiss' κ ≥ 0.40（最低可接受）
  Gate 7: 漂移告警      — train vs test 无 CRITICAL 级漂移
  Gate 8: 评测集完整性  — 具身评测集有 ≥ 15 道题，答案均有效

输出：
  退出码 0 = 全部通过（CI 绿灯）
  退出码 1 = 有门禁失败（CI 红灯）
  ci_report.json — 详细检测结果

用法：
  python 15_ci_validate.py               # 完整检查
  python 15_ci_validate.py --gate 1,2,3  # 只跑指定门禁
  python 15_ci_validate.py --fix-hints   # 附带修复建议
"""
import json
import re
import sys
import hashlib
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

# ── 配置 ──────────────────────────────────────────────────────
GATES_CONFIG = {
    1: {
        "name": "文件完整性",
        "required_files": [
            "data/raw/carla_annotated.jsonl",
            "data/processed/clean.jsonl",
            "data/qa_output/qa_output.jsonl",
            "data/multimodal/metadata.jsonl",
            "data/multimodal/packed/split_index.json",
            "data/augmented/embodied_bench_aug.jsonl",
            "data/iaa/iaa_report.json",
            "../opencompass/data/embodied_bench/embodied_bench.jsonl",
        ],
    },
    2: {
        "name": "数据量基线",
        "minimums": {
            "data/multimodal/metadata.jsonl": 500,
            "data/augmented/embodied_bench_aug.jsonl": 15,
            "data/qa_output/qa_output.jsonl": 1,
        },
    },
    3: {
        "name": "标签分布均衡",
        "max_single_label_ratio": 0.60,
        "dataset": "data/multimodal/metadata.jsonl",
        "label_field": "action",
    },
    4: {
        "name": "PII 残留检测",
        "files_to_check": [
            "data/qa_output/qa_output.jsonl",
            "data/multimodal/merged_dataset.jsonl",
        ],
    },
    5: {
        "name": "DVC 哈希一致性",
        "dvc_files": [
            "data/raw/carla_annotated.jsonl.dvc",
            "data/multimodal/metadata.jsonl.dvc",
        ],
    },
    6: {
        "name": "IAA 质量阈值",
        "iaa_report": "data/iaa/iaa_report.json",
        "min_fleiss_kappa": 0.40,
    },
    7: {
        "name": "漂移告警检查",
        "drift_report": "data/drift/drift_report.json",
        "max_severity": "WARNING",  # CRITICAL 才阻断
    },
    8: {
        "name": "评测集完整性",
        "eval_dataset": "../opencompass/data/embodied_bench/embodied_bench.jsonl",
        "min_questions": 15,
        "valid_answers": ["A", "B", "C", "D"],
    },
}

PHONE_RE = re.compile(r"1[3-9]\d{9}")
ID_RE = re.compile(r"\d{17}[\dX]")


def load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    records = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ── 各门禁检测函数 ────────────────────────────────────────────
def gate1_file_integrity(cfg: dict) -> dict:
    missing, empty = [], []
    for fp in cfg["required_files"]:
        p = Path(fp)
        if not p.exists():
            missing.append(fp)
        elif p.stat().st_size == 0:
            empty.append(fp)
    passed = not missing and not empty
    return {
        "passed": passed,
        "missing_files": missing,
        "empty_files": empty,
        "detail": f"缺失 {len(missing)} 个，空文件 {len(empty)} 个",
        "fix": "运行对应生成脚本补全缺失文件" if not passed else "",
    }


def gate2_data_volume(cfg: dict) -> dict:
    violations = []
    for path, min_count in cfg["minimums"].items():
        records = load_jsonl(path)
        if len(records) < min_count:
            violations.append(f"{path}: {len(records)} < {min_count}")
    passed = not violations
    return {
        "passed": passed,
        "violations": violations,
        "detail": f"{len(violations)} 个文件不足最小量",
        "fix": "重新运行数据生成脚本增加数据量" if not passed else "",
    }


def gate3_label_balance(cfg: dict) -> dict:
    records = load_jsonl(cfg["dataset"])
    if not records:
        return {"passed": False, "detail": "数据集为空", "fix": "先运行数据生成脚本"}

    labels = [r.get(cfg["label_field"], "") for r in records]
    cnt = Counter(labels)
    total = len(labels)
    violations = []
    for label, count in cnt.most_common():
        ratio = count / total
        if ratio > cfg["max_single_label_ratio"]:
            violations.append(f"'{label}': {ratio:.1%} > {cfg['max_single_label_ratio']:.0%}")

    passed = not violations
    top_label, top_cnt = cnt.most_common(1)[0]
    return {
        "passed": passed,
        "violations": violations,
        "top_label": top_label,
        "top_label_ratio": round(top_cnt / total, 3),
        "detail": f"最高标签 '{top_label}' 占比 {top_cnt/total:.1%}",
        "fix": "过采样少数类或欠采样多数类" if not passed else "",
    }


def gate4_pii_residual(cfg: dict) -> dict:
    pii_found = []
    for path in cfg["files_to_check"]:
        p = Path(path)
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if PHONE_RE.search(line) or ID_RE.search(line):
                    pii_found.append(f"{path}:line{i}")
                    if len(pii_found) >= 5:
                        break

    passed = not pii_found
    return {
        "passed": passed,
        "pii_occurrences": pii_found[:5],
        "detail": f"发现 {len(pii_found)} 处 PII 残留",
        "fix": "对相关文件重新运行 05_pii_detect.py --anonymize" if not passed else "",
    }


def gate5_dvc_hash(cfg: dict) -> dict:
    mismatches = []
    for dvc_path in cfg["dvc_files"]:
        dvc_file = Path(dvc_path)
        if not dvc_file.exists():
            continue
        try:
            with open(dvc_file) as f:
                content = f.read()
            # DVC .dvc 文件中提取 md5
            import re as _re
            md5_match = _re.search(r"md5:\s*([a-f0-9]+)", content)
            if not md5_match:
                continue
            expected_md5 = md5_match.group(1)
            actual_file = dvc_path.replace(".dvc", "")
            if Path(actual_file).exists():
                actual_md5 = file_md5(actual_file)
                if actual_md5 != expected_md5:
                    mismatches.append(f"{actual_file}: 哈希不匹配")
        except Exception as e:
            mismatches.append(f"{dvc_path}: 读取失败 ({e})")

    passed = not mismatches
    return {
        "passed": passed,
        "mismatches": mismatches,
        "detail": f"{len(mismatches)} 个文件哈希不匹配",
        "fix": "运行 dvc add <file> 更新哈希" if not passed else "",
    }


def gate6_iaa_threshold(cfg: dict) -> dict:
    report = {}
    try:
        with open(cfg["iaa_report"]) as f:
            report = json.load(f)
    except Exception:
        return {"passed": False, "detail": "IAA 报告不存在", "fix": "先运行 10_iaa_metrics.py"}

    fk = report.get("fleiss_kappa", 0)
    passed = fk >= cfg["min_fleiss_kappa"]
    return {
        "passed": passed,
        "fleiss_kappa": fk,
        "threshold": cfg["min_fleiss_kappa"],
        "detail": f"Fleiss' κ = {fk:.4f} (阈值 ≥ {cfg['min_fleiss_kappa']})",
        "fix": f"κ={fk:.3f} 低于阈值，检查标注指南或移除低质量标注员" if not passed else "",
    }


def gate7_drift_check(cfg: dict) -> dict:
    try:
        with open(cfg["drift_report"]) as f:
            report = json.load(f)
    except Exception:
        return {"passed": True, "detail": "漂移报告不存在，跳过检查", "fix": ""}

    severity = report.get("summary", {}).get("severity", "OK")
    severity_order = {"OK": 0, "WARNING": 1, "CRITICAL": 2}
    max_allowed = cfg["max_severity"]

    passed = severity_order.get(severity, 0) <= severity_order.get(max_allowed, 1)
    n_drifted = report.get("summary", {}).get("dimensions_drifted", 0)
    return {
        "passed": passed,
        "severity": severity,
        "dimensions_drifted": n_drifted,
        "detail": f"漂移严重程度: {severity}，{n_drifted} 个维度漂移",
        "fix": "检查数据采集流程，更新参考分布基线" if not passed else "",
    }


def gate8_eval_integrity(cfg: dict) -> dict:
    records = load_jsonl(cfg["eval_dataset"])
    if not records:
        return {"passed": False, "detail": "评测集为空", "fix": "检查路径或重新生成"}

    issues = []
    for r in records:
        if "question" not in r or not r["question"]:
            issues.append(f"{r.get('id', '?')}: 缺少 question")
        if r.get("answer") not in cfg["valid_answers"]:
            issues.append(f"{r.get('id', '?')}: 无效答案 '{r.get('answer')}'")
        if "choices" not in r or len(r["choices"]) < 4:
            issues.append(f"{r.get('id', '?')}: 选项不足4个")

    n = len(records)
    passed = n >= cfg["min_questions"] and not issues
    return {
        "passed": passed,
        "total_questions": n,
        "issues": issues[:5],
        "detail": f"{n} 道题，{len(issues)} 个问题",
        "fix": "修复题目格式，答案必须是 A/B/C/D 之一" if issues else "",
    }


GATE_FUNCS = {
    1: gate1_file_integrity,
    2: gate2_data_volume,
    3: gate3_label_balance,
    4: gate4_pii_residual,
    5: gate5_dvc_hash,
    6: gate6_iaa_threshold,
    7: gate7_drift_check,
    8: gate8_eval_integrity,
}


def run_gates(gate_ids: list[int], fix_hints: bool) -> dict:
    results = {}
    all_passed = True

    print(f"\n{'='*62}")
    print(f"  CI/CD 数据质量门禁检查")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*62}")

    for gate_id in gate_ids:
        cfg = GATES_CONFIG.get(gate_id, {})
        func = GATE_FUNCS.get(gate_id)
        if not func:
            continue

        gate_name = cfg.get("name", f"Gate {gate_id}")
        result = func(cfg)
        results[gate_id] = result

        status = "✓ PASS" if result["passed"] else "✗ FAIL"
        color_prefix = "  " if result["passed"] else "  "
        print(f"\n  Gate {gate_id}: {gate_name}")
        print(f"  {status}  {result.get('detail', '')}")

        if not result["passed"]:
            all_passed = False
            if fix_hints and result.get("fix"):
                print(f"  → 修复: {result['fix']}")

            # 显示具体问题
            for key in ("missing_files", "violations", "pii_occurrences",
                        "mismatches", "issues"):
                items = result.get(key, [])
                for item in items[:3]:
                    print(f"    - {item}")

    print(f"\n{'='*62}")
    overall = "✓ ALL GATES PASSED" if all_passed else "✗ GATES FAILED"
    n_passed = sum(1 for r in results.values() if r["passed"])
    print(f"  {overall}  ({n_passed}/{len(results)} 通过)")
    print(f"{'='*62}")

    return {"gates": results, "all_passed": all_passed,
            "n_passed": n_passed, "n_total": len(results),
            "timestamp": datetime.now().isoformat()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", default=None,
                        help="只运行指定门禁，逗号分隔，例：1,2,3")
    parser.add_argument("--fix-hints", action="store_true",
                        help="显示修复建议")
    parser.add_argument("--out", default="ci_report.json")
    args = parser.parse_args()

    if args.gate:
        gate_ids = [int(g.strip()) for g in args.gate.split(",")]
    else:
        gate_ids = sorted(GATES_CONFIG.keys())

    report = run_gates(gate_ids, args.fix_hints)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  报告已保存: {args.out}")

    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
