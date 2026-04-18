"""
qa_pipeline.py — 数据质量全流程 CLI 工具
串联: 格式转换 → 校验 → 去重 → PII扫描 → 内容安全 → 统计报告

用法:
  python qa_pipeline.py --input data/raw/carla_annotated.jsonl
  python qa_pipeline.py --input data/raw/carla_annotated.jsonl --anonymize --report report.html
  python qa_pipeline.py --input data/raw/carla_annotated.jsonl --skip pii,safety
"""

import json
import time
import argparse
from pathlib import Path
from datetime import datetime

# 复用各脚本的核心函数
from importlib import import_module
import sys
sys.path.insert(0, str(Path(__file__).parent))

from format_convert_lib import jsonl_to_clean, save_jsonl, save_parquet
from validate_lib import ValidationResult, validate_record
from dedup_lib import exact_dedup, approx_dedup
from pii_lib import build_analyzer, scan_fields
from safety_lib import check_text, RiskLevel

from presidio_anonymizer import AnonymizerEngine


# ── 把各脚本的核心逻辑提取为库函数（见下方 _lib 文件）──────────

def run_pipeline(input_path: Path, out_dir: Path,
                 anonymize: bool, skip: set[str],
                 minhash_threshold: float) -> dict:

    report = {
        "input": str(input_path),
        "run_at": datetime.now().isoformat(),
        "stages": {},
    }

    print(f"\n{'='*55}")
    print(f"  数据质量 Pipeline")
    print(f"  输入: {input_path.name}")
    print(f"{'='*55}\n")

    # ── Stage 1: 格式转换 ──────────────────────────────────────
    t0 = time.time()
    raw_records = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))

    records = jsonl_to_clean(input_path)
    skipped = len(raw_records) - len(records)
    print(f"[1/5] 格式转换   {len(records)} 条有效, {skipped} 条无标注跳过  ({time.time()-t0:.2f}s)")
    report["stages"]["convert"] = {"valid": len(records), "skipped": skipped}

    # ── Stage 2: 字段校验 ──────────────────────────────────────
    t0 = time.time()
    val_result = ValidationResult()
    for r in records:
        validate_record(r, val_result)
    print(f"[2/5] 字段校验   通过 {val_result.passed}, 失败 {val_result.failed}  ({time.time()-t0:.2f}s)")
    if val_result.errors:
        for e in val_result.errors:
            print(f"       ⚠ [id={e['id']}] {e['type']}: {e['detail']}")
    report["stages"]["validate"] = {
        "passed": val_result.passed, "failed": val_result.failed,
        "errors": val_result.errors,
    }

    # ── Stage 3: 去重 ──────────────────────────────────────────
    t0 = time.time()
    after_exact, exact_rm = exact_dedup(records)
    after_approx, approx_rm = approx_dedup(after_exact, minhash_threshold)
    print(f"[3/5] 去重       精确移除 {exact_rm}, 近似移除 {approx_rm}, 剩余 {len(after_approx)}  ({time.time()-t0:.2f}s)")
    records = after_approx
    report["stages"]["dedup"] = {
        "exact_removed": exact_rm, "approx_removed": approx_rm,
        "remaining": len(records),
    }

    # ── Stage 4: PII 扫描 ──────────────────────────────────────
    pii_stats = {"scanned": 0, "flagged": 0, "findings": 0}
    if "pii" not in skip:
        t0 = time.time()
        print(f"[4/5] PII 扫描  加载模型...", end="", flush=True)
        analyzer = build_analyzer()
        anonymizer = AnonymizerEngine() if anonymize else None
        print(f"\r[4/5] PII 扫描  ", end="", flush=True)

        enriched = []
        for r in records:
            r2 = scan_fields(r, ["note", "label"], analyzer, anonymizer)
            enriched.append(r2)
            pii_stats["scanned"] += 1
            if r2.get("pii_report"):
                pii_stats["flagged"] += 1
                pii_stats["findings"] += len(r2["pii_report"])
        records = enriched
        print(f"含PII {pii_stats['flagged']} 条, {pii_stats['findings']} 项发现  ({time.time()-t0:.2f}s)")
    else:
        print(f"[4/5] PII 扫描  跳过")
    report["stages"]["pii"] = pii_stats

    # ── Stage 5: 内容安全 ──────────────────────────────────────
    safety_stats = {RiskLevel.SAFE.value: 0, RiskLevel.LOW.value: 0, RiskLevel.HIGH.value: 0}
    if "safety" not in skip:
        t0 = time.time()
        enriched = []
        for r in records:
            text = f"{r.get('note','')} {r.get('label','')}"
            result = check_text(text)
            r2 = dict(r)
            r2["safety"] = result.to_dict()
            safety_stats[result.risk_level.value] += 1
            enriched.append(r2)
        records = enriched
        print(f"[5/5] 内容安全  SAFE={safety_stats['safe']} LOW={safety_stats['low']} HIGH={safety_stats['high']}  ({time.time()-t0:.2f}s)")
    else:
        print(f"[5/5] 内容安全  跳过")
    report["stages"]["safety"] = safety_stats

    # ── 保存输出 ───────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = out_dir / "qa_output.jsonl"
    output_parquet = out_dir / "qa_output.parquet"

    save_jsonl(records, output_jsonl)
    # Parquet 不含 list 字段，保存精简版
    slim = [{k: v for k, v in r.items()
             if not isinstance(v, (list, dict))} for r in records]
    save_parquet(slim, output_parquet)

    report["output"] = {
        "jsonl": str(output_jsonl),
        "parquet": str(output_parquet),
        "final_records": len(records),
    }

    return report, records


def save_html_report(report: dict, records: list[dict], output_path: Path):
    stages = report["stages"]
    cv = stages.get("convert", {})
    vl = stages.get("validate", {})
    dd = stages.get("dedup", {})
    pii = stages.get("pii", {})
    sf = stages.get("safety", {})

    rows = ""
    for r in records:
        safety_level = r.get("safety", {}).get("risk_level", "N/A")
        pii_count = len(r.get("pii_report", []))
        color = {"safe": "#d4edda", "low": "#fff3cd", "high": "#f8d7da"}.get(safety_level, "white")
        rows += f"""<tr style="background:{color}">
            <td>{r['id']}</td>
            <td>{r.get('label','')}</td>
            <td>{r.get('note','')}</td>
            <td>{'⚠ '+str(pii_count) if pii_count else '✓'}</td>
            <td>{safety_level}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据质量报告</title>
<style>
  body {{ font-family: "PingFang SC", "Microsoft YaHei", sans-serif; padding: 24px; color: #333; }}
  h1 {{ color: #2c3e50; }} h2 {{ color: #34495e; border-bottom: 1px solid #eee; padding-bottom: 6px; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin: 16px 0; }}
  .stat-card {{ background: #f8f9fa; border-radius: 8px; padding: 16px; text-align: center; }}
  .stat-card .num {{ font-size: 2em; font-weight: bold; color: #3498db; }}
  .stat-card .label {{ color: #777; font-size: 0.85em; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th {{ background: #2c3e50; color: white; padding: 10px; text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #eee; }}
</style></head><body>
<h1>数据质量报告</h1>
<p>生成时间: {report['run_at']} | 输入: {report['input']}</p>

<h2>流程概览</h2>
<div class="stat-grid">
  <div class="stat-card"><div class="num">{cv.get('valid',0)+cv.get('skipped',0)}</div><div class="label">原始记录</div></div>
  <div class="stat-card"><div class="num">{vl.get('failed',0)}</div><div class="label">校验失败</div></div>
  <div class="stat-card"><div class="num">{dd.get('exact_removed',0)+dd.get('approx_removed',0)}</div><div class="label">去重移除</div></div>
  <div class="stat-card"><div class="num">{report['output']['final_records']}</div><div class="label">最终有效</div></div>
</div>

<h2>PII 扫描</h2>
<p>含PII记录: <strong>{pii.get('flagged',0)}</strong> / {pii.get('scanned',0)}, 共 {pii.get('findings',0)} 项发现</p>

<h2>内容安全</h2>
<p>✓ SAFE: {sf.get('safe',0)} &nbsp; △ LOW: {sf.get('low',0)} &nbsp; ✗ HIGH: {sf.get('high',0)}</p>

<h2>记录明细</h2>
<table><tr><th>ID</th><th>标签</th><th>Note</th><th>PII</th><th>安全等级</th></tr>
{rows}
</table>
</body></html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nHTML 报告: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="数据质量全流程 Pipeline")
    parser.add_argument("--input", default="data/raw/carla_annotated.jsonl")
    parser.add_argument("--outdir", default="data/qa_output")
    parser.add_argument("--anonymize", action="store_true", help="对 PII 执行脱敏")
    parser.add_argument("--skip", default="", help="跳过的阶段: pii,safety")
    parser.add_argument("--minhash-threshold", type=float, default=0.7)
    parser.add_argument("--report", default=None, help="输出 HTML 报告路径")
    args = parser.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    report, records = run_pipeline(
        Path(args.input), Path(args.outdir),
        args.anonymize, skip, args.minhash_threshold,
    )

    if args.report:
        save_html_report(report, records, Path(args.report))

    # 保存 JSON 摘要
    summary_path = Path(args.outdir) / "pipeline_report.json"
    with open(summary_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"JSON 摘要: {summary_path}")

    print(f"\n最终产出: {report['output']['final_records']} 条干净记录")


if __name__ == "__main__":
    main()
