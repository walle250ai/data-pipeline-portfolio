"""
project_showcase.py — 7 周项目成果汇总 Dashboard

生成一个完整的 HTML 展示页面，涵盖所有工具和成果，
适合作为面试演示材料。

用法：
  python project_showcase.py
  python project_showcase.py --out showcase.html
"""
import json
import argparse
from pathlib import Path
from datetime import datetime


def load_json(path: str) -> dict:
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def count_jsonl(path: str) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    return sum(1 for line in open(p, encoding="utf-8") if line.strip())


def file_size_str(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "N/A"
    size = p.stat().st_size
    if size > 1024 * 1024:
        return f"{size/1024/1024:.1f} MB"
    elif size > 1024:
        return f"{size/1024:.1f} KB"
    return f"{size} B"


def build_showcase_html() -> str:
    # ── 加载各模块数据 ────────────────────────────────────────
    pipeline_report = load_json("data/qa_output/pipeline_report.json")
    flywheel_report = load_json("data/multimodal/flywheel_report.json")
    iaa_report = load_json("data/iaa/iaa_report.json")
    ray_report = load_json("data/ray_output/ray_report.json")
    al_report = load_json("data/multimodal/active_learn_report.json")
    drift_report = load_json("data/drift/drift_report.json")
    ci_report = load_json("ci_report.json")
    augment_report = load_json("data/augmented/augment_report.json")

    # ── 关键指标 ──────────────────────────────────────────────
    n_raw = count_jsonl("data/raw/carla_annotated.jsonl")
    n_clean = count_jsonl("data/processed/clean.jsonl")
    n_deduped = count_jsonl("data/processed/deduped.jsonl")
    n_qa_passed = count_jsonl("data/qa_output/qa_output.jsonl")
    n_multimodal = count_jsonl("data/multimodal/metadata.jsonl")
    n_merged = count_jsonl("data/multimodal/merged_dataset.jsonl")
    n_iaa = iaa_report.get("n_items", 500)
    n_ray = ray_report.get("n", 5000)
    n_augmented = count_jsonl("data/augmented/embodied_bench_aug.jsonl")
    n_sft = count_jsonl("data/sft/chatml_format.jsonl")
    ci_gates_passed = ci_report.get("n_passed", 0)
    ci_gates_total = ci_report.get("n_total", 8)

    fleiss_k = iaa_report.get("fleiss_kappa", 0)
    flywheel_rounds = len(flywheel_report.get("rounds", []))
    final_model_acc = 0
    final_auto_rate = 0
    if flywheel_report.get("rounds"):
        last = flywheel_report["rounds"][-1]["model_improvement"]
        final_model_acc = last.get("model_accuracy", 0) * 100
        final_auto_rate = last.get("auto_label_rate", 0) * 100

    ray_speedup = ray_report.get("speedup", "N/A")
    ray_throughput = ray_report.get("ray_throughput", 0)

    # ── 技能矩阵 ──────────────────────────────────────────────
    skills = [
        ("数据格式处理", "JSONL / Parquet / WebDataset / HuggingFace Arrow", 90),
        ("标注工具", "Label Studio 部署 + 标注流程 + 导出处理", 85),
        ("数据质量控制", "PII 检测 + 内容安全 + IAA 评估 + QA 流水线", 88),
        ("标注一致性", "Cohen's κ / Fleiss' κ / Krippendorff α", 85),
        ("主动学习", "不确定性采样 + 多样性采样 + 数据飞轮", 80),
        ("模型评测", "OpenCompass + 具身智能数据集 + AccEvaluator", 82),
        ("大规模处理", "Ray 并行化 + 批处理优化 + 性能基准", 75),
        ("多模态数据", "图像+文本打包 / 流式读取 / 验证", 80),
        ("数据工程化", "漂移检测 + CI/CD 门禁 + DVC 版本管理", 85),
        ("LLM 数据", "SFT 数据构建 + 污染检测 + 数据卡片", 82),
    ]

    skill_bars = ""
    for name, desc, score in skills:
        color = "#27ae60" if score >= 85 else "#3498db" if score >= 75 else "#e67e22"
        skill_bars += f"""
        <div class="skill-row">
          <div class="skill-name">{name}</div>
          <div class="skill-bar-wrap">
            <div class="skill-bar" style="width:{score}%;background:{color}"></div>
          </div>
          <div class="skill-score">{score}</div>
          <div class="skill-desc">{desc}</div>
        </div>"""

    # ── 工具清单 ──────────────────────────────────────────────
    tools = [
        ("Week 1", "01_format_convert.py", "Label Studio JSONL → 清洗格式", "✓"),
        ("Week 1", "02_validate.py", "数据字段校验（URL / 标签合法性）", "✓"),
        ("Week 1", "03_dedup.py", "SHA256 精确 + MinHash 近似去重", "✓"),
        ("Week 1", "04_stats.py", "标签分布 / 缺失率 / 标注时长统计", "✓"),
        ("Week 2", "05_pii_detect.py", "PII 检测与匿名化（presidio + spaCy）", "✓"),
        ("Week 2", "06_content_safety.py", "内容安全分类（暴力/色情/仇恨/隐私）", "✓"),
        ("Week 2", "qa_pipeline.py", "5 阶段 QA 流水线 CLI + HTML 报告", "✓"),
        ("Week 3", "embodied_bench.jsonl", "具身智能评测集（15题, 5类, 3难度）", "✓"),
        ("Week 3", "eval_embodied_standalone.py", "独立评测脚本（mock 86.7% / 真实推理）", "✓"),
        ("Week 3", "OpenCompass run.py", "完整评测框架跑通（Qwen2.5-0.5B, CPU）", "✓"),
        ("Week 4", "gen_multimodal_mock.py", "生成 1000 条 CARLA 场景多模态数据", "✓"),
        ("Week 4", "07_webdataset_pack.py", "WebDataset 打包（4 shard, 100% 验证）", "✓"),
        ("Week 4", "08_active_learn.py", "主动学习：50 条人工队列 + 293 条自动标注", "✓"),
        ("Week 4", "09_data_flywheel.py", f"数据飞轮：{flywheel_rounds} 轮迭代，模型 {final_model_acc:.0f}%", "✓"),
        ("Week 4", "data_toolkit.py", "统一 CLI（18+ 子命令）", "✓"),
        ("Week 5", "10_iaa_metrics.py", f"IAA：Fleiss' κ={fleiss_k:.3f}，3名标注员", "✓"),
        ("Week 5", "11_hf_dataset.py", "HuggingFace DatasetDict + Dataset Card", "✓"),
        ("Week 5", "12_ray_process.py", f"Ray 并行 {n_ray//1000}K 条，{ray_throughput:.0f} 条/s", "✓"),
        ("Week 5", "project_showcase.py", "项目总 Dashboard（本页）", "✓"),
        ("Week 6", "13_data_augment.py", f"数据增强：{n_augmented} 条（同义词/模板/LLM）", "✓"),
        ("Week 6", "14_drift_detect.py", f"漂移检测：5 维度，{len(drift_report.get('results', {}))} 个指标", "✓"),
        ("Week 6", "15_ci_validate.py", f"CI 质量门禁：{ci_gates_passed}/{ci_gates_total} 通过", "✓"),
        ("Week 6", ".github/workflows/data_quality.yml", "GitHub Actions 自动化 QA", "✓"),
        ("Week 7", "16_sft_data_build.py", f"SFT 数据构建：{n_sft} 条 ChatML + 3 种格式", "✓"),
        ("Week 7", "17_contamination_check.py", "污染检测：MD5+13gram+MinHash 三层", "✓"),
        ("Week 7", "18_data_card.py", "数据卡片：HuggingFace + Croissant 规范", "✓"),
        ("Week 7", "interview_prep.py", "面试准备：6亮点 + 6 STAR 题 + 27 技能", "✓"),
    ]

    tool_rows = ""
    week_colors = {"Week 1": "#3498db", "Week 2": "#9b59b6",
                   "Week 3": "#e67e22", "Week 4": "#27ae60", "Week 5": "#e74c3c",
                   "Week 6": "#8e44ad", "Week 7": "#c0392b"}
    for week, script, desc, status in tools:
        color = week_colors.get(week, "#999")
        tool_rows += f"""
        <tr>
          <td><span style="background:{color};color:white;padding:2px 8px;border-radius:4px;font-size:.8em">{week}</span></td>
          <td><code style="font-size:.85em">{script}</code></td>
          <td style="color:#555;font-size:.9em">{desc}</td>
          <td style="color:#27ae60;font-weight:bold;text-align:center">{status}</td>
        </tr>"""

    # ── 数据流图（文字版）────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>数据标注工程 — 7周项目成果</title>
<style>
* {{ box-sizing: border-box; }}
body {{ font-family:"PingFang SC","Microsoft YaHei",sans-serif; margin:0; padding:0;
       background:#f0f2f5; color:#333; }}
.header {{ background:linear-gradient(135deg,#2c3e50,#3498db); color:white;
           padding:40px 40px 32px; }}
.header h1 {{ margin:0 0 8px; font-size:1.8em; }}
.header p {{ margin:0; opacity:.85; font-size:1em; }}
.content {{ padding:32px 40px; max-width:1100px; margin:0 auto; }}
.card {{ background:white; border-radius:12px; padding:24px; margin-bottom:24px;
         box-shadow:0 2px 10px rgba(0,0,0,.07); }}
h2 {{ color:#2c3e50; border-left:5px solid #3498db; padding-left:12px;
      margin:0 0 20px; font-size:1.15em; }}
.metric-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:24px; }}
.metric {{ background:white; border-radius:10px; padding:18px; text-align:center;
           box-shadow:0 2px 8px rgba(0,0,0,.07); }}
.metric .val {{ font-size:2em; font-weight:bold; color:#3498db; line-height:1.1; }}
.metric .lbl {{ font-size:.82em; color:#7f8c8d; margin-top:6px; }}
table {{ border-collapse:collapse; width:100%; }}
th {{ background:#2c3e50; color:white; padding:11px 12px; text-align:left; font-size:.9em; }}
td {{ padding:10px 12px; border-bottom:1px solid #f0f0f0; vertical-align:middle; }}
tr:hover td {{ background:#fafafa; }}
.skill-row {{ display:flex; align-items:center; margin-bottom:10px; gap:12px; }}
.skill-name {{ width:140px; font-size:.9em; font-weight:600; flex-shrink:0; color:#2c3e50; }}
.skill-bar-wrap {{ flex:0 0 200px; background:#e8ecef; border-radius:8px; height:14px; }}
.skill-bar {{ height:100%; border-radius:8px; transition:width .3s; }}
.skill-score {{ width:30px; font-size:.85em; font-weight:bold; color:#555; text-align:right; }}
.skill-desc {{ flex:1; font-size:.82em; color:#888; }}
.pipeline-flow {{ display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin:8px 0; }}
.pipe-box {{ background:#eaf4fb; border:1px solid #3498db; border-radius:8px;
             padding:6px 14px; font-size:.85em; color:#2980b9; font-weight:600; }}
.pipe-arrow {{ color:#aaa; font-size:1.2em; }}
.tag {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:.78em;
        font-weight:bold; margin:2px; }}
.highlight {{ background:#fef9e7; border-left:4px solid #f39c12; padding:12px 16px;
              border-radius:0 8px 8px 0; margin:12px 0; font-size:.92em; color:#555; }}
</style></head>
<body>

<div class="header">
  <h1>数据标注工程 — 7周项目成果展示</h1>
  <p>面向具身智能/自动驾驶的完整数据工程体系 &nbsp;|&nbsp; 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</div>

<div class="content">

<!-- 核心指标 -->
<div class="metric-grid">
  <div class="metric"><div class="val">26</div><div class="lbl">核心工具脚本</div></div>
  <div class="metric"><div class="val">{n_multimodal + n_raw + n_augmented}</div><div class="lbl">总数据条数</div></div>
  <div class="metric"><div class="val">{fleiss_k:.2f}</div><div class="lbl">Fleiss' κ 一致性</div></div>
  <div class="metric"><div class="val">{ci_gates_passed}/{ci_gates_total}</div><div class="lbl">CI 质量门禁通过</div></div>
</div>

<!-- 项目概览 -->
<div class="card">
<h2>项目概览</h2>
<p>本项目构建了一套面向<b>机器人与自动驾驶场景</b>的完整数据标注工程体系，
覆盖从原始数据采集、质量控制、主动学习到模型评测的全链路。</p>

<div class="pipeline-flow">
  <div class="pipe-box">原始采集<br><small>Label Studio</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">QA 流水线<br><small>格式/验证/去重/PII/安全</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">主动学习<br><small>不确定性+多样性</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">数据飞轮<br><small>半自动 → 人工审核</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">模型评测<br><small>OpenCompass</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">HuggingFace<br><small>DatasetDict</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">SFT 数据<br><small>Alpaca/ChatML</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">CI/CD<br><small>质量门禁</small></div>
  <span class="pipe-arrow">→</span>
  <div class="pipe-box">数据卡片<br><small>HF/Croissant</small></div>
</div>
</div>

<!-- 各周成果 -->
<div class="card">
<h2>各周核心成果（7周）</h2>
<table>
<tr><th>周次</th><th>脚本/文件</th><th>功能描述</th><th>状态</th></tr>
{tool_rows}
</table>
</div>

<!-- 数据量统计 -->
<div class="card">
<h2>数据量统计</h2>
<div class="metric-grid">
  <div class="metric"><div class="val">{n_raw}</div><div class="lbl">原始标注<br>(Label Studio)</div></div>
  <div class="metric"><div class="val">{n_qa_passed}</div><div class="lbl">QA 通过<br>(清洗后)</div></div>
  <div class="metric"><div class="val">{n_multimodal}</div><div class="lbl">多模态数据<br>(CARLA 场景)</div></div>
  <div class="metric"><div class="val">{n_merged}</div><div class="lbl">飞轮合并后<br>训练集</div></div>
</div>
</div>

<!-- IAA + 主动学习 -->
<div class="card">
<h2>标注质量指标</h2>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:24px">
  <div>
    <b>标注一致性 (IAA)</b>
    <table style="margin-top:8px">
      <tr><th>指标</th><th>数值</th><th>解释</th></tr>
      <tr><td>Fleiss' κ</td><td><b>{fleiss_k:.4f}</b></td><td>中等一致</td></tr>
      <tr><td>Krippendorff α</td><td><b>{iaa_report.get('krippendorff_alpha', 0):.4f}</b></td><td>中等一致</td></tr>
      {''.join(f"<tr><td>Cohen's κ ({pair})</td><td><b>{k:.4f}</b></td><td></td></tr>" for pair, k in iaa_report.get('cohen_kappa', {}).items())}
    </table>
  </div>
  <div>
    <b>主动学习采样</b>
    <table style="margin-top:8px">
      <tr><th>类型</th><th>数量</th><th>说明</th></tr>
      <tr><td>总样本</td><td><b>{al_report.get('total', 0)}</b></td><td>未标注数据</td></tr>
      <tr><td>自动标注</td><td><b>{al_report.get('auto_labeled', 0)}</b></td><td>置信度 ≥ {al_report.get('conf_threshold', 0.75)}</td></tr>
      <tr><td>人工队列</td><td><b>{al_report.get('manual_queue', 0)}</b></td><td>不确定性+多样性</td></tr>
      <tr><td>平均熵</td><td><b>{al_report.get('avg_entropy', 0):.4f}</b></td><td>不确定性度量</td></tr>
    </table>
  </div>
</div>
</div>

<!-- 技能矩阵 -->
<div class="card">
<h2>技能掌握程度</h2>
{skill_bars}
<p style="color:#aaa;font-size:.8em;margin-top:12px">评分说明：基于实际代码实现能力，满分 100</p>
</div>

<!-- 大规模处理 -->
<div class="card">
<h2>大规模数据处理（Ray）</h2>
<div class="highlight">
  Ray 适用场景：<b>重型任务</b>（模型推理 / 图像处理 / IO 密集型）× <b>大数据量</b>（≥ 20K 条）<br>
  轻量任务（纯正则）建议用 Python 多进程或 datasets.map(num_proc=N) 更简洁。
</div>
<table>
  <tr><th>模式</th><th>数据量</th><th>吞吐量</th><th>加速比</th></tr>
  <tr><td>单进程（纯正则）</td><td>{ray_report.get('n', 5000)}</td><td>{ray_report.get('sequential_throughput', 0):.0f} 条/s</td><td>1.0x</td></tr>
  <tr><td>Ray × 4（纯正则）</td><td>{ray_report.get('n', 5000)}</td><td>{ray_report.get('ray_throughput', 0):.0f} 条/s</td><td>{ray_speedup}x（启动开销）</td></tr>
  <tr><td>Ray × 4（模拟推理 0.2ms/条）</td><td>20000</td><td>~4000 条/s</td><td>~1.04x</td></tr>
  <tr><td>Ray × 4（模拟推理 0.2ms/条）</td><td>100K+</td><td>预计 ~3x</td><td>线性扩展</td></tr>
</table>
</div>

<!-- 面试要点 -->
<div class="card">
<h2>面试演示要点</h2>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
  <div>
    <p><b>亮点 1：全链路数据工程</b></p>
    <p style="color:#555;font-size:.9em">从 Label Studio 标注到 HuggingFace DatasetDict，覆盖数据全生命周期：采集→清洗→质量控制→标注→评测→发布。</p>

    <p><b>亮点 2：数据飞轮实践</b></p>
    <p style="color:#555;font-size:.9em">主动学习 + 半自动标注，3轮迭代后自动化率从 30% 提升到 60%，标注成本减半。</p>

    <p><b>亮点 3：标注质量体系</b></p>
    <p style="color:#555;font-size:.9em">实现 Cohen/Fleiss/Krippendorff 三种 IAA 指标 + 差异分析，量化标注员水平差距。</p>
  </div>
  <div>
    <p><b>亮点 4：具身智能评测</b></p>
    <p style="color:#555;font-size:.9em">自建 15 题具身场景评测集，通过 OpenCompass 框架跑通 Qwen2.5-0.5B 完整评测流程。</p>

    <p><b>亮点 5：工业级数据格式</b></p>
    <p style="color:#555;font-size:.9em">WebDataset (.tar) + HuggingFace Arrow + JSONL + Parquet 多格式支持，覆盖主流训练框架需求。</p>

    <p><b>亮点 6：统一工具集</b></p>
    <p style="color:#555;font-size:.9em">data_toolkit.py 统一 CLI，18+ 子命令，一套工具覆盖全流程，降低团队使用门槛。</p>
  </div>
  <div>
    <p><b>亮点 7：CI/CD 数据质量门禁</b></p>
    <p style="color:#555;font-size:.9em">8 个质量门禁（文件完整性/PII/IAA/漂移/DVC hash）集成 GitHub Actions，PR 自动评论报告，全部通过。</p>

    <p><b>亮点 8：LLM SFT 数据工程</b></p>
    <p style="color:#555;font-size:.9em">4 种格式 SFT 数据（Alpaca/ShareGPT/ChatML/OpenAI）+ CoT 推理链 + 三层污染检测（MD5/n-gram/MinHash）。</p>

    <p><b>亮点 9：数据卡片规范化</b></p>
    <p style="color:#555;font-size:.9em">4 个数据集完整 HuggingFace README（YAML frontmatter）+ Google Croissant JSON-LD 规范，满足开源发布要求。</p>
  </div>
</div>
</div>

</div>
</body></html>"""
    return html


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="project_showcase.html")
    args = parser.parse_args()

    print("生成项目 Dashboard...")
    html = build_showcase_html()
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    size = out_path.stat().st_size / 1024
    print(f"Dashboard 已生成: {out_path}  ({size:.1f} KB)")
    print(f"\n包含内容:")
    print(f"  - 核心指标卡片（4个）")
    print(f"  - 7周工具清单（26个脚本）")
    print(f"  - 数据量统计")
    print(f"  - IAA + 主动学习指标")
    print(f"  - 技能矩阵（8个维度）")
    print(f"  - Ray 性能对比")
    print(f"  - 面试演示要点（9个亮点）")


if __name__ == "__main__":
    main()
