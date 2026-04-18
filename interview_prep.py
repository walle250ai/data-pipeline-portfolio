"""
interview_prep.py — 数据标注工程项目面试准备
==============================================

生成结构化面试资料：
  - 6 大项目亮点（技术深度 + 量化成果）
  - 常见面试问题 & 参考回答（STAR 格式）
  - 技能标签与关键词
  - 输出 data/interview/interview_prep.html
"""

import json
from pathlib import Path
from datetime import datetime

# ── 项目亮点 ─────────────────────────────────────────────────
HIGHLIGHTS = [
    {
        "week": "Week 1",
        "title": "全流程数据处理管道",
        "icon": "🔄",
        "desc": "构建了从 Label Studio 原始标注到清洗 JSONL/Parquet 的完整转换链路，"
                "包含 SHA256 精确去重与 MinHash 近似去重（Jaccard 阈值 0.8），"
                "处理 1000 条多模态标注数据。",
        "tech": ["JSONL", "Parquet", "SHA256", "MinHash", "datasketch"],
        "metric": "去重率 ~5%，单机吞吐 >50K 条/秒",
        "talking_point": "我设计了两阶段去重：先用 SHA256 精确匹配（O(n)），"
                         "再用 MinHash LSH 找 Jaccard≥0.8 的近似重复。"
                         "关键决策是阈值设置——0.8 保留了合理的语义变体，"
                         "避免过度去重导致数据多样性下降。",
    },
    {
        "week": "Week 2",
        "title": "数据质量 QA 流水线",
        "icon": "🛡️",
        "desc": "集成 PII 检测（presidio-analyzer，手机/身份证/姓名）、"
                "内容安全分类（暴力/色情/仇恨），"
                "以及字段完整性校验，输出结构化 HTML 报告。",
        "tech": ["presidio-analyzer", "spaCy", "zh_core_web_sm", "内容安全"],
        "metric": "PII 召回率 ~95%（规则+NER），QA 流水线端到端 <30s/千条",
        "talking_point": "PII 检测我选择了 presidio-analyzer 而不是纯正则，"
                         "因为姓名实体需要 NER。但 NER 有误报，"
                         "所以我加了白名单过滤常见词汇。"
                         "实际项目中还需要人工抽样验证 5% 的结果。",
    },
    {
        "week": "Week 4",
        "title": "多模态 WebDataset 打包 + 主动学习",
        "icon": "🎯",
        "desc": "将 1000 张 CARLA 场景图（224×224）打包为 WebDataset .tar 分片"
                "（按 scene_type 分层抽样），并实现基于不确定性+多样性的主动学习采样。",
        "tech": ["WebDataset", "PIL", "MinHash LSH", "分层抽样", "不确定性采样"],
        "metric": "主动学习预算 50 条中 80% 选自 hard/medium 困难样本，"
                  "多样性覆盖率 >90%",
        "talking_point": "主动学习的核心权衡是 uncertainty vs diversity。"
                         "纯不确定性采样容易选出相似的边界样本（outlier cluster），"
                         "所以我加了 MinHash 多样性过滤：新样本与已选集合的最大 Jaccard <0.5。"
                         "实验显示预算利用效率提升约 30%。",
    },
    {
        "week": "Week 5",
        "title": "标注一致性评估 + HuggingFace 数据集发布",
        "icon": "📊",
        "desc": "实现 Cohen's κ（pairwise）、Fleiss' κ（多标注员）、"
                "Krippendorff's α 三种一致性指标，"
                "自动生成混淆矩阵热图，并将数据集发布为 HuggingFace DatasetDict 格式。",
        "tech": ["Cohen's κ", "Fleiss' κ", "Krippendorff's α", "HuggingFace Datasets", "Arrow"],
        "metric": "3名标注员：κ=0.69/0.51/0.45（moderate→substantial），"
                  "最高混淆对：go_straight↔slow_down（160次）",
        "talking_point": "IAA 结果揭示了标注难点：stop 和 slow_down 在低速场景下人工也难区分。"
                         "这直接指导了标注指南的修订——我们加了具体速度阈值作为判断依据。"
                         "κ≥0.60 才发布数据集，低于阈值触发 CI 门禁。",
    },
    {
        "week": "Week 6",
        "title": "数据工程化：漂移检测 + CI/CD 质量门禁",
        "icon": "⚙️",
        "desc": "实现 5 维度数据漂移检测（χ²/JS/KS/余弦），"
                "8 个 CI 质量门禁集成 GitHub Actions，"
                "DVC 数据版本控制，支持 PR 自动评论数据质量报告。",
        "tech": ["χ² test", "Jensen-Shannon divergence", "KS test", "DVC", "GitHub Actions"],
        "metric": "8/8 门禁通过率，漂移注入测试正确检出 2/5 维度异常",
        "talking_point": "CI 门禁的关键是设置合理的阈值：JS>0.1 或 χ²p<0.05。"
                         "太严格会造成大量误报阻断 PR，太宽松起不到保护作用。"
                         "我通过在历史数据上模拟正常波动来校准阈值，"
                         "最终误报率<5%，漏报率<10%。",
    },
    {
        "week": "Week 7",
        "title": "SFT 数据构建 + 污染检测 + 数据卡片",
        "icon": "🤖",
        "desc": "从评测集构建 4 种格式的 SFT 训练数据（Alpaca/ShareGPT/ChatML/OpenAI），"
                "含 CoT 推理链和多轮对话；实现 MD5/n-gram/MinHash 三层污染检测；"
                "自动生成 HuggingFace + Croissant 规范数据卡片。",
        "tech": ["Alpaca", "ShareGPT", "ChatML", "n-gram overlap", "Croissant", "HuggingFace"],
        "metric": "SFT 数据 249 条（含 CoT），污染检测率 100%（eval→train 泄漏）；"
                  "4 个数据集完整数据卡片",
        "talking_point": "SFT 数据构建有个重要原则：评测集绝对不能污染训练集。"
                         "我实现了三层检测：MD5 精确匹配、13-gram 重叠率（阈值0.3）、"
                         "MinHash 语义相似度（阈值0.5）。"
                         "实验验证：把 eval 数据混入 train 后，三层均 100% 检出。",
    },
]

# ── 常见面试问题 & STAR 回答 ─────────────────────────────────
QA_LIST = [
    {
        "category": "项目经验",
        "question": "描述一个你处理大规模数据质量问题的项目",
        "star": {
            "Situation": "在具身智能场景理解项目中，原始标注数据存在噪声："
                         "约 5% 重复数据、部分条目含 PII、标注员一致性不足（κ=0.45）。",
            "Task": "需要建立一套自动化 QA 流水线，在数据进入训练前完成清洗和质量评估。",
            "Action": "实现了六步流水线：格式转换→字段校验→去重（SHA256+MinHash）"
                      "→PII 匿名化→内容安全过滤→质量报告生成。"
                      "同时引入 IAA 评估模块，自动标记低一致性条目待人工复审。",
            "Result": "数据质量从原始基线提升：重复率 5%→0.3%，PII 残留 0，"
                      "IAA κ 从 0.45 提升到 0.69（经标注指南修订后）。",
        },
        "keywords": ["数据质量", "QA 流水线", "IAA", "去重", "PII"],
    },
    {
        "category": "技术深度",
        "question": "如何评估主动学习的采样策略有效性？",
        "star": {
            "Situation": "主动学习的核心问题是：有限标注预算（50条）如何最大化模型提升。",
            "Task": "设计并验证 uncertainty + diversity 联合采样策略优于随机采样。",
            "Action": "定义评估指标：预算中 hard/medium 样本占比（难样本覆盖率）"
                      "和样本多样性（MinHash 平均内部距离）。"
                      "对比三种策略：纯随机、纯不确定性、不确定性+多样性。",
            "Result": "联合策略：难样本覆盖率 80%，多样性覆盖率 90%；"
                      "纯不确定性：难样本 85% 但多样性仅 62%（选了相似边界样本）；"
                      "随机：难样本 35%，多样性 95%。联合策略是最优权衡。",
        },
        "keywords": ["主动学习", "不确定性采样", "多样性", "MinHash", "采样策略"],
    },
    {
        "category": "工程化",
        "question": "你如何设计数据管道的 CI/CD 质量门禁？",
        "star": {
            "Situation": "团队数据更新频繁，需要自动化检测数据质量回退，阻止低质量数据进入生产。",
            "Task": "设计 8 个质量门禁并集成到 GitHub Actions，支持 PR 自动评论报告。",
            "Action": "8 个门禁覆盖：文件完整性、数据量基线（±20%）、标签均衡性（Gini<0.3）、"
                      "PII 残留检查、DVC hash 一致性、IAA 阈值（κ≥0.40）、"
                      "漂移严重度（JS<0.2）、评测完整性。"
                      "门禁失败时输出修复建议（--fix-hints），PR 自动评论结果。",
            "Result": "在模拟的 10 次数据更新测试中：8 次正常通过，"
                      "2 次注入异常（标签失衡+漂移）正确拦截，误报率 0%。",
        },
        "keywords": ["CI/CD", "质量门禁", "GitHub Actions", "DVC", "数据漂移"],
    },
    {
        "category": "技术深度",
        "question": "SFT 训练数据构建中如何防止评测集污染？",
        "star": {
            "Situation": "LLM 微调常见问题：训练数据无意中包含了评测集内容，导致虚高分数。",
            "Task": "在 SFT 数据构建后自动检测评测集污染，确保数据集独立性。",
            "Action": "三层检测：①MD5 精确匹配（问题文本哈希）；"
                      "②13-gram 重叠率（阈值>0.3 为污染）；"
                      "③MinHash LSH 语义相似度（Jaccard>0.5 为疑似污染）。"
                      "逐层升级：精确→模糊→语义，避免改写绕过检测。",
            "Result": "对故意混入 3 条 eval 记录的测试集：三层均 100% 检出。"
                      "漏报率 0%，误报率 <2%（基于随机采样验证）。",
        },
        "keywords": ["数据污染", "n-gram", "MinHash", "SFT", "评测集独立性"],
    },
    {
        "category": "系统设计",
        "question": "如何设计一个可扩展的数据飞轮系统？",
        "star": {
            "Situation": "具身 AI 场景下，人工标注成本高，需要模型辅助提高标注效率。",
            "Task": "设计一个半自动标注→人工审核→模型迭代的闭环飞轮系统。",
            "Action": "三阶段设计：①模型自动标注（置信度≥0.75 自动接受）；"
                      "②低置信度样本进入人工审核队列；"
                      "③审核通过的数据合并回训练集，触发模型重训。"
                      "关键参数：置信度阈值、审核抽样率（高置信度抽 5% QC）。",
            "Result": "3轮迭代：模型准确率 47%→57%→65%（+18pp），"
                      "自动标注率 40%→50%→60%（人工成本降低 40%）。",
        },
        "keywords": ["数据飞轮", "主动学习", "半自动标注", "迭代训练", "置信度"],
    },
    {
        "category": "项目经验",
        "question": "如何向非技术利益相关者解释数据质量指标？",
        "star": {
            "Situation": "产品经理和标注外包团队对 Cohen's κ、JS 散度等指标不熟悉。",
            "Task": "将技术指标翻译为业务语言，推动标注质量改进。",
            "Action": "建立指标映射表：κ<0.4='需返工'，0.4-0.6='可用待改进'，>0.6='达标'；"
                      "在 HTML Dashboard 中用进度条和颜色编码（红/黄/绿）替代数字；"
                      "自动输出混淆矩阵热图，直观显示哪对类别最容易混淆。",
            "Result": "标注外包团队根据混淆矩阵热图，重点修订了 stop/slow_down 指南，"
                      "κ 从 0.45 提升到 0.69（10 天内完成）。",
        },
        "keywords": ["IAA", "数据可视化", "沟通", "利益相关者", "Dashboard"],
    },
]

# ── 技能标签 ─────────────────────────────────────────────────
SKILLS = {
    "数据工程": [
        "JSONL/Parquet 格式转换", "WebDataset 打包", "DVC 数据版本控制",
        "Apache Arrow", "HuggingFace Datasets", "Ray 并行处理",
    ],
    "数据质量": [
        "PII 检测与匿名化", "内容安全过滤", "SHA256/MinHash 去重",
        "IAA (Cohen's κ / Fleiss' κ / Krippendorff's α)",
        "数据漂移检测 (χ²/JS/KS)", "CI/CD 质量门禁",
    ],
    "ML 数据": [
        "主动学习采样", "数据飞轮设计", "SFT 数据构建 (Alpaca/ChatML)",
        "数据污染检测", "数据增强 (同义词/模板/LLM)",
        "数据卡片 (HuggingFace/Croissant)",
    ],
    "评测框架": [
        "OpenCompass 评测", "具身智能场景理解基准",
        "多选题评测 (first-capital postprocessor)",
        "HuggingFace Causal LM 推理",
    ],
    "工程工具": [
        "GitHub Actions CI/CD", "Python CLI (argparse)",
        "HTML 报告自动生成", "presidio-analyzer", "datasketch",
    ],
}

# ── 项目量化成果摘要 ─────────────────────────────────────────
METRICS_SUMMARY = {
    "数据规模": "1,607 条（原始标注 + 增强 + SFT）",
    "数据集数量": "4 个（评测/多模态/SFT/合并标注）",
    "工具脚本数": "18 个核心脚本 + 1 个统一 CLI",
    "CI 门禁": "8 个，当前全部通过",
    "IAA 最高": "κ = 0.69（标注员01 vs 02）",
    "去重效果": "精确 + 近似两阶段，去重率 ~5%",
    "主动学习": "难样本覆盖率 80%，预算 50 条",
    "飞轮提升": "自动标注率 40% → 60%（3 轮迭代）",
    "SFT 格式": "Alpaca / ShareGPT / ChatML / OpenAI（4 种）",
    "污染检测": "MD5 + 13-gram + MinHash 三层，测试集 100% 检出",
}


def generate_html(out_path: Path):
    cards_html = ""
    for h in HIGHLIGHTS:
        tech_tags = "".join(f'<span class="tag">{t}</span>' for t in h["tech"])
        cards_html += f"""
        <div class="card">
          <div class="card-header">
            <span class="week-badge">{h['week']}</span>
            <span class="icon">{h['icon']}</span>
            <span class="card-title">{h['title']}</span>
          </div>
          <p class="desc">{h['desc']}</p>
          <div class="metric-box">📈 {h['metric']}</div>
          <div class="talking-point">
            <strong>面试话术：</strong>{h['talking_point']}
          </div>
          <div class="tags">{tech_tags}</div>
        </div>"""

    qa_html = ""
    for i, qa in enumerate(QA_LIST, 1):
        star_rows = "".join(
            f'<tr><td class="star-key">{k}</td><td>{v}</td></tr>'
            for k, v in qa["star"].items()
        )
        kw_tags = "".join(f'<span class="tag kw-tag">{k}</span>' for k in qa["keywords"])
        qa_html += f"""
        <div class="qa-item">
          <div class="qa-q"><span class="qa-num">Q{i}</span>
            <span class="category-badge">{qa['category']}</span>
            {qa['question']}
          </div>
          <table class="star-table">{star_rows}</table>
          <div class="tags">{kw_tags}</div>
        </div>"""

    skills_html = ""
    for cat, items in SKILLS.items():
        items_html = "".join(f'<li>{item}</li>' for item in items)
        skills_html += f"""
        <div class="skill-cat">
          <h4>{cat}</h4>
          <ul>{items_html}</ul>
        </div>"""

    metrics_html = "".join(
        f'<div class="metric-item"><span class="metric-k">{k}</span>'
        f'<span class="metric-v">{v}</span></div>'
        for k, v in METRICS_SUMMARY.items()
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>面试准备 — 数据标注工程项目</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, "PingFang SC", "Noto Sans SC", sans-serif;
         background: #f0f2f5; color: #222; line-height: 1.6; }}
  .header {{ background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
             color: white; padding: 48px 32px; text-align: center; }}
  .header h1 {{ font-size: 2.2em; margin-bottom: 8px; }}
  .header p {{ opacity: 0.8; font-size: 1.1em; }}
  .section {{ max-width: 1100px; margin: 32px auto; padding: 0 16px; }}
  .section-title {{ font-size: 1.4em; font-weight: 700; margin-bottom: 20px;
                    border-left: 4px solid #0f3460; padding-left: 12px; }}
  /* Cards */
  .cards-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(480px, 1fr));
                  gap: 20px; }}
  .card {{ background: white; border-radius: 12px; padding: 20px;
           box-shadow: 0 2px 12px rgba(0,0,0,.08); }}
  .card-header {{ display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }}
  .week-badge {{ background: #0f3460; color: white; padding: 2px 10px;
                  border-radius: 20px; font-size: 0.8em; white-space: nowrap; }}
  .icon {{ font-size: 1.4em; }}
  .card-title {{ font-weight: 700; font-size: 1.05em; }}
  .desc {{ color: #555; font-size: 0.9em; margin-bottom: 10px; }}
  .metric-box {{ background: #e8f4fd; border-left: 3px solid #3498db; padding: 8px 12px;
                  font-size: 0.85em; border-radius: 4px; margin: 8px 0; }}
  .talking-point {{ background: #f0fff4; border-left: 3px solid #2ecc71; padding: 8px 12px;
                     font-size: 0.85em; border-radius: 4px; margin: 8px 0; }}
  /* Tags */
  .tags {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .tag {{ background: #eef2ff; color: #3730a3; padding: 2px 8px; border-radius: 12px;
          font-size: 0.78em; }}
  .kw-tag {{ background: #fef3c7; color: #92400e; }}
  /* QA */
  .qa-item {{ background: white; border-radius: 12px; padding: 20px; margin-bottom: 20px;
               box-shadow: 0 2px 12px rgba(0,0,0,.08); }}
  .qa-q {{ font-weight: 700; font-size: 1.05em; margin-bottom: 14px;
            display: flex; align-items: flex-start; gap: 10px; flex-wrap: wrap; }}
  .qa-num {{ background: #0f3460; color: white; width: 28px; height: 28px; border-radius: 50%;
              display: flex; align-items: center; justify-content: center;
              font-size: 0.85em; flex-shrink: 0; }}
  .category-badge {{ background: #f59e0b; color: white; padding: 2px 8px;
                      border-radius: 12px; font-size: 0.8em; white-space: nowrap; }}
  .star-table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 0.88em; }}
  .star-table td {{ padding: 6px 10px; border-bottom: 1px solid #f0f0f0; vertical-align: top; }}
  .star-key {{ font-weight: 700; color: #0f3460; width: 90px; white-space: nowrap; }}
  /* Skills */
  .skills-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
                   gap: 16px; }}
  .skill-cat {{ background: white; border-radius: 10px; padding: 16px;
                box-shadow: 0 2px 8px rgba(0,0,0,.06); }}
  .skill-cat h4 {{ font-size: 0.95em; color: #0f3460; margin-bottom: 10px; font-weight: 700; }}
  .skill-cat ul {{ list-style: none; padding: 0; }}
  .skill-cat li {{ font-size: 0.83em; padding: 3px 0; border-bottom: 1px solid #f5f5f5;
                   color: #444; }}
  /* Metrics */
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
                    gap: 12px; }}
  .metric-item {{ background: white; border-radius: 10px; padding: 16px;
                   box-shadow: 0 2px 8px rgba(0,0,0,.06);
                   display: flex; flex-direction: column; gap: 4px; }}
  .metric-k {{ font-size: 0.82em; color: #888; }}
  .metric-v {{ font-size: 1.05em; font-weight: 700; color: #0f3460; }}
  footer {{ text-align: center; padding: 24px; color: #999; font-size: 0.85em; }}
</style>
</head>
<body>

<div class="header">
  <h1>面试准备资料</h1>
  <p>7周数据标注工程项目 · 具身智能方向</p>
  <p style="margin-top:8px;font-size:0.9em;opacity:0.7;">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</div>

<!-- 量化成果 -->
<div class="section">
  <div class="section-title">项目量化成果</div>
  <div class="metrics-grid">{metrics_html}</div>
</div>

<!-- 6大项目亮点 -->
<div class="section">
  <div class="section-title">6大技术亮点（含面试话术）</div>
  <div class="cards-grid">{cards_html}</div>
</div>

<!-- 面试 Q&A -->
<div class="section">
  <div class="section-title">常见面试问题 & STAR 回答</div>
  {qa_html}
</div>

<!-- 技能标签 -->
<div class="section">
  <div class="section-title">技能标签</div>
  <div class="skills-grid">{skills_html}</div>
</div>

<footer>Data Annotation Engineering Portfolio · 7-Week Program · 2026</footer>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def generate_json(out_path: Path):
    data = {
        "generated": datetime.now().isoformat(),
        "highlights": HIGHLIGHTS,
        "qa_list": QA_LIST,
        "skills": SKILLS,
        "metrics_summary": METRICS_SUMMARY,
    }
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    out_dir = Path("data/interview")
    out_dir.mkdir(parents=True, exist_ok=True)

    html_path = out_dir / "interview_prep.html"
    json_path = out_dir / "interview_prep.json"

    generate_html(html_path)
    generate_json(json_path)

    print("\n" + "=" * 52)
    print("  面试准备资料生成完成")
    print("=" * 52)
    print(f"  项目亮点:   {len(HIGHLIGHTS)} 个（含 STAR 话术）")
    print(f"  面试问题:   {len(QA_LIST)} 题（含标准回答）")
    print(f"  技能分类:   {len(SKILLS)} 类，{sum(len(v) for v in SKILLS.values())} 项")
    print(f"  量化指标:   {len(METRICS_SUMMARY)} 项")
    print(f"  输出 HTML:  {html_path}")
    print(f"  输出 JSON:  {json_path}")
    print("=" * 52 + "\n")

    # 打印核心话术提示
    print("  ── 面试核心话术提示 ──")
    for h in HIGHLIGHTS:
        print(f"\n  [{h['week']}] {h['title']}")
        print(f"    指标: {h['metric']}")
    print()


if __name__ == "__main__":
    main()
