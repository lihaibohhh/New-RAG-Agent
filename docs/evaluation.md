# 测试与评测指南

项目区分离线回归、真实知识库的检索指标评测、检索后回答生成/RAGAS，以及完整 Agent
多轮对话验收。这些测试覆盖的链路不同，不能互相替代。

当前运行与测试入口以本指南、[测试目录说明](../tests/README.md)及
[建库模块](../knowledge/ingestion/README.md)为准。过渡期实验脚本已不在仓库中，
其历史结果不能作为当前代码的测试成绩。

## 历史实验摘要

以下为原记录的摘要，本次文档清理没有重跑实验或重新核验临时产物。

| 阶段 | 范围 | 当时结果与限制 |
|---|---|---|
| 2026-12-07 首轮新旧建库对照 | 9 份页包、13 页、60 次真实模型调用 | 评级题旧／新均 5/8；其他数值题 9/11 → 6/11，暴露整篇拒绝、错页、单位关联与补表成本问题 |
| 2026-12-07 简化初版最终对照 | 11 份报告的 14 份页包、18 页、26 题、102 次真实模型调用 | 旧 21/26、新 25/26；短表补充未增加正确题数，输入增加约 15.2%；续表仍有漏召回 |
| 2026-12-15 图表上下文修复前后 | 4 份完整 PDF、122 页、同一固定 15 题 | 修复前 Top-3 为 8/15，加入主题后 14/15，唯一标题回取后 15/15；后两组复用解析产物，不是重新转换 PDF |

各阶段题集和规则不同，不能串成连续质量提升曲线。历史实验使用的
`experiments/pdf_ingestion` 已不存在，临时证据包不是仓库内可复现基线。
仅依赖该目录的 7 个旧测试文件及无测试用例的静态问答文件已清理；
当前解析、质量、来源、API 和架构回归继续保留。

后续实现的专项记录见[文档索引](README.md)。真实评测应记录代码版本、语料快照、
设备与模型、候选数、批次大小、缓存状态和并发度，分别报告质量及 P50/P95 延迟。

## 离线回归

优先运行与改动相关的最小测试：

```powershell
conda run -n new_agent python -m pytest tests/api/test_usage.py -q
conda run -n new_agent python -m pytest tests/test_skills.py -q
```

完整 API 回归：

```powershell
conda run -n new_agent python -m pytest tests/api -q
```

API 测试使用 FakeAgent 和 fakeredis，不访问真实 LLM、Redis、PostgreSQL 或外网。
Streamlit 入口位于 `scripts/streamlit_app.py`，不属于 pytest 测试集。

## 提示词与研究 Skill 同题对照

2026-12-18的60轮真实调用对照、来源核验与剩余问题见
[研究提示词验收记录](research-prompt-validation-2026-12-18.md)。

`scripts/compare_research_prompts.py` 是显式付费的完整 Agent 验收脚本，不属于离线 pytest。
它使用真实 Knowledge HTTP 与已配置的 DeepSeek，发送命中的文档文字和按需原图；会话使用
MemorySaver，不连接 PostgreSQL，也不允许执行文件生成或联网搜索工具。

修改前先把 `react_agent/agent/prompts.py` 和
`react_agent/skills/builtin/industry_market_research/SKILL.md` 复制到新的系统临时目录，
分别命名为 `baseline_prompts.py`、`baseline_skill.md`，再修改工作区并执行：

```powershell
conda run -n new_agent python -m scripts.compare_research_prompts `
  --baseline-dir "$baselineDir" --output "$baselineDir/results.json" `
  --repeats 3 --max-calls 120 --allow-paid
```

`$baselineDir` 指上述快照目录；结果路径必须尚不存在。两组各以新内存会话顺序回答同样五题，
重复间交替组别顺序。原会话的医疗总结、ERP原图读数和增长计算为前三题，另有明确CAGR题和
确保触发行业研究Skill的有限总结题。脚本保存回答、来源工具结果、实际Skill选择、用量、
图片诊断、配置和提示词快照/哈希；工具预算、模型参数和知识库保持一致。

`--variants candidate` 可只复测后续候选；此前基线仍须保留，不能把已调参的候选充作独立基线。
`--max-calls` 限制脚本级模型调用次数；Provider内部重试可能额外发送请求。
Redis会被预热，耗时只作参考，不能视为严格冷缓存延迟对照。
结果需人工核对必要字段、来源与额外推断，字数和Token下降不等于答案质量提高。

本次功能相关的组合回归：

```powershell
conda run -n new_agent python -m pytest tests/api tests/architecture `
  tests/test_context_management.py tests/test_chunk_lookup_and_neighbors.py `
  tests/test_multipage_and_cross_rag.py tests/test_pdf_adjacency.py `
  tests/test_semantic_cache_diagnostics.py tests/test_reranker_micro_batch.py -q
```

覆盖批量 ID 读取、正文邻接规则、多页字段传递、同轮跨 RAG 临时去重、原始 Top-K
持久化、逐 Chunk 缓存门槛及上下文预算等离线契约。它不测真实模型的事实忠实度，
也没有覆盖所有已知异常输入或证明生产延迟达标。PDF 解析回归还可单独运行
`tests/test_local_pdf_parser.py` 与 `tests/test_docling_pdf_parser.py`。

## 评测模块

| 模块 | 职责 |
|---|---|
| `eval/dataset/` | Chunk 数据源、分层抽样、证据校验、问答生成和数据集 Bundle |
| `eval/pipeline/` | 检索、回答生成、行为裁判、RAGAS、聚合与报告 |
| `eval.run_eval` | CLI、配置解析和阶段编排 |

## 数据集生成与审核

生成候选集会调用外部模型并产生费用：

```powershell
conda run -n new_agent python -m eval.dataset `
  --output eval/results/eval_dataset_docling_v1.candidate.jsonl `
  --max_chunks 150 --n_per_chunk 1 `
  --multi_chunk_ratio 0.25 --no_answer_count 20
```

审核候选集后，将通过项标记为 `review_status=approved`，再执行严格审计：

```powershell
conda run -n new_agent python -m eval.dataset.audit `
  --dataset eval/dataset/eval_dataset_docling_v1.jsonl --strict
```

可回答样本会检查引文、答案数字和多 Chunk 覆盖。无答案样本仍需执行全库检索筛查并
人工确认，不能仅依赖自动生成标签。

## 确定性检索评测

不调用生成或裁判 LLM，但会访问真实 Knowledge Service，并可能执行本地 Embedding
与 Reranker，因此不等于无外部依赖的离线单元测试。专用 Trace API 还要求
`KNOWLEDGE_SERVICE_EVALUATION_API_ENABLED=true`（按需在服务端显式开启）：

```powershell
conda run -n new_agent python -m eval.run_eval --deterministic_only --n 150
```

BM25、Vector、Hybrid 三路消融：

```powershell
conda run -n new_agent python -m eval.run_eval --deterministic_only --retrieval_mode bm25 --n 150
conda run -n new_agent python -m eval.run_eval --deterministic_only --retrieval_mode vector --n 150
conda run -n new_agent python -m eval.run_eval --deterministic_only --retrieval_mode hybrid --n 150
```

主要指标：

- Hit@K
- Precision@K
- Recall@K
- MRR
- nDCG@K
- P50/P95 检索延迟
- retrieval abstention rate

默认绕过语义查询缓存，并使用专用评测管道记录 BM25、Vector、Fusion、Filtered、
Reranker Input、Reranked 和 Final 阶段轨迹。

## RAGAS 与检索后回答生成评测

仅检索 RAGAS：

```powershell
conda run -n new_agent python -m eval.run_eval --retrieval_only --n 150
```

检索后直接生成回答并评测：

```powershell
conda run -n new_agent python -m eval.run_eval --n 150
```

这些模式会加载生成或裁判模型，可能访问外部服务并产生费用。正式评测不建议关闭
回答行为裁判。

CLI 的 `--model` 有自己的默认值，不能假定它自动复用应用的 `MODEL`；正式对比时应显式
指定模型并记录配置。

这里的回答由 `eval/pipeline/generation.py` 把检索 contexts 交给 LLM 直接生成，
没有调用完整 Agent 图，不覆盖 Skill、工具规划、多轮历史、邻居临时扩展或 Checkpoint 恢复。
当前评测上下文和来源记录主要使用单个 `source_page`，尚未完整贯通多页 `source_pages`；
不能用这条管道直接宣称已验收 Agent 邻居补齐与多页引用。

回答行为指标包括：

| 指标 | 含义 |
|---|---|
| `abstention_accuracy` | 无答案问题中正确拒答的比例 |
| `hallucination_rate` | 无答案问题中仍给出无依据答案的比例 |
| `false_refusal_rate` | 可回答问题中错误拒答的比例 |
| `negative_label_conflict_rate` | 检索证据与无答案标签发生冲突的比例 |
| `answerability_accuracy` | 可回答/不可回答行为的综合准确率 |
| `answerability_judge_coverage` | 成功完成行为判定的样本比例 |

无答案样本不参与 Recall、MRR、nDCG 或 RAGAS 正样本均值。

## 容器化正式基线

正式基线推荐使用一次性评测容器。它只通过 Knowledge Service API 读取 Chunk，不挂载
Chroma、模型缓存或私有研报。

```powershell
$compose = @('-f', 'docker-compose.yml', '-f', 'docker-compose.dev.yml')

docker compose @compose --profile eval run --rm eval-runner `
  python -m eval.run_eval `
  --dataset /app/eval/dataset/eval_dataset_docling_v1.jsonl `
  --deterministic_only --retrieval_mode hybrid --n 150
```

输入数据集只读挂载，报告写入 `eval/results/`。正式 A/B 应优先使用
`gold_chunk_ids`；解析器或知识库版本变化后，不应继续把旧报告当作当前基线。

## 完整 Agent 与邻居补齐的手工验收

使用新的 `session_id` 隔离每组主题；组内追问复用同一会话。新的用户消息属于新的用户轮次，
不能用两次用户提问证明“同一用户轮次内跨 RAG 去重”。

| 场景 | 真实素材示例 | 检查点 |
|---|---|---|
| 相邻正文补齐 | SPD 蓝皮书第 8 页美国、日本与中国药品/耗材发展路径 | 确认关键内容来自邻居，而非已经同时进入原始 Top-K |
| 多页引用 | 新型储能行业深度报告第 31—32 页 BOO 与本地化段落 | 原始多页 Chunk 和临时邻居均保留实际 `source_pages` |
| 同轮多次 RAG | 单条用户消息要求分别检索学校 GenAI 采购特征与技术原因 | 实际发生至少两次 RAG 且有重复 ID 时，模型输入只保留一份对应正文 |
| 表格边界 | 储能报告第 31 页图表 23 | 表格可以是 Anchor，但不能靠正文邻居规则跨表连接；12 与 12.5GWh 项目不混同 |
| 历史追问 | SPD“是否从 2013 年才开始” | 既能区分药品/耗材，也能识别历史摘录不足以支撑的逐字引用 |

检查顺序：

1. 在 LangSmith 找到工具之后的实际 LLM 子调用 Input。普通 `call_model` 可直接生成答案，
   不一定存在 `finalize_model`；工具节点 Input 通常只是 query。
2. 区分原始 Anchor 与 `role=neighbor`，检查邻居关系、正文及页码；回答完整本身不能证明扩展生效。
3. 对模型 Input 的 RAG 正文按 `chunk_id` 检查重复；不能只统计 ID 字符串次数，因为引用和索引也会出现 ID。
4. 在 Checkpoint 验证各次原始 Top-K 仍保留、没有邻居正文；如检查 Redis，只有原始 Top-K 中
   自身 score 达门槛的 Chunk 可写入，结果少于 K 是正常情况。保留原始重复命中不等于临时去重失效。
5. 对照 `last_context_diagnostics`、历史摘录和原文，检查当前回答引用是否来自实际可见原文，
   还是仅继承上一轮 AI 转述；L0 不代表证据完整。

当前已知待补齐的边界包括空正文异常输入容错、预算裁剪对去重关联字段的保留，以及历史
证据选择对后续检索的覆盖。低概率预算边界不应仅因普通短对话没有触发就标为已通过。
