# 测试与评测指南

项目区分离线回归、真实知识库的检索指标评测、检索后回答生成/RAGAS，以及完整 Agent
多轮对话验收。这些测试覆盖的链路不同，不能互相替代。

简化初版最新结果见[最终验收](ingestion-final-acceptance-2026-12-07.md)：11份报告、14份页包、18页，新增5份报告；主轮26题旧21/26、新索引及短表扩展均25/26，另有预先冻结的重复验证，共102次真实模型调用。常规题单列为旧21/25→新24/25，多级表头压力题0/1→1/1。371项离线回归通过。此次支持按简化范围收尾，不保证完整金融语义，正式库未重建；下文首轮分数属于历史记录。

2026-12-07已完成一次新旧建库隔离对照，详见[真实效果评估](ingestion-evaluation-2026-12-07.md)。
9份页包13页、真实向量/BM25/精排及60次真实模型调用：索引限长与目录隔离改善，但评级题5/8→5/8，其他报告数值题9/11→6/11。
该轮暴露整篇拒绝损失、错页召回、单位关联与高成本补表问题，尚不支持新链路全量替换；事后字段—值诊断须与正式检索分数分开。
后续用户将本阶段收敛为框架与完整短表自动补充：每张含来源≤1200字符、每次结果最多2张，长表跳过。指定文档/页码访问与复杂语义关联留待后续升级，本阶段不再扩展其效果评测或作为框架验收阻塞；历史结果仍保留。

旧PDF链路清理另行验证：迁移阶段210项通过；清理后专项294项通过，完整tests为675通过、3项已有MCP兼容入口失败。
具体范围、工具环境故障与未部署状态见[处理包的旧链路退役记录](../knowledge/ingestion/document_processing/README.md#旧链路退役)，不覆盖此前真实模型评测分数。

## 离线回归

优先运行与改动相关的最小测试：

```powershell
conda run -n new_agent python -m pytest tests/api/test_stream.py -q
conda run -n new_agent python -m pytest tests/test_skills.py -q
```

完整 API 回归：

```powershell
conda run -n new_agent python -m pytest tests/api -q
```

API 测试使用 FakeAgent 和 fakeredis，不访问真实 LLM、Redis、PostgreSQL 或外网。
Streamlit 入口位于 `scripts/streamlit_app.py`，不属于 pytest 测试集。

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
`KNOWLEDGE_SERVICE_EVALUATION_API_ENABLED=true`（开发 Compose 已显式开启）：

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

## 2026-12-02 本地抽查记录（非性能基线）

- 上述组合离线回归通过 105 项；不是全仓测试或真实服务压测。
- SPD 追问保存的真实 Input 为 12 条消息、5 个 L0 历史轮次，本轮没有工具调用；
  Provider 输入 18,326 Token，本地估算 39,530，耗时约 14.7 秒，未触发 L1–L3。
- SPD 上一轮两次检索共返回 5 个唯一原始 Chunk，但历史摘录只保留前三条，其中含目录，
  第 29 页两条正文未进入下一轮结构化证据。原始工具消息仍在数据库；这是记忆选择限制，
  不是数据库丢失或 Token 预算裁剪。
- 储能对话中出现过一次 150 秒工具超时，后续检索恢复完成。服务端当时缺少阶段 INFO 日志，
  无法精确归因超时阶段；成功调用的 `meta.timings` 显示 CPU 重排占主要耗时。
- 对话中能观察到来源冲突识别，也存在过度推断、历史引用与原文边界混淆、回答过长等问题。
  这些观察不构成事实正确率、召回率或 P95 性能承诺。

原有建库耗时对比缺少可复现的硬件、语料版本和运行配置记录，不作为当前性能基线。
新的基线应记录代码版本、语料快照、设备/线程、模型版本、候选数、批次大小、缓存命中状态、
并发度与冷/热启动条件，并分别报告建库阶段耗时和在线查询 P50/P95。
