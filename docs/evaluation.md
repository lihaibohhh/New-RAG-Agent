# 测试与评测指南

项目区分离线回归、真实知识库的检索指标评测、检索后回答生成/RAGAS，以及完整 Agent
多轮对话验收。这些测试覆盖的链路不同，不能互相替代。

离线测试范围见[测试目录](../tests/README.md)，建库细节见[模块说明](../knowledge/ingestion/README.md)。
真实评测需记录代码版本、语料快照、设备与模型、缓存状态及并发度，分别报告质量与 P50/P95 延迟。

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
Streamlit 入口位于 `entrypoints/streamlit_app.py`，不属于 pytest 测试集。

## 提示词与研究 Skill 同题对照

`tests/manual/compare_research_prompts.py` 使用真实 Knowledge HTTP 与已配置模型，
对基线和当前提示词执行同题比较。使用内存会话，不执行文件生成或联网搜索。

先将基线 `react_agent/agent/prompts.py` 和行业研究 `SKILL.md` 复制到新的系统临时目录，
命名为 `baseline_prompts.py`、`baseline_skill.md`，再修改候选版本并执行：

```powershell
conda run -n new_agent python -m tests.manual.compare_research_prompts `
  --baseline-dir "$baselineDir" --output "$baselineDir/results.json" `
  --repeats 3 --max-calls 120 --allow-paid
```

输出路径必须尚不存在。脚本保存回答、证据、用量及配置快照；Provider 内部重试可能额外发送请求。
结果需人工核验来源、数值与额外推断，Token 下降不代表质量提高，预热后的延迟不代表冷启动性能。
其他解析与图片验收通过 `python -m tests.manual.<模块> --help` 查看所需材料和参数。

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

## 完整 Agent 手工验收

每组主题使用新会话，组内追问复用会话。检查工具返回、模型实际输入和 Checkpoint，重点确认：

- 引用的来源与页码可回查，回答只依赖实际可见证据。
- 指定文档和页码范围没有被静默扩大。
- 表格、原图与正文读取分别遵守证据边界。
- 同一用户轮次内重复 RAG 正文在模型输入中去重，原始工具结果仍保留。
- 邻居正文只临时补充，不写回缓存或历史；预算裁剪后仍能识别缺失证据。

离线回归不能证明真实模型忠实度或生产延迟达标；未触发的异常边界不能记录为已经修复。
