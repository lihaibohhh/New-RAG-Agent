# 测试目录

本目录保留当前实现的离线回归。测试采用假密钥、mock/fake 和临时目录，普通回归不依赖
真实 LLM、Redis、PostgreSQL 或私有语料。Streamlit 和真实模型评测不是 pytest 入口。

## 执行

在项目根目录使用 Conda 环境 `new_agent`，首次安装按 `pyproject.toml` 准备依赖：

```powershell
conda run -n new_agent python -m pip install -e . --group dev
conda run -n new_agent python -m pytest tests/architecture -q
conda run -n new_agent python -m pytest tests/api -q
conda run -n new_agent python -m pytest tests -q
```

先运行受影响模块的最小测试，再执行离线 API 回归；全量测试用于更广的变更或收集检查。
真实知识库、模型与 RAGAS 验证按[评测指南](../docs/evaluation.md)另行执行。

## 覆盖范围

| 范围 | 主要入口 |
|---|---|
| Agent API 回归 | `api/test_usage.py`：用量、最终回答提交、预算／步骤错误协议及流式取消；客户端行为见 `test_agent_api_client.py` |
| 架构依赖方向 | `architecture/`、`test_*boundaries.py`、`test_runtime_composition.py` |
| Agent 与上下文 | `test_agent_*.py`、`test_context_management.py`、`test_turn_memory_workflow.py`、`test_skills.py` |
| 来源、邻接与证据 | `test_chunk_lookup_and_neighbors.py`、`test_multipage_and_cross_rag.py`、`test_neighbor_context_quality.py`、`test_*evidence*.py`、`test_main_model_images.py` |
| 解析与质量 | `test_local_pdf_parser.py`、`test_docling_*.py`、`test_document_processing.py`、`test_structured_*.py`、`test_pdf_quality_gate.py`、`test_figure_*.py`、`test_table_*.py` |
| 存储与检索 | `test_chunk_store_lifecycle.py`、`test_vector_chunk_storage.py`、`test_bm25_retriever.py`、`test_rag_*.py`、`test_semantic_cache_*.py`、`test_reranker_micro_batch.py` |
| 评测与验收脚本 | `test_eval_*.py`、`test_pdf_stability_grading.py`、`test_v002_acceptance_helpers.py` |

`fixtures/` 中的图表标注与冻结问题仍被生产规则回归和 `scripts/docling_validation/` 等
显式验收脚本使用。脚本辅助函数的回归仍有价值，不能因名称带 probe、stability 或旧样本编号就删除。

## 本次清理依据

- 删除 7 个仅依赖已不存在的 `experiments.pdf_ingestion` 的文件：
  `test_pdf_backend_compare.py`、`test_pdf_blind_probe.py`、`test_pdf_holdout.py`、
  `test_pdf_ingestion_deep_probe.py`、`test_pdf_ingestion_probe.py`、
  `test_pdf_semantic_probe.py`、`test_pdf_targeted_probe.py`。
  它们在导入阶段即失败，验证对象是已移除实验代码。
- 删除 `test_two.py`：仅定义静态问答列表，没有测试函数，也没有仓库内消费方。
- 保留当前解析器、质量准入、来源追溯、协议、安全与存储回归，以及仍在使用的验收夹具。
  没有通过跳过有效用例或放宽断言来消除失败。
