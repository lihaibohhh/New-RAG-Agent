# 测试

`test_*.py`、`api/` 和 `architecture/` 是离线回归，使用假密钥、mock/fake 与临时目录。
`manual/` 收纳需显式执行的验收脚本；部分依赖真实 Knowledge、Docling、模型或私有材料，可能产生费用。
`fixtures/` 保留被回归和验收消费的固定数据。

## 离线验证

在项目根目录使用 Conda 环境 `new_agent`：

```powershell
conda run -n new_agent python -m pip install -e . --group dev
conda run -n new_agent python -m pytest tests/architecture -q
conda run -n new_agent python -m pytest tests/api -q
conda run -n new_agent python -m pytest tests -q
```

先运行受影响模块，再执行离线 API 回归。Streamlit 和手工验收不是 pytest 入口。

## 手工验收

统一使用模块命令，避免直接运行嵌套文件导致项目导入失败：

```powershell
conda run -n new_agent python -m tests.manual.docling_validation.run_conversion --help
conda run -n new_agent python -m tests.manual.accept_v002_retrieval --help
conda run -n new_agent python -m tests.manual.compare_research_prompts --help
```

`docling_validation/` 验证解析、修复与证据读取；`accept_*.py` 验证图片、缓存和检索闭环；
`probe_*.py` 做指定输入的对照。调用前检查参数、临时目录及外部依赖，普通离线回归不执行这些脚本。
真实评测方法见[评测指南](../docs/evaluation.md)。
