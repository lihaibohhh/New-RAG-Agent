# Docling 修复原型与完整解析链路验证

本轮实现并验证跨行格补充匹配、图片父子候选筛选及长跨度表格分块兼容。真实模型转换采用隔离脚本，正式解析模块接收可选的修复审计并保留关系待核验状态。

## 改动位置

| 文件 | 作用 |
| --- | --- |
| scripts/docling_validation/repairs.py | 唯一未匹配跨行格的几何对齐，以及有独立子图或表格冲突证据时的父候选筛选 |
| scripts/docling_validation/run_conversion.py | 固定 Docling 版本的临时进程集成、阶段保存、默认与修复组转换、审计引用关联 |
| scripts/docling_validation/check_results.py | 将真实模型响应重放至正式 DoclingServiceAdapter、DocumentParsingService、质检与分块，检查来源链、预算和固定案例 |
| knowledge/ingestion/infrastructure/parsing/docling_document.py | 校验可选 repair_audit 协议，保留原生资产，将修复标记关联到对应表格 |
| knowledge/ingestion/quality.py | 将 table_alignment_repaired 作为块级关系待核验原因，传递到检索材料 |
| knowledge/ingestion/document_processing/processing.py | 超预算跨行组按原始跨度生成数据行视图，保留完整父表及原始单元格 |
| tests/test_docling_repairs.py | 歧义拒绝、证据保全、幂等、多子图及子图引用解析回归 |
| tests/test_docling_pdf_parser.py | 修复审计协议拒绝路径及质量状态到 chunk 的传递 |
| tests/test_document_processing.py | 长跨度行入口完整性及稀疏大跨度保护 |
| tests/fixtures/docling_repairs_cases.json | 固定原文件、原页、七项跨度、63 个数值和两个图片专项目标 |
| README.md | 说明实验入口和可选审计协议 |

## 设计与执行边界

匹配规则使用已经预测出的跨度，结合初始匹配成功的其他数据行建立位置参照。仅当文字、跨行格互相对应且候选唯一、行参照充分、覆盖合理时补充匹配。多个候选、多个文字争用一个格、缺少行参照或异常跨度均放弃修复。算法保存原始单元格、对齐后单元格、文字身份和所用行参照。

图片规则保持 Docling 默认重叠组选择参数。只有父框包含置信度更高的独立子图，或同时覆盖独立表格等冲突证据时，才在重叠处理前移除该父候选。多个独立子图分别保留，父候选及几何信息进入审计。审计包含原始子候选和最终 selected_child_refs，可从原 PDF 回查整体区域。该策略仍是原型，当前阈值和几何条件只经过本轮样本验证。

真实转换脚本仅在 docling-slim 2.118.0、docling-ibm-models 3.13.3 组合下启用内部接口挂接。所有挂接在临时进程中生效，并在退出上下文时恢复。导出保留初始文字匹配、原始及处理后布局、表格输出结构。首次真实转换后增加的子图引用导出，由同一引用关联函数对保存的阶段结果复核，原生文档内容保持逐项相同。

可选 repair_audit 协议使用 version=1，表格记录包含 table_ref、page、非空 changes。未知引用、错误页码及非法版本拒绝适配。完整审计随原生响应保存到资产中。修复表格始终携带 table_alignment_repaired 警告和 uncertain 状态，供模型和调用方识别推导关系。

## 固定输入与真实转换

输入为 21 页临时回归包，前两页取自 Vera Rubin 周报原第 5、6 页，第三页取自其封面，随后加入前轮五份材料的 18 页。各页原始文件、原页和 SHA-256 保存在 selection.json。两组真实转换共 42 页次。

默认组和修复组均完整成功。耗时分别约 183.75 和 92.70 秒，首次计算开销不同，不据此做性能排名。没有调用外部付费模型。

真实转换完成后，将导出响应通过 httpx.MockTransport 重放至现有异步任务协议适配器，再执行正式 DocumentParsingService、结构适配、分级质检、DocumentProcessor 和 ParseResult 桥接。HTTP 阶段使用真实响应回放，实验没有部署新的 Docling HTTP 服务，也没有执行向量写入。

## 结果

| 检查 | 默认转换 | 修复转换 |
| --- | --- | --- |
| 七项合并关系 | 4/7 | 5/7 |
| TV 跨度 | 错误的 [6,7) | 正确的 [1,13) |
| 63 个指定数值及位置 | 63/63 | 63/63 |
| 封面绘图区覆盖 | 有覆盖，同时吞入收益表 | 绘图区覆盖约 99.0%，收益表交叉覆盖为 0 |
| 地产四联图 | 下排两图共用一个大框 | 四个绘图区均有覆盖，约 99.4%～99.7% |
| 原始父表、源 PDF 和资产引用 | 通过 | 通过，含修复审计与父子候选引用 |

图片专项的“覆盖”是人工绘图区标注与候选框的几何检查，标准为至少 85% 覆盖。它没有度量完整图表语义或所有边缘文字。图题、来源和部分边缘刻度可能位于绘图区框外，完整上下文关联仍需逐图验收。

修复后少量原来重复出现在图片 children 中的收益表文字退出 texts 集合，这些内容均仍在对应父表单元格中。来源说明文字集合保留。图题及来源的语义关联正确率尚未完整标注。

### 长跨度的下游兼容

完整链路发现，恢复 TV 的 12 行跨度后，旧分块逻辑会把相关数据行合成大组，超限后失去行入口。

新逻辑在跨行组超限且存在真实单行数据参照时，按原始跨度将共享单元格投影到各数据行，再按预算组合检索视图。父表单元格保持原始坐标及跨度。没有真实单行参照的稀疏超大跨度保持原有超限诊断，避免展开大量空行。

最终两组均覆盖第一张表的全部 12 个数据行、第二张表的全部 9 个数据行。共享类别值按已有跨度重复展示，完整父表和来源引用可回查。修复表格的关系待核验提示进入检索单元。

## 分词器与预算

先以字符计数完成确定性结构回归，随后用本地缓存的 BAAI/bge-small-zh-v1.5 分词器、448 Token 上限复核。计数调用正式 TokenizerTokenCounter，包括特殊 Token，关闭外网访问并复用已有缓存。

真实分词器复核生成默认组 201 个 chunk、修复组 205 个 chunk。两组均通过每个 chunk 的 448 Token 硬上限、全部数据行入口、63 项数值、两个图片专项，以及来源与审计引用检查。integration_tokenizer.json 保存预算最大值和全部明细。字符计数结果分别为 219 和 228 个 chunk，计数口径不同，不用于估算生产召回率。

## 离线测试和工程检查

- 最终解析、修复、质检、分块及架构回归 96 项通过。
- 完整离线 API 回归 17 项通过。
- 所有受影响 Python 文件的 Ruff 检查通过，编译检查通过。
- 实际模型导出后的引用解析和完整解析链路验收通过。
- 新增 Python 代码按 Python 3.10 语法核对，并在 Python 3.10 容器及 new_agent 的 Python 3.11 环境中执行相关链路。

new_agent 初始缺少项目及开发依赖，已按 pyproject.toml 安装。环境包目录报告不可写，pip 自动安装到了当前用户的 Python311 包目录。验证始终使用 new_agent 解释器，并使用与安装一致的权限上下文。依赖安装首次长时间无进展后，设置下载超时并使用同一解释器重试成功。Conda 并行启动曾发生临时文件冲突，后续检查改为串行并全部通过。依赖声明文件未修改。

## 复核入口与证据

隔离 Docling 容器中运行以下命令，input.pdf 为待验收的固定页包，output-dir 使用新的临时目录。

```powershell
python -m scripts.docling_validation.run_conversion --input-pdf input.pdf --output-dir run_results --modes baseline both
```

项目环境中检查导出，tokenizer-path 指向已有的本地 BGE 分词器快照目录。

```powershell
conda run -n new_agent python -m scripts.docling_validation.check_results --input-pdf input.pdf --run-dir run_results --tokenizer-path LOCAL_TOKENIZER_DIRECTORY
```

默认验收用例对应本轮 21 页输入顺序，其他输入需要通过 --cases 提供相应标注。图表来源及原页已经写入固定用例文件。

本轮证据目录为 `C:\Users\ADMINI~1\AppData\Local\Temp\docling_repairs_full_rtft7yki`，包含输入页包、selection.json、默认和修复组的 payload.json、阶段结果、修复审计、字符与真实分词器的完整链路报告，以及 comparison_page3.png、comparison_page15.png 两张放大对照。系统临时目录可能被清理。

## 当前限制

Monitor、Notebook 的原始分组预测错误仍在，七项结构指标中的两项尚未修复。当前输入来自有限模板，扫描页、跨页续表和更多复合图仍需扩样。图表内容的视觉语义理解、精确数据抽取和 Agent 端读图未包含在本轮验收中。

修复入口仍由隔离脚本显式启用。正式建库可消费带审计的结果及新的长跨度行视图，正式 Docling 服务镜像尚未部署本实验修复。生产知识库未重建。本轮启动的 Docling 容器已停止。
