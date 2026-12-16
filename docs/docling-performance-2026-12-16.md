# Docling 短页段性能验证（2026-12-16）

用户要求先暂停正式解析，再验证优化。已停止 `knowledge-service` 和 `docling`；实验使用独立无网络容器、只读源码与模型挂载，所有 PDF 副本、转换结果、证据和裁图写系统临时目录。未清理正式数据，也未恢复全量建库。

## 已验证并落实的改动

转换服务默认关闭 Torch 编译：`DOCLING_INFERENCE_COMPILE_TORCH_MODELS=false`。配置由 `knowledge/settings.py::DoclingConversionSettings.from_env` 读取，经 `knowledge/ingestion/conversion.py::_run_worker` 明确传给隔离子进程；Compose 和 `.env.example` 同步声明默认值。显式设置 `true` 可恢复编译对照。

OCR、TableFormer FAST、标题层级、跨行匹配、列校正及图片拆分失败撤回均继续执行。保持每段 6 页、串行转换和任务结束释放模型；未引入常驻模型池或更换生产依赖。

## 实际样本与耗时

样本为《2025年度生活服务商家趋势报告：生活火热，源于心动》前 12 页，以及《镁行业深度（Ⅲ）：镁合金行业需求弹性或进入加速释放新周期》第 7–12 页。准确文件路径和 PDF 副本记录在临时实验目录。

实验镜像与正式容器一致：`docling-serve-cu128:v1.30.0`，镜像摘要 `sha256:4cd73d079fe6f5e357740c55854b427ed21a93a00dee0b6b6ef3836ed26bee07`；Docling 2.118.0、模型包 3.13.3、RapidOCR 3.9.2、CPU ONNX Runtime 1.28.0、Torch 2.11.0+cu128，RTX 3060 12GB。容器限制 8 CPU、8GiB 内存。

| 样本和分段 | 开启 Torch 编译 | 关闭 Torch 编译 | 耗时减少 |
|---|---:|---:|---:|
| 生活服务 12 页，两个 6 页任务 | 271.0 秒 | 86.4 秒 | 68.1% |
| 同样 12 页，一个 12 页任务 | 219.5 秒 | 65.9 秒 | 70.0% |
| 镁行业 6 页，含 5 张表 | 141.5 秒 | 49.3 秒 | 65.1% |

表中为外层父进程测得的完整任务耗时，包含进程启动与退出。6 页编译对照的首段使用编译缓存已有后的复跑，避免直接把首次冷启动与后续运行比较。最初冷启动的首个 6 页任务另耗时 268.8 秒，未用于该行提速比例。

这是同机顺序执行的单轮样本对照，不是稳定吞吐量或全库工期承诺；桌面及其他业务仍有背景负载。未进一步拆分 Torch 追踪、缓存加载和编译后执行各自占比，能够确认的是整个编译路径在当前短任务模式下明显更慢。

关闭编译后，12 页任务比两个 6 页任务另快约 24%。本次不提高生产分段默认值：更大页段也会扩大失败重试和图片撤回重做的范围，短样本收益不足以覆盖这种取舍。

进程最大 RSS：生活服务 6 页编译复跑约 3,034MiB、关闭编译约 2,957MiB；单个 12 页任务约 3,155/3,161MiB。镁行业约 3,176/2,990MiB。内存并非统一下降；关闭编译后的 Torch 保留显存峰值约 1,210MiB，高于编译路径约 858–934MiB，仍低于本机可用空间。这里的 RSS 不含编译子进程汇总，Torch 显存统计不含 ONNX Runtime 分配，不能作为整卡峰值。

## 内容与建库流程核对

- 生活服务：214 个原生文本项、94 处文本数值和 49 个图片区域均保留；比较时统一空白并保留页码和重复次数。
- 镁行业：249 个原生文本项、359 处文本数值、5 张表的 187 个单元格及行列起止位置全部一致；14 个图片区域保留。
- 图片用同页一对一区域匹配核对，最小 IoU 大于 0.999；少量边界约有 0.1 PDF 点差异，不宣称逐字节一致。
- 真实结果回放到统一 PDF 解析、图文关联、分块和质检流程；生活服务编译开关两侧均生成 107 个单元（65 正文、42 图片），内容、页码、类型完全一致，最大 436 Token，来源链及 49 个图片资产可读取。
- 镁行业两侧均生成 70 个单元（39 正文、17 表格行组、14 图片），内容、页码、类型完全一致，最大 448 Token。两份样本均为 `accepted_with_warnings`，隔离块数为 0；已有待核验块没有因性能优化被改成已确认。

这证明本次性能改动在样本上未造成已识别内容退化，不代表原有 OCR、表格跨度或图片识别已达到完整人工标注准确率。未调用在线视觉模型或真实 LLM，未进行新一轮全库 RAG 命中率评测。

## GPU OCR 对照：本次不切换

正式镜像内 ONNX Runtime 1.28.0 只提供 CPU/Azure Provider，OCR 实际使用 CPU；其他 Torch 模型仍可使用 CUDA。

实验仅在临时目录安装 CUDA 12 对应的 ONNX Runtime GPU 1.26.0，并补装同版 CPU 1.26.0 作对照；没有卸载原来的 1.28.0。CPU 两版在生活服务样本上均产生完全一致的 107 个检索单元，整任务约 66–67 秒。GPU 库版本选择需匹配 CUDA/cuDNN，不能直接安装最新包假定兼容，参见 [ONNX Runtime 官方 CUDA 要求](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。

只安装 GPU 包后，RapidOCR 的实际 Session 仍是 CPU。固定版本的 Docling 传入 `Det/Cls/Rec.use_cuda`，而 RapidOCR 3.9.2 从 `EngineConfig.onnxruntime.use_cuda` 选择后端。在实验脚本中通过 Docling 的 `RapidOcrOptions.rapidocr_params` 入口设置后，检测、方向和识别 Session 才实际包含 CUDA Provider，未改第三方源码。

| 生活服务 12 页，均关闭 Torch 编译 | 完整任务耗时 | 结果 |
|---|---:|---|
| CPU ONNX Runtime 1.26.0 | 66.9 秒 | 107 单元 |
| GPU 同版，默认 EXHAUSTIVE 卷积策略 | 198.1 秒 | 107 单元内容/页码/类型一致 |
| GPU 同版，HEURISTIC 卷积策略 | 达到 180 秒上限，终止 | 未完成，不计质量通过 |

GPU 默认策略下，仅 OCR 三类模型调用合计约 163.5 秒，CPU 对照约 30.7 秒；不把 Provider 列表当作加速成功依据。GPU 慢的具体算子和数据搬运成本未进一步分解。默认 GPU 策略的镁行业重复样本在约 74.6 秒主动停止，转测启发式策略；后者的首份样本超时后未继续跑第二份。这些是有意结束的实验，不是正式建库失败。

因此本轮只合入关闭 Torch 编译的改动，不修改生产 OCR 后端、RapidOCR 参数、镜像或依赖。该结论限定于当前硬件、版本和短页段样本，不排除其他扫描文档或长期复用 Session 的 GPU 收益。

## 工程回归与涉及文件

本次变更位于 `knowledge/settings.py`、`knowledge/server.py`、`knowledge/ingestion/conversion.py`、`docker-compose.yml`、`.env.example`、`tests/test_docling_conversion.py`；配置说明同步至 `docs/configuration.md`、`knowledge/ingestion/README.md` 及本报告。未修改实际 `.env`。

相关解析、修复、架构和完整离线 API 回归 82 项通过；移除迁移后未使用的导入后，配置/架构/API 子集再验证 38 项通过。4 个修改的 Python 文件 Ruff、compileall、Python 3.10 AST 检查通过，Compose 配置静默校验通过。测试使用假依赖，没有调用真实线上服务。

## 产物与复现

本机实验目录：`C:/Users/Administrator/AppData/Local/Temp/docling-perf-20261216`。

`bench.py` 和各 `run_*.py` 记录执行方式；`*-metrics.json` 保存 OCR 真实 Session Provider、调用次数、推理耗时、进程 RSS 和 Torch 显存峰值；外层 `*-suite.json` 记录完整任务耗时。`analysis.json` 保存文本、数值、单元格及图片区域对比；`replay.py`、`pipeline-summary.json` 保存统一建库回放验证。实验依赖安装在临时目录，不更改正式镜像或 Conda 环境。
