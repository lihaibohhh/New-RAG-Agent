# Docling 解析定点验证

验证日期为 2026-12-13。本轮真实调用本地 Docling，检查 PDF 原页到 Docling 原生 JSON 的信息保真。实验没有经过分块、向量检索或 Agent 回答。

## 样本与运行条件

原始文件为 `FinancialResearchReportData/半导体/电子行业周报：AI&半导体：英伟达发布Vera Rubin平台.pdf`。抽取原第 1、3、5、6 页，按此顺序组成四页临时 PDF。原第 1、3、5、6 页均以 Poppler 渲染并目视核对。第 1 页检查混合版面和收益表，第 3 页检查正文，第 5、6 页检查合并单元格表格。

实际运行版本为 docling-serve 1.30.0、docling-slim 2.118.0、docling-core 2.91.0、docling-ibm-models 3.13.3、docling-parse 7.10.0。镜像为项目配置的 `ghcr.io/docling-project/docling-serve-cu128:v1.30.0`。Auto OCR 日志显示选择 RapidOCR/ONNXRuntime。

当前 shell 下 `conda run -n new_agent python --version` 返回 `NoWritableEnvsDirError`。本轮使用已部署 knowledge-service 容器中的 Python/httpx/PyMuPDF 抽页和提交请求，未安装或升级依赖。原先停止的 Docling 容器由本轮启动，实验后已停止。

共同请求参数为 `from_formats=pdf`、`to_formats=json`、`image_export_mode=placeholder`、`force_ocr=false`、`do_pdf_heading_hierarchy=true`、`do_picture_description=false`、`do_chart_extraction=false`、`document_timeout=900`。所有组均调用 `/v1/convert/file/async`，轮询任务状态，再读取 `/v1/result/{task_id}`。具体参数、任务状态、耗时保存在 manifest.json。

## 人工核对基准

表格坐标采用 0 起始、右开区间，表头占第 0 行。

| 原页 | 标签 | 正确行区间 | 跨行数 |
| --- | --- | --- | --- |
| 5 | TV | [1,13) | 12 |
| 5 | 32 英寸 | [1,4) | 3 |
| 5 | 50 英寸 | [4,7) | 3 |
| 5 | 55 英寸 | [7,10) | 3 |
| 5 | 65 英寸 | [10,13) | 3 |
| 6 | Monitor | [1,6) | 5 |
| 6 | Notebook | [6,10) | 4 |

合并关系通过要求标签仅对应一个单元格，且起止行均正确。检查原第 1 页收益表的 6 个数值、原第 5 页表的 36 个数值、原第 6 页表的 27 个数值，共 69 项，同时核对其行列起始坐标。仅规范化空白及全角括号，保留原文的负数括号写法。正文检查原第 3 页的五项披露字符串 `20万亿韩元`、`208.2%`、`64.3%`、`22.7%`、`93万亿韩元` 是否保留。这些是有限的人工基准，不能视为全文准确率。

## 实际结果

| 组别 | table_mode | table_cell_matching | do_ocr | 合并关系正确 | 指定数值及坐标正确 | 正文披露字符串保留 | 四页请求耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 当前配置 | fast | 默认 true | true | 4/7 | 69/69 | 5/5 | 121.30 秒 |
| accurate | accurate | 默认 true | true | 1/7 | 69/69 | 5/5 | 18.21 秒 |
| fast 重复 | fast | 显式 true | true | 4/7 | 69/69 | 5/5 | 16.25 秒 |
| fast 关闭匹配 | fast | false | true | 3/7 | 69/69 | 5/5 | 16.19 秒 |
| accurate 关闭匹配 | accurate | false | true | 1/7 | 69/69 | 5/5 | 16.31 秒 |
| fast 关闭 OCR | fast | true | false | 4/7 | 69/69 | 5/5 | 6.11 秒 |

六组任务均返回 success。首轮包含冷启动/首次计算开销，不能据此认定 accurate 比 fast 快。重复 fast 在七项合并关系上结果一致。

### 表格结构

fast 将 TV 错记为 [6,7)，Monitor 错记为 [1,5)，Notebook 错记为 [5,10)。因此即使数值全部保留，按 Application 列程序化展开表格时也会出现错误归属。

accurate 将 TV 错记为 [7,8)，并把原本在 fast 下正确的四组尺寸标签均变为单行单元格，例如 32 英寸从 [1,4) 变成 [2,3)。Monitor 变为 [1,3)，Notebook 的 [6,10) 正确。关闭 cell matching 未完整恢复这些关系，accurate 下 Monitor 还出现两个同名单元格。

69 个数值的字面值和起始坐标均通过有限基准，包括括号负数。这没有证明数值与产品类别的关系正确。原表自身的数值不一致也按原文保留，例如第 5 页 65 英寸 High 行的 169.0、171.0 和 1.0；实验没有用算术推断改写原文。

### 图片区域和内容归属

六组均输出同一封面右栏图框。BOTTOMLEFT 坐标为 l=372.3304、t=650.3518、r=562.0031、b=358.0074。它同时覆盖首选股票栏、折线图、收益表和分析师文字。图块 children 中包含相对收益、绝对收益、分析师等相邻内容，说明宽泛分区及内容归属已经存在于 Docling 原生结果中。

切换 table_mode 或 cell matching 均未改变这个图框。关闭 OCR 后图框仍相同，相邻内容仍在，但“电子、沪深300”等图例和坐标轴文字不再作为该图块 children 输出。因而关闭 OCR 未修复边界，还减少了图中的文字信息。

## 本轮结论

本样本最明确的缺陷是版面区域过宽、跨行单元格关系错误。直接将 table_mode 改成 accurate 在本样本上出现退步。关闭 cell matching 或 OCR 均未修复核心缺陷。

基于这些结果，后续优先验证版面模型/分区配置，以及针对合并表格的其他结构识别路径，并沿用原页人工标注检验其效果。采用新配置应同时检查正确页面是否退步。需要向更多报告、版式和扫描页扩样后，才能决定正式建库配置。

## 原始结果与限制

本机证据目录为 `C:\Users\ADMINI~1\AppData\Local\Temp\docling_validation_u_mtzvml`，包含 sample.pdf、六份原生 JSON、manifest.json、openapi.json 和 audit.json。audit.json 保存逐项预期、实际行区间、数值失败清单及各原生结果 SHA-256。该目录属于系统临时目录，可能被系统清理。

本轮共六次四页转换，累计 24 页次，独立原页只有四页，来自同一份报告。未覆盖扫描 PDF、跨页续表、其他券商模板或视觉模型的语义读图。没有给出全库准确率。没有重建知识库或修改正式解析配置，未调用外部付费模型。
