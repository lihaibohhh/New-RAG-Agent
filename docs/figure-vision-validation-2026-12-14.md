# 图片视觉增强：实现与验证记录

本轮目标是在个人金融研报Agent项目中，形成可评测的图表语义检索能力。采用可选API增强，保留本地OpenAI兼容视觉服务的接入方式，不引入新的推理框架或模型下载。原始表格预测的长期优化继续限制在固定样本，避免扩展为通用PDF解析器研发。

随后已实现图题、图例单位及来源关联，并完成五张扩展图的真实API验证，详见[后续图文关联验证](figure-context-validation-2026-12-14.md)。下述figure-vision-v1/v2实测保留为当时的历史结果，后续代码提示版本为v4，缓存增加实际输入图像和上下文摘要指纹校验。

## 实现范围

| 位置 | 改动 |
| --- | --- |
| knowledge/ingestion/infrastructure/parsing/figure_vision.py | 顺序、有上限的图块调用，JSON校验、定性摘要、原始正常模型响应与调用用量记录、单图失败回退 |
| knowledge/ingestion/document_processing/contracts.py、storage.py | FigureVision与响应资产引用；原图/OCR独立保留，旧JSON没有vision字段仍可读 |
| knowledge/ingestion/parsing.py、runtime.py | 质检后、分块前注入增强；默认关闭，不绕过来源质检 |
| knowledge/ingestion/document_processing/processing.py、bridge.py | OCR与生成解释分别生成检索单元；解释的每个分片都带模型生成提示及标量溯源元数据 |
| knowledge/ingestion/quality.py | 生成解释标为uncertain；响应或输入图像资产缺失则隔离该块 |
| knowledge/settings.py、.env.example、docs/configuration.md | 建库独立配置、密钥、调用上限、推理模式及使用边界 |
| scripts/docling_validation/check_vision.py | 选择已有证据中的指定图块，输出到新临时目录，比较增强前后文本及真实分词预算 |
| tests/test_figure_vision.py | 假HTTP模型的来源、失败、预算、装饰图过滤与正式解析链路回归 |

只处理未隔离且非目录/页眉页脚、有图像资产的FigureBlock。每篇最多尝试6张，失败也计入，不自动重试。PNG/JPEG/WebP，单图不超过8MiB；发送图片与已有显式关联文本，不发送整篇PDF。当前按原块顺序选择，尚未实现图块价值排序。

成功响应独立保存内容、模型、提示版本、输入资产ID、显式上下文及usage。正常模型输出即使Schema无效也保存为响应资产，并在质量审计figure_vision_responses中记录状态。HTTP错误体、请求头和密钥不保存。超时、截断及格式失败保留原OCR/上下文，warnings记录可控诊断码；没有OCR的图片仍可能没有检索入口。

标识或装饰分类不生成图片检索单元，但原图与模型判断保留。该分类存在误判可能。生成的检索文本不是原始事实，也不是完整表格重建；Agent当前读取文字摘要，并没有在回答时直接查看图片。

## 模型选择

首选API完成可用性和效果基线。当前机器RTX3060 12GB，检查时空闲显存约6GB；不据此保证某一本地模型能以目标精度和吞吐运行。本地路线后续使用同一兼容接口做质量/延迟对照，暂不下载或部署模型。

DeepSeek当前官方文档确认deepseek-flash接受图像和文本，使用Chat Completions的image_url格式；它默认开启高强度思考。短摘要建议显式关闭思考，避免小输出预算被推理耗尽。代码提供provider_default/disabled两种配置，其他服务不支持该扩展时使用provider_default。

- [官方视觉接口](https://api-docs.deepseek.com/guides/vision/)
- [官方思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)
- [官方JSON输出](https://api-docs.deepseek.com/guides/json_mode/)

## 固定真实图块

使用上一轮21页回归包已有的原图资产，源文件指纹及原页映射保存在selection.json。包内页码不是原PDF页码，不应混用。

| 图块 | 原始材料 | 原页 | 包内页 | 验证目的 |
| --- | --- | --- | --- | --- |
| #/pictures/5 | 电子行业周报：AI&半导体：英伟达发布Vera Rubin平台.pdf | 1 | 3 | 两条走势曲线、电子与沪深300图例，检查语义能否超越OCR词串 |
| #/pictures/34 | 房地产行业2026年投资策略：地产筑底分化，核心主线突围.pdf | 9 | 15 | 四联图的单个子图，缺少指标名、单位、完整图例；检查是否承认缺失信息 |

用户授权后调用DeepSeek；未启用正式建库开关，未更新向量库或数据库。实际调用在现有Knowledge容器的/tmp隔离代码目录执行，不替换其运行中的应用代码。

## 已执行真实试验

第一轮两图均未产生可用摘要：一张连接超时，另一张仅能定位为响应校验ValueError。该轮没有保存未通过校验的正常输出，因此无法事后确定第二张的具体失败原因。不能将其直接归因于推理Token耗尽。

第二轮关闭思考、补充可读错误码。第一张返回分类字段不合约定（invalid_kind），第二张产生结构有效的摘要，识别柱线组合并明确缺少单位/指标名/图例，但也输出了基于柱高的近似数值区间以及峰谷月份。结构有效不代表语义合格，该摘要不作为准确数值抽取能力的成功案例。

第二轮实际BGE分词器检查：最大检索单元254Token，低于448Token预算。两张图没有明确的context关联，缺图题/图例的问题不能仅靠语言模型恢复。第一轮最大82Token仅为OCR回退结果。

针对上述问题，第三轮提示升级figure-vision-v2：明确JSON示例，要求摘要只保留定性描述、不估算数据、数值范围和峰谷日期，并保存正常响应的校验记录。两张均通过结构校验，最大检索单元265Token，低于448Token预算。

人工对照原图后的判断如下。此处的结构通过率2/2不能解释为语义完全正确率2/2，也不能推断整个知识库的效果。

| 检查 | 第三轮观察 |
| --- | --- |
| 电子与沪深300图例/颜色 | 正确识别红色电子、蓝色沪深300 |
| 相对走势与波动 | 能表达电子波动更大、后段强于沪深300；这些关系原OCR词串没有表达 |
| 收益口径 | 明确说基准未注明，但摘要仍使用“累计表现”一词；口径仍须核验 |
| 地产子图类型 | 正确识别柱线组合；没有补造其具体业务指标 |
| 缺少上下文 | 明确指出图例、指标名、来源缺失；当前两张图的context均为空 |
| 严格定性约束 | 子图摘要仍复述图中可见日期和刻度；没有完全遵循“不复述数字”的要求 |
| 单位表述 | 子图称横轴单位未标注，实际可见月份标签，表述不够严谨 |

第三轮两个响应记录的用量合计输入891Token、输出338Token、总1229Token。这不是全部试验总用量：共三轮、六次尝试，前两轮失败响应没有完整用量记录。不据此给出精确累计费用。

结论是：可选视觉摘要已能增加定性检索信息，来源和失败边界可审计；它仍可能违反提示或误解细节。当前默认关闭，不能宣称解决图表理解或精准数据抽取。下一处高价值改进是完整保留并关联图题、图例、单位与来源；单纯更换模型无法还原裁图中不存在的业务标签。

## 工程验证与边界

最终相关离线回归204项通过，覆盖图片增强、已有表格修复、Docling适配、文档分块、PDF质检、正式解析组装、目录过滤、配置、架构规则及完整离线API回归。Ruff与编译检查通过。Python3.10语法核对通过，真实图块流程在Python3.10容器运行。测试不调用真实模型，真实图块实验与其分开报告。

编译检查通过new_agent解释器执行，PYTHONPYCACHEPREFIX指向系统临时目录。两次Conda编译命令因自动审批超时未启动，随后直接调用同一new_agent解释器完成检查。真实API执行也曾遇自动审批超时，未创建的进程不计作模型调用；按工具提示重试后完成。最初的敏感材料外发审批拒绝已由用户对具体图块及DeepSeek目的地明确授权解除。

表格结果沿用上一轮：七项合并关系5/7，63项固定数值及位置63/63；Monitor、Notebook的两项原始结构预测仍未解决。本轮图片摘要不修改父表结构，不将视觉描述当作表格单元格。Docling内部修复挂接仍是隔离实验入口，未部署到正式Docling服务。

后续验收应固定少量问题并人工核对：图中系列、定性关系、单位/图例缺失是否正确表达；摘要是否帮助检索到目标图及原页。先完成两例，再加入流程图、装饰图及少量不同模板；只在这一级验证通过后做小批入库。当前没有整体召回率、回答准确率或本地模型质量的结论。

## 复现入口

该脚本读取一个已保存测试文档的证据目录；密钥从指定环境变量获取，不读取.env。输出始终是新建系统临时目录。

```powershell
conda run -n new_agent python -m scripts.docling_validation.check_vision --evidence-root TEST_EVIDENCE_DIRECTORY --figure-ref '#/pictures/5' --figure-ref '#/pictures/34' --key-env INGESTION_VISION_API_KEY --disable-thinking --tokenizer LOCAL_BGE_TOKENIZER_DIRECTORY
```

真实试验临时输出（容器路径，未写入仓库）：/tmp/figure_vision_validation_mr4ys424、/tmp/figure_vision_validation_u8sxd0uj、/tmp/figure_vision_validation_z6khf0_p。第三轮已复制到本机C:\Users\Administrator\AppData\Local\Temp\figure_vision_validation_z6khf0_p，包含report.json、结构化文档、输入图块、模型正常响应与审计。系统临时目录及容器删除后可能丢失。
