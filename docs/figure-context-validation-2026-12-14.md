# 图题、图例单位与图块关联验证

本次将图文关联接入正式PDF对象图，补充图题、图例单位和来源，并保留原始图像、OCR及原文。该步骤不调用模型，不依赖视觉API开关；已有索引不会自动更新。本次未重建知识库、未改.env或运行中服务的应用代码。

## 根因及修改

Docling适配器原来只沿captions/footnotes/父节点等原生引用建立RelatedContext。真实样本中的图题被解析为独立heading，图例为独立body，来源有时被识别为furniture；它们虽然落在同页，却未被关联。裁图主要覆盖绘图区，也可能丢失图例、右轴或混入邻图刻度。

| 文件 | 改动 |
| --- | --- |
| knowledge/ingestion/document_processing/figure_context.py | 原生引用优先、保守同页关联、歧义拒绝、明确来源页脚的受限使用、阅读视图边界 |
| knowledge/ingestion/document_processing/contracts.py、storage.py、__init__.py | FigureContextLink、FigureContextView与向后兼容的保存/读取，关联ID及边界依据校验 |
| knowledge/ingestion/infrastructure/parsing/figure_context.py | 在线程中从指纹校验后的原PDF渲染独立阅读视图，不覆盖原图 |
| knowledge/ingestion/parsing.py、runtime.py | 质检→图文关联→可选视觉增强→分块；图文关联前后检查文档来源身份 |
| knowledge/ingestion/document_processing/processing.py、bridge.py | 图块检索单元保留完整关联文字、关系JSON、来源页及两种图像资产ID；来源页脚仍不独立索引 |
| knowledge/ingestion/infrastructure/parsing/figure_vision.py | 优先读取上下文视图，最终提示v4；缓存同时核对模型、提示版本、输入资产ID、上下文指纹 |
| knowledge/ingestion/quality.py | 版面关联以figure_context_layout标为uncertain，检查阅读视图及模型输入证据的可用性 |
| scripts/docling_validation/check_vision.py | 支持独立来源根目录、补齐上下文和禁用API的离线验证；支持仅选定图块的视图生成 |
| tests/test_figure_context.py | 四联图、歧义、原生优先、跨页拒绝、同排边界、保存回读、正式组装及缓存回归 |

## 关联规则与保留方式

仅对单页、有坐标、非目录/页眉页脚、未隔离且面积不小于页面2%的图块补充版面关系。原生标题和原生已认领文字优先，绝不因为更近而改挂到其他子图。短标题需要位于图上方、同列且距离受限；图例单位需要位于近邻下方，并具有左右轴、同比、单位等文字信号。一般正文、宽幅页标题、其他页文字和歧义候选不自动关联。

每条新关系保留原始文字ID、title/legend_unit/source/note关系和native/layout依据。原文不改写，不从这些关系补造数值或表格结构。版面关联标为待核验。下排图例本身已在OCR中的，继续保留OCR，不为其制造新的原文块。

整页底部明确的唯一来源说明，可被同页图表共享。furniture不会整体恢复索引；仅带明确来源标记、已关联到图片的来源文字能进入该图片上下文。免责声明和页码继续过滤。远处来源仅作文字证据，不因此将整页或其他图表拼入图片。

## 阅读视图与分栏边界

原图资产、原坐标、OCR始终保留。新增context_view记录渲染区域、实际包含的关联文字ID及边界依据文字ID。同排两张宽幅图各有自己的短标题时，用标题中心的中线约束分栏，补入边缘刻度，并去除邻图边缘。相邻标题仅用于几何边界，不加入本图的语义上下文。

有边界依据时，阅读视图至少保留原框85%的面积；没有边界依据时不能裁去原框。这个阈值是几何保护，不代表信息完整率，也不能替代人工验图。未知、歧义或无法安全渲染时保留原图及关联文字，记录失败，不强行拼接。

## 真实样本与离线观察

使用上一轮已固定的21页回归包及SHA256指纹。原页与回归包页码不同；映射保存在原selection.json。

| 图块 | 原文件及原页 | 补齐内容 |
| --- | --- | --- |
| #/pictures/5 | 电子行业周报：AI&半导体：英伟达发布Vera Rubin平台.pdf，第1页 | 一年行业表现；资料来源：聚源；原图内电子/沪深300图例及百分比轴保留 |
| #/pictures/34 | 房地产行业2026年投资策略：地产筑底分化，核心主线突围.pdf，第9页 | 中国房屋新开工面积及同比变化；面积万㎡左轴、同比右轴；补回原图外右侧百分比轴 |
| #/pictures/35 | 同上，第9页 | 中国住宅新开工面积及同比变化；对应住宅面积万㎡左轴、同比右轴 |
| #/pictures/36 | 同上，第9页 | 中国住宅竣工面积及同比变化；保留原有图例；阅读视图去除原框混入的邻图刻度和标题边缘 |
| #/pictures/37 | 同上，第9页 | 中国房屋竣工面积及同比变化；保留原有图例；补回原框外右轴标签 |

四张地产子图均关联“数据来源：国家统计局，西南证券整理”。五张图的标题没有串接，原图资产均保留；新增视图从源PDF渲染，未修改源文件。

先进行了第一版视图人工检查，发现下排两个图框仍有原始边界缺陷，随后补充同排标题分栏，重新生成并检查全部五张最终视图。已确认最终图片包含各自标题、图例、左右轴，右下图不再混入左图刻度。该结论只覆盖此固定样本，不是所有模板的完整性保证。

第一版真实分词器验证最大230Token，后续边界修改未改变关联文本。最终视图及关联证据位于容器/tmp/figure_vision_validation_cv9mhxmv，已复制到本机C:\Users\Administrator\AppData\Local\Temp\figure_vision_validation_cv9mhxmv。包含report.json、文档JSON、原图与阅读视图、原始解析资产。系统临时目录可能清理。

## 验证状态

关联实现完成时相关离线回归213项通过；本轮根据真实API失败增加type替代kind的回归后，最终214项通过，覆盖新关联、视觉增强、表格修复、Docling、分块、PDF质检、配置、架构及完整API回归。Ruff、编译检查通过，关联实现也已核对Python3.10语法。

新增上下文视图的外发最初因材料范围未明确被自动审批拒绝。用户随后明确授权这五张扩展图及关联文字，已完成下述两轮真实API验证。未修改正式知识库、服务配置或已有索引。

## 授权后的真实API验证

两轮均调用DeepSeek的deepseek-flash，关闭思考，每张一次、最多1024输出Token，共10次请求。仅发送前述五张阅读视图及其关联文字。API执行使用容器内已有凭据，不读取.env或输出密钥。

第一轮使用figure-vision-v3，3/5通过结构校验。电子图和房屋新开工图虽然已描述正确指标，却将kind写成type，值分别为chart_object和json_object；这两条响应被拒绝，保留原文/OCR入口及完整失败审计。住宅竣工图还添加了原文未说明的“累计面积”口径。没有放宽解析器去猜测非法字段。

随后将提示收紧为v4：明确只允许kind、summary、uncertainties三个顶层字段，禁止type替代kind，要求保留可读单位/左右轴/来源，禁止添加原文未说明的累计、当月、复权等口径。新增离线回归保证错误字段仍被拒绝，而不是因重试成功就弱化失败边界。

第二轮5/5通过结构校验，生成文本最大389Token，低于448Token上限。按原图、关联原文和模型响应人工检查核心字段：

| 图块 | 核心字段观察 |
| --- | --- |
| 电子行业表现 | 保留标题、电子/沪深300系列、红蓝区分、百分比轴与聚源来源 |
| 房屋新开工 | 明确房屋新开工面积、万㎡左轴、同比百分比右轴；来源采用国家统计局/西南证券关联原文 |
| 住宅新开工 | 正确保留住宅新开工指标，与房屋图区分；面积单位、左右轴及来源保留 |
| 住宅竣工 | 正确保留住宅竣工指标、万㎡及同比右轴；不再添加“累计面积”口径 |
| 房屋竣工 | 正确保留房屋竣工指标、万平方米、同比百分比及来源，与住宅图区分 |

这不是5/5完整语义正确率。模型仍会复述日期/印刷刻度，未完全遵循定性摘要约束；个别不确定项错误地声称单位未在图中印刷或刻度被裁切，而人工视图检查认为对应信息可读。部分定性关系表述也缺少量化核验，不能拿摘要直接作为精确数值或统计关系依据。版面关联与生成解释继续保留uncertain标记，原始证据不被替代。

此前裸子图曾只被描述为“某指标”，缺少单位；本轮已能形成包含具体业务指标和单位的检索入口。该比较同时改变了提示和上下文输入，属于集成验证，不能将效果变化单独归因于上下文关联，也不能推出全库召回率或Agent问答准确率。

用量来自全部10个正常HTTP响应（含首轮2个Schema无效响应）：

| 轮次 | 输入Token | 输出Token | 合计 | 结构通过 |
| --- | ---: | ---: | ---: | ---: |
| v3首轮 | 2700 | 989 | 3689 | 3/5 |
| v4复测 | 3350 | 1051 | 4401 | 5/5 |
| 本次合计 | 6050 | 2040 | 8090 | 不合并为语义准确率 |

Token统计不折算为精确费用，缓存计价等以供应商实际账单为准。前序裸图试验不包含在这10次统计中。

两轮证据分别位于容器/tmp/figure_vision_validation_32u9ccgb和/tmp/figure_vision_validation_3z05odqu，均已复制到本机C:\Users\Administrator\AppData\Local\Temp下同名目录。包含report.json、图像、文档、响应资产和质量审计；第二轮记录提示版本figure-vision-v4与实际输入资产ID。

## 复现

输入证据目录应恰好包含一份测试文档。SOURCE_PDF_ROOT需要包含相对路径一致且指纹匹配的原PDF。结果写入全新的系统临时目录，不写正式索引。

```powershell
conda run -n new_agent python -m scripts.docling_validation.check_vision --evidence-root TEST_EVIDENCE_DIRECTORY --source-root SOURCE_PDF_ROOT --complete-context --skip-vision --figure-ref '#/pictures/5' --figure-ref '#/pictures/34' --figure-ref '#/pictures/35' --figure-ref '#/pictures/36' --figure-ref '#/pictures/37' --tokenizer LOCAL_BGE_TOKENIZER_DIRECTORY
```

获得具体图块外发授权后，去掉--skip-vision，并增加--key-env INGESTION_VISION_API_KEY --disable-thinking，可使用既有DeepSeek兼容接口。CLI密钥来自指定环境变量，不读取.env。

## 当前边界

规则针对当前研报中常见的独立短标题、近邻图例和双栏子图；非常小的图、跨页标题、三栏混排、无坐标文本或无明确信号的外部图例可能保持未关联。关联关系需要受控扩样验收，不能视为通用图表理解。表格结构预测问题不在本次改动中，沿用此前5/7合并关系结果。
