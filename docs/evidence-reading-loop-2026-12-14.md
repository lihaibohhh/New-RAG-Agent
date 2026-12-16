# Agent原图与目标表格行读取闭环

本轮把“检索到片段以后继续核验”接入Agent工具链：先定位命中页内图表，再读指定原始行或让独立视觉模型回答当前图像问题。主Agent继续接收文字证据，图片不进入聊天消息或Checkpoint。正式知识库、会话数据库和运行服务未重建或重启。

## 新能力与边界

新增 `read_internal_evidence` 工具并在Runtime注册，与普通RAG工具共享知识检索调用预算、并发限制、重复调用检查及总工具预算。

| action | 输入和结果 |
| --- | --- |
| list | 使用已有检索命中的anchor_chunk_id，列出该命中页内未隔离的图表；返回图题、表头与行标签预览、block_id和质量状态。目录不是正文证据。 |
| table | 从目录选择block_id；用row_query匹配原文数据行标签/年份，或使用0起始右开行范围；返回原始表头、行列坐标、数值和单位，不调用模型计算或猜测数值。 |
| figure | 选择block_id并提供当前query问题，读取原始图块/阅读视图，发给独立配置的视觉模型；返回带来源、输入指纹、模型版本和uncertain标记的文字解释。 |

行筛选只匹配数据行，不匹配列头。例如“一线”在住宅用地表中是列头，应该读“成交面积同比”整行，再按“一线”列取38.58%；SAIDI表的“2024”位于数据行，可直接作为row_query。目录增加了header_preview与row_label_preview，帮助模型区分这两种情况。

筛选结果始终标记为部分表，即使首末行覆盖全表范围，也不会把中间被过滤的行误报为完整表。无匹配返回空，不推断整份报告没有提到。合并行继续按原始行组返回，单个组超预算时保留告警，不截成貌似完整的数据。

不接收任意文件路径、URL或任意页码。目标图表必须属于命中条目的相同文档和已有来源页，排除目录、页眉页脚和excluded块；uncertain块保留提示。既有仅邻接读表的默认范围不扩大，新的page_scope=True是显式页内读取。跨页表格必须完全位于锚点页范围，不自动拼接。

图像通过固定资产目录及SHA256核验，校验实际图片格式、大小≤8MiB、像素≤2400万。目录最多32项，过宽页范围拒绝读取，目录进入State前按工具预算裁剪且不作为内容证据。实际图像只在Knowledge HTTP响应与视觉调用内存中短暂传递，模型结果不包含base64或服务端路径。

## 接入位置

| 位置 | 职责 |
| --- | --- |
| knowledge/contracts.py、services.py | PageEvidence/FigureEvidence公共契约与RagService端口 |
| knowledge/rag/infrastructure/page_evidence.py | 页内目录、来源范围、受控图像资产读取；不导入建库内部类型 |
| knowledge/rag/infrastructure/table_evidence.py | 显式页内读表、数据行关键词筛选、部分表和原始锚点校验 |
| knowledge/rag/runtime.py | 组装读取器并实现公共端口 |
| knowledge/transport.py、client.py、server.py | 统一Codec与带现有鉴权的/api/v1/page-evidence、figure-evidence及扩展table-evidence |
| agent_tools/evidence.py、config.py | 可选视觉适配器、JSON严格校验、错误回退与图表工具 |
| agent_tools/contracts/table_evidence.py | 明示临时证据ID不可查库，继续读取使用原始anchor_chunk_id |
| react_agent/runtime/container.py | 注册工具并映射KNOWLEDGE_RETRIEVAL能力 |
| react_agent/agent/prompts.py、tool_flow/execution.py、context_management/projection.py | 图表核验规则、按锚点/目标/问题/行范围去重、目录预算及视觉来源字段保留 |

没有放宽架构导入规则。在线本地图像与结构化证据只由Knowledge进程打开，Agent工具通过公共HTTP客户端读取。工具故障不会回显供应商响应体、凭据或图像；图像响应Schema错误也隐藏输入值。

## 真实验收记录

复用上一轮8份研报固定材料中的6道题：q04住宅用地、q07 SAIDI、q15电子与沪深300颜色、q17中美负荷颜色、q18镁锭图缺单位、q20住宅竣工双轴。初始检索为上一轮保存的真实Top-3重放，未重新运行embedding/reranker；因此本轮不报告召回率提升。Agent真实执行LangGraph、工具节点、上下文预算与MemorySaver，Knowledge边界通过ASGI HTTP适配器，模型请求实际发送至DeepSeek。

初始预算为4个常规模型轮次、3个工具批次。首次正常运行6题保存为agent_run_v2，没有覆盖或自动重答。两次更早启动在导入路径/预算参数校验阶段失败，未发出模型请求。

| 题 | 首次Agent表现 | 修复后有界验证 |
| --- | --- | --- |
| q04 | 回答38.58%，区分正文38.6%；利用现有瞬态短表补充 | 新页内读取器用“成交面积同比”读出原行，保留“一线”列头与38.58% |
| q07 | 回答662.6分钟/年；随后误把临时表格证据ID当锚点续读，触发连续未命中 | 新读取器按2024读取第11行原值与单位；临时ID误用改为明确参数错误，指导使用anchor_chunk_id |
| q15 | 未选block_id直接看图，随后才列目录，耗尽本次较小批次预算；未回答颜色 | 未选目标先返回目录，不收费读图；v2提示格式下补测成功：红色=电子，蓝色=沪深300，来源聚源 |
| q17 | 选对图并读取，蓝柱=总装机容量、红柱=尖峰负荷、绿线=尖峰负荷率 | 保留首次结果，未重复测试成功题 |
| q18 | 缺量纲结论正确，但附带无关数字转录，把“95，86%”误合成95.86% | 视觉v2限定当前字段并补充OCR参照；单次负例探针明确无法确认量纲，不借旁图单位，并标记标签识读不清 |
| q20 | 选对住宅图且视觉答案含正确轴/单位，但供应商额外输出type字段，被严格Schema拒绝 | 保持严格校验，增加明确三字段示例；补测成功：住宅竣工柱形左轴万㎡、同比线右轴百分比 |

只对q15、q20做一次修复补测，保存为agent_run_v3_followup，预算6个模型轮次、5个工具批次，与首次分开记录。没有把两阶段合并为“六题一次全过”。q18的新结果是单次视觉工具探针，完整新版Agent六题和原20题尚未全量重跑。

首次24次、两题补测10次、缺单位图探针1次，总计35次真实API调用，其中6次含图像；用量124355Token（117856输入、6499输出），低于本轮36次上限。首次数量含被Schema拒绝的正常模型响应。没有通过放宽校验或修改金标抬高指标。

原图字段核验成功仍不等于完整答案无误。补测主Agent回答仍出现无关实现字段、额外复述旧摘要，以及对来源“是否印在图内”的不一致描述。最终提示进一步要求聚焦用户所问字段、保留当前原图核验、减少无关摘要和实现细节；这一最后提示修订只有离线回归，未再增加真实调用。精确数字、复杂图例及模型对原始锚点的选择仍有边界。

## 使用与回退

新增目录/目标行工具默认注册；按问题视觉调用默认关闭，不自动复用其他模型密钥。需要时在部署环境显式配置（`.env.example`已同步）：

```text
FIGURE_READER_ENABLED=true
FIGURE_READER_BASE_URL=https://api.deepseek.com
FIGURE_READER_MODEL=deepseek-flash
FIGURE_READER_API_KEY=<该视觉服务的密钥>
FIGURE_READER_TIMEOUT=60
FIGURE_READER_MAX_TOKENS=1200
FIGURE_READER_THINKING_MODE=disabled
```

本地OpenAI兼容视觉服务可替换地址和模型，使用provider_default避免发送thinking扩展。不支持图像输入的模型不适合该配置。主Agent只消费文字结果，不要求自身具有视觉能力。

回退视觉读取设置FIGURE_READER_ENABLED=false；图表目录和目标行读取仍可用。超时、截断、HTTP错误和Schema错误不自动重试收费视觉请求。调用受共享RAG硬预算和去重约束；工具meta.vision保留用量与输入指纹，主模型汇总计量尚未合并这部分辅助模型用量。

正式使用需要部署新版Knowledge和Agent代码，启用上述可选配置，并让目标材料具备新版结构化文档/图像资产。旧chunk若缺document_id、来源页或资产，返回不可读，不猜原始文件位置。本轮没有编辑真实.env、重启业务服务或批量重建正式知识库。

## 测试、产物与下一步

新增tests/test_page_evidence_loop.py覆盖页范围、坏块、指纹、HTTP鉴权、目标行、部分表、目录预算、严格响应、失败不泄密、工具预算、原始锚点和Checkpoint不保存图片；更新Runtime工具目录及共享预算断言。相关读取/Runtime/HTTP/架构/完整API与Agent边界、证据记忆、邻接及跨页去重回归200项通过，配置回归3项通过，共203项。受影响Python文件Ruff与编译检查通过。

临时产物：C:\Users\Administrator\AppData\Local\Temp\pdf_evidence_loop_c8coe7d_，含独立SQLite、文档/图像资产、冻结6题、两个Agent阶段、正常供应商响应及目标行/负例探针。引用的是摘页包的真实页码（property.pdf第3/4页等），原报告页码和文件名由manifest.json映射，未把摘页页码当原PDF页码。系统临时目录可能清理；实现、脚本与固定题保留在仓库。

下一步应保持范围：部署后用少量指定文档验证实际会话中的检索→目录→读行/读图→引用，并复跑固定题；暂不扩展到任意表格重建、整页视觉替代解析或全库重建。
