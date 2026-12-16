# Docling 图片拆分失败后的有界撤回（2026-12-16）

本次按“成功保留拆分、失败撤回并采用原生图块”收敛，没有删除已有拆图能力。
回退仅处理明确的图片子候选关联失败；表格修复、质量检查、来源校验和严格建库策略不变。

## 触发原因与恢复边界

《2026年2月飞瓜抖音电商营销月报》原PDF第7–12页的转换中，第12页的子候选15、17没有作为最终独立图片导出。
旧规则在 `_attach_picture_refs` 抛出普通 `RuntimeError`，重试相同页段仍失败，最终导致整批严格建库停止。
同页最后导出了覆盖两个子候选的组合图，问题是早期候选与最终对象不再一一对应。

现在每次转换任务执行以下流程：

1. 正常执行图片父子候选处理、跨行匹配和列校正。
2. 子候选匹配数为0或多于1时，抛出专用 `PictureAssociationError`，保留页码、候选ID及匹配数量。
3. 放弃本次中间文档和修复审计，从同一个原PDF页段重新转换一次；第二次不挂接自定义图片候选筛选，仍执行表格修复。
4. 仅在第二次Docling完整成功且表格审计有效后返回。最终图片采用第二次原生输出，不拼接两次图片结果，也不编造不存在的子图引用。

模型异常、超时、表格审计失败、转换不完整及回退再次失败不会变成成功，不会触发无限循环。
这是同一转换任务内部的一次恢复；服务原有的页段提交重试仍是另一层有界重试。
HTTP任务父进程的总超时继续覆盖两次转换。恢复可能增加该页段耗时，不影响正常成功页段的单次转换路径。

原生图片识别本身仍可能不理想，因此“采用原生图块”不等于保证每个原始图组都完整。
原始PDF仍是追溯依据，恢复结果继续经过统一质量门槛。

## 代码与审计

| 文件 | 作用 |
|---|---|
| `knowledge/ingestion/infrastructure/parsing/docling_converter.py` | 专用图片关联异常、可关闭的拆图挂接、共享的一次回退流程 |
| `knowledge/ingestion/infrastructure/parsing/docling_worker.py` | 生产转换子进程使用共享流程，仅保存最终成功结果 |
| `knowledge/ingestion/infrastructure/parsing/docling_document.py` | 保留回退审计并输出 `docling_picture_split_reverted` 诊断 |
| `scripts/docling_validation/run_conversion.py` | 验证入口复用同一流程，阶段快照区分两次转换 |
| `tests/test_docling_picture_rollback.py` | 成功拆分、缺失/歧义、原文件重做、表格保留、非图片失败及次数限制 |
| `tests/fixtures/docling_picture_rollback.json` | 本次真实失败页的坐标、候选和恢复后图块；不包含原PDF或模型权重 |

`repair_audit.version=1` 保持兼容，`policy=conservative-v3-picture-rollback`。

- 正常拆分：`picture_strategy=verified_split`，`pictures` 保存已确认的 `selected_child_refs`。
- 不涉及拆分：`picture_strategy=docling_native`。
- 成功撤回：`picture_strategy=docling_native_fallback`，最终 `pictures=[]`；`picture_fallback` 保存触发页、候选、匹配数和失败尝试的候选依据。回退原因不伪装成最终图片引用。
- 最终表格审计仅来自最终转换；首次失败尝试不污染最终单元格或变更记录。
- 显式导出的诊断阶段增加 `conversion_attempt`、`picture_split_enabled`，避免把两次布局混为一次。

没有新增配置开关、依赖或第二个转换服务。

## 验证

### 真实失败页段

使用实际失败任务保留的6页输入，在现有Docling容器的新隔离进程运行正式 `docling_worker.convert`。
仅在容器系统临时目录写结果，不提交正式建库请求，不调用收费模型API。

| 指标 | 结果 |
|---|---|
| 输入 | 原报告第7–12页，6页 |
| 首次尝试 | 复现 `page=6 child=15 matches=0`，对应原报告第12页 |
| 恢复 | 一次原生图块重转换成功 |
| 两次转换合计耗时 | 239.33秒 |
| 最终原生图片数 | 43 |
| 最终表格数 | 0；本页段不能用于证明表格修复的实际收益 |
| 两个失败子候选的区域覆盖 | 均为100%，由最终 `#/pictures/41` 覆盖 |
| 输入SHA256 | `1fb5533e71a9bd0c5fdf335540bab0ea6e2270c9eb985b7f4cc2f8ad1523ea8f`，前后不变 |

随后将真实输出通过记录式HTTP响应回放到正式PDF路由、统一质检、图文关联和448 Token分块，视觉增强关闭。
使用本机已缓存的BGE Tokenizer，没有重新向量化：

- 生成115个Chunk：正文71个、图片Chunk 44个；图片Chunk数不等于独立图片数。
- 最长446 Token；质量状态 `accepted_with_warnings`。
- 隔离块0个、待核验块37个；没有放宽质量规则。
- 恢复后的组合图有实际裁图资产，未隔离且已生成检索入口。
- 验证了源PDF指纹、页码、原始Block引用、审计及回退诊断；本次6页测试PDF中的页码1–6对应原报告7–12页。
- 目视检查恢复组合裁图，左右图形区域和图例仍可见；这不是视觉模型回答质量测试。

本机临时目录：`C:\Users\Administrator\AppData\Local\Temp\picture-rollback-validation-20261216`。
`conversion-summary.json`、`pipeline-summary.json` 保存转换及统一解析结果；`replay.py` 复用真实输出检查正式解析路径。
容器临时目录：`/tmp/docling_picture_rollback_z5wqc_cc`。

### 离线回归与静态检查

最终相关回归 **198项通过（26.36秒）**，覆盖图片撤回、原有图片/表格修复、Docling HTTP与任务边界、PDF解析、结构化建库、图文关联、邻接、架构及全部离线API。
成功拆分仍保留子图，缺失和歧义均可触发撤回；专门验证了回退不关闭表格列校正，不吞模型异常、超时、表格审计失败和不完整转换。
冻结的真实第12页案例验证失败坐标及两个子区域恢复覆盖。

修改的6个Python文件通过Ruff、语法编译及Python3.10语法检查。

## 使用与剩余范围

源码已绑定到容器，新转换子进程会读取新代码，本次没有依赖变化，不需要重建镜像。
本次没有重新启动310份正式建库，没有修改既有索引、哈希清单或正式证据目录。
此前前三份的599个Chunk尚未达到1000个的写入批次，中断时未写入；本次没有改变批次持久化或解析缓存策略，重发建库可能重新解析这些文件。

验证仅覆盖本次失败页段及相关回归，没有重新跑完整月报、全库或RAG问答评测，不能保证其余文件不会遇到其他解析或质量问题。
