# 文档索引

## 长期指南

| 文档 | 用途 |
|---|---|
| [项目首页](../README.md) | 能力、架构概览、快速开始和使用边界 |
| [架构说明](architecture.md) | 模块职责、依赖方向、执行链路、存储和上下文 |
| [配置指南](configuration.md) | 模型、工具预算、持久化、建库与读图配置 |
| [部署指南](deployment.md) | Compose、本地进程、模型缓存、健康检查和 MCP |
| [评测指南](evaluation.md) | 离线回归、真实评测、历史实验摘要与验收方法 |
| [设计取舍](design-decisions.md) | 解析、检索、预算、缓存和协议策略的原因 |
| [建库模块](../knowledge/ingestion/README.md) | 正式解析与修复入口、质量门槛、证据存储 |
| [测试目录说明](../tests/README.md) | 保留的回归范围、执行命令与清理依据 |

## 保留的专项记录

以下记录用于了解特定样本、方法与失败边界。记录中的分数、测试数量、部署状态及临时路径
只属于当时环境，不代表当前代码重新通过验收，也不替代上面的长期指南。

| 主题 | 记录 |
|---|---|
| 当前 Agent 图像输入与研究行为 | [主模型读图](main-model-images-2026-12-18.md)、[研究提示词同题对照](research-prompt-validation-2026-12-18.md) |
| 图片检索与成本准入 | [检索输入接入](image-retrieval-text-integration-2026-12-17.md)、[完整 PDF 验收](visual-admission-fullpdf-validation-2026-12-17.md)、[暂缓图片复核](figure-defer-review-2026-12-17.md)、[v2 筛选验证](figure-rules-v2-validation.md) |
| 按需图片与缓存 | [完整链路验收](deferred-images-final-acceptance-2026-12-16.md) |
| 检索上下文 | [邻接规则](neighbor-context-validation-2026-12-16.md)、[轻量去噪](ingestion-noise-validation-2026-12-16.md)、[图表主题与标题回取](ingestion-context-fix-2026-12-15.md) |
| Docling 稳定性 | [性能对照](docling-performance-2026-12-16.md)、[图片拆分撤回](docling-picture-rollback-2026-12-16.md)、[固定样本解析验收](pdf-parser-stability-2026-12-14.md) |
| 图表读取与建库视觉摘要 | [证据读取闭环](evidence-reading-loop-2026-12-14.md)、[图文关联](figure-context-validation-2026-12-14.md)、[视觉摘要](figure-vision-validation-2026-12-14.md) |

## 维护约定

- 当前行为与可执行命令写入长期指南；专项记录明确日期、样本、基线和限制。
- 已被最终验收替代的阶段日志、依赖已删除实验目录的说明，以及旧部署方式的操作指南已清理。
  历史新旧建库分数保留在[评测摘要](evaluation.md#历史实验摘要)，不将旧分数改写为当前效果。
- 仍被测试或验收脚本使用的夹具和逐题复核数据继续保留；不按文件日期批量删除有效覆盖。
- 调整解析和索引策略不会自动迁移正式库；重建与外部付费验证应另行明确目标和范围。
