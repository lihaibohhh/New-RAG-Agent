# 工程指南

| 文档 | 内容 |
|---|---|
| [架构](architecture.md) | 模块职责、服务边界、检索与上下文链路 |
| [配置](configuration.md) | 模型、预算、持久化、建库与证据读取 |
| [部署](deployment.md) | Compose、本地启动、健康检查和 MCP 接入 |
| [测试与评测](evaluation.md) | 离线回归、手工验收、数据集与 RAGAS |
| [设计取舍](design-decisions.md) | 关键方案的原因、代价和限制 |

应用入口统一在 `entrypoints/`，手工验收在 `tests/manual/`；命令均从项目根目录执行。
建库细节见[模块说明](../knowledge/ingestion/README.md)，测试范围见[测试目录](../tests/README.md)。

文档只维护当前行为、使用方法和必要限制。一次性实验结果、运行日志与阶段过程不新增独立文档；
测试产物写入临时目录或显式指定的结果目录。历史记录可从 Git 查询。
