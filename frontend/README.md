# Research Agent Web

面向项目演示的轻量 React + TypeScript + Vite 前端。页面只负责交互和展示，Agent、会话持久化、鉴权、限流与用量统计均由 FastAPI 服务负责。

## 本地开发

先启动 `agent-api`，再运行：

```powershell
cd frontend
pnpm install
pnpm dev
```

打开 `http://127.0.0.1:5173`。Vite 会把 `/api/*` 代理到 `http://127.0.0.1:8010`。

## Docker

从仓库根目录运行：

```powershell
docker compose up -d --build agent-web
```

打开 `http://127.0.0.1:3000`。Nginx 提供静态页面，并将 `/api/*` 转发给 `agent-api:8010`。

## 请求链路

```text
React UI
  -> frontend/src/api/agentClient.ts
  -> POST /api/v1/chat/stream
  -> FastAPI
  -> AgentService / LangGraph
  -> LLM、RAG 与工具
  -> SSE token/answer_commit/tool_call/tool_result/usage/done
  -> React 增量更新页面
```

普通 `token` 事件按增量追加；`answer_commit` 是服务端校验后的完整最终回答，前端会覆盖当前助手正文，确保页面结果与最终会话 State 一致。

流式文字按约 80ms 合并更新，工具、错误和最终回答事件到达前会立即提交暂存文字。
停止、断线和正常结束时保留已接收的内容；身份重置后丢弃旧请求更新。
历史消息使用独立的记忆化组件，避免每次增量重新解析全部 Markdown；滚动跟随合并到动画帧内，避免反复启动平滑滚动。

## 会话切换与运行任务

切换或新建会话只改变当前显示目标，已开始的 SSE 请求继续接收。每个会话独立保存消息、
工具轨迹、用量、输入草稿、错误及生成状态；切回会话时直接显示其最新进度，不用历史请求
覆盖正在生成的内容。侧栏会标记“生成中”，不同会话可以分别生成，同一会话不能重复启动。

“停止”仅取消当前会话的请求；生成中禁止删除该会话。关闭应用或更换 API Key 会清理连接和
内存状态。刷新／关闭网页后仍在服务器后台运行、断线后续接 SSE 不在本次能力范围内；
FastAPI 保留真实断连取消 Agent 的行为。

离线回归使用 Node 内置测试运行器和模拟 SSE，不调用模型或真实后端：

```powershell
pnpm test
pnpm typecheck
pnpm build
```

## 历史与身份

会话顶部栏在滚动时吸顶，持续显示标题、编号和操作按钮。
底部输入区在会话区域内吸底，滚动长对话时仍可输入、发送或停止生成；输入区保留原有布局空间，可滚动查看最后一条消息。
顶部显示当前会话的完整 `session_id`，可点击“复制”；浏览器不允许剪贴板访问时可选择编号手动复制。
API 后端使用 `user:{bucket_key}:{session_id}` 作为 `thread_id`；页面编号是其中的会话部分。
点击标题旁的“重命名”可修改会话别称（去除首尾空白，最多 64 个字符），支持 Enter 保存、Esc 或“取消”放弃。
别称同步更新左侧列表并保存在当前浏览器的 `localStorage`，刷新后保留，不跨设备同步。
修改别称不会改变 `session_id`、后端 `thread_id` 或聊天历史，手动设置的别称不会被首条提问覆盖。

服务端暂不支持跨 thread 枚举会话，所以浏览器使用 `localStorage` 保存最近使用的 `session_id` 索引；消息历史仍通过 `/api/v1/sessions/{session_id}/history` 从服务端 Checkpointer 读取。

API Key 仅保存在 `sessionStorage`，适合本地演示，不应视作公开部署的用户认证方案。
