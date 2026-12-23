import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import { AgentApiError, ResearchAgentClient } from "./api/agentClient";
import { StreamEventBuffer } from "./api/streamEventBuffer";
import { ChatMessageItem } from "./ChatMessageItem";
import {
  ClockIcon,
  DatabaseIcon,
  KeyIcon,
  PlusIcon,
  SendIcon,
  StopIcon,
  ToolIcon,
  TrashIcon,
} from "./icons";
import { loadApiKey, loadSessions, saveApiKey, saveSessions } from "./storage";
import { EMPTY_USAGE, SessionRuntime } from "./sessionRuntime";
import { SessionIdentity } from "./SessionIdentity";
import type {
  AgentEvent,
  ChatMessage,
  HealthResponse,
  LocalSession,
} from "./types";

const EXAMPLE_PROMPTS = [
  "汽车行业2026年十大趋势是什么？",
  "分析半导体行业供需变化，并给出来源",
  "结合内部研报梳理新能源车产业链机会",
];

function makeSession(title = "新研究会话"): LocalSession {
  return { id: crypto.randomUUID(), title, updatedAt: Date.now() };
}

function stringValue(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function numberValue(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function formatDuration(milliseconds: number | null): string {
  if (milliseconds === null) return "—";
  return milliseconds < 1000
    ? `${milliseconds} ms`
    : `${(milliseconds / 1000).toFixed(1)} 秒`;
}

function formatCost(value: number, unpriced: number): string {
  if (unpriced > 0 && value === 0) return "未计价";
  return `¥${value.toFixed(4)}`;
}

function App() {
  const initialSessions = useMemo(() => loadSessions(), []);
  const initialSession = useMemo(
    () => initialSessions[0] ?? makeSession(),
    [initialSessions],
  );

  const [sessions, setSessions] = useState<LocalSession[]>(() =>
    initialSessions.length > 0 ? initialSessions : [initialSession],
  );
  const [activeSessionId, setActiveSessionId] = useState(initialSession.id);
  const activeSession = sessions.find((session) => session.id === activeSessionId);
  const [apiKey, setApiKey] = useState(loadApiKey);
  // 请求属于会话；activeSessionId 只决定当前显示哪个会话。
  const runtime = useMemo(() => new SessionRuntime(), [apiKey]);
  const sessionViews = useSyncExternalStore(runtime.subscribe, runtime.getSnapshot);
  const { messages, tools, usage, input, error, isStreaming, isLoadingHistory } =
    sessionViews[activeSessionId] ?? runtime.get(activeSessionId);
  const { setMessages, setTools, setUsage, setInput, setError } = useMemo(() => ({
    setMessages: runtime.setter(activeSessionId, "messages"),
    setTools: runtime.setter(activeSessionId, "tools"),
    setUsage: runtime.setter(activeSessionId, "usage"),
    setInput: runtime.setter(activeSessionId, "input"),
    setError: runtime.setter(activeSessionId, "error"),
  }), [activeSessionId, runtime]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const messageEndRef = useRef<HTMLDivElement | null>(null);
  const toolSequenceRef = useRef(0);

  const client = useMemo(
    () => new ResearchAgentClient({ apiKey }),
    [apiKey],
  );

  // 关闭应用或更换身份时清理连接；切换会话不执行此清理。
  useEffect(() => () => runtime.reset(), [runtime]);

  useEffect(() => {
    saveSessions(sessions);
  }, [sessions]);

  useEffect(() => {
    saveApiKey(apiKey);
  }, [apiKey]);

  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      messageEndRef.current?.scrollIntoView({ behavior: "auto", block: "end" });
    });
    return () => cancelAnimationFrame(frame);
  }, [messages]);

  useEffect(() => {
    const controller = new AbortController();
    client
      .health(controller.signal)
      .then((value) => {
        setHealth(value);
        setHealthError(false);
      })
      .catch(() => setHealthError(true));
    return () => controller.abort();
  }, [client]);

  const loadHistory = useCallback(
    async (sessionId: string) => {
      setActiveSessionId(sessionId);
      const request = runtime.beginHistory(sessionId);
      if (request === null) return;
      try {
        const history = await client.history(sessionId);
        const visibleMessages = history.messages.filter(
          (message) =>
            (message.type === "human" || message.type === "ai") &&
            message.content.trim(),
        );
        runtime.finishHistory(sessionId, request, {
          messages: visibleMessages.map((message, index) => ({
            id: message.id ?? `${sessionId}-${index}`,
            role: message.type === "human" ? "user" : "assistant",
            content: message.content,
          })),
        });
      } catch (caught) {
        if (caught instanceof AgentApiError && caught.status === 404) {
          runtime.finishHistory(sessionId, request, { messages: [] });
        } else {
          runtime.finishHistory(sessionId, request, {
            error: caught instanceof Error ? caught.message : "读取会话历史失败",
            historyLoaded: false,
          });
        }
      }
    },
    [client, runtime],
  );

  useEffect(() => {
    void loadHistory(initialSession.id);
  }, [initialSession.id, loadHistory]);

  const createSession = useCallback(() => {
    const session = makeSession();
    runtime.patch(session.id, { historyLoaded: true });
    setSessions((current) => [session, ...current]);
    setActiveSessionId(session.id);
  }, [runtime]);

  const renameCurrentSession = useCallback((title: string) => {
    const nextTitle = title.trim().slice(0, 64);
    if (!nextTitle) return;
    setSessions((current) => current.map((session) =>
      session.id === activeSessionId
        ? { ...session, title: nextTitle, customTitle: true }
        : session,
    ));
  }, [activeSessionId]);

  const deleteCurrentSession = useCallback(async () => {
    const current = sessions.find((session) => session.id === activeSessionId);
    if (!current || runtime.get(activeSessionId).isStreaming ||
        !window.confirm(`确定删除“${current.title}”吗？`)) {
      return;
    }

    try {
      await client.deleteSession(activeSessionId);
    } catch (caught) {
      if (!(caught instanceof AgentApiError && caught.status === 404)) {
        setError(caught instanceof Error ? caught.message : "删除会话失败");
        return;
      }
    }

    const remaining = sessions.filter((session) => session.id !== activeSessionId);
    const next = remaining[0] ?? makeSession();
    const nextSessions = remaining.length > 0 ? remaining : [next];
    runtime.remove(activeSessionId);
    setSessions(nextSessions);
    setActiveSessionId(next.id);
    void loadHistory(next.id);
  }, [activeSessionId, client, loadHistory, runtime, sessions, setError]);

  const updateAssistant = useCallback(
    (assistantId: string, updater: (message: ChatMessage) => ChatMessage) => {
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId ? updater(message) : message,
        ),
      );
    },
    [setMessages],
  );

  const handleEvent = useCallback(
    (event: AgentEvent, assistantId: string) => {
      const data = event.data;

      if (event.type === "token") {
        const delta = stringValue(data.delta);
        updateAssistant(assistantId, (message) => ({
          ...message,
          content: message.content + delta,
        }));
      } else if (event.type === "answer_commit") {
        const content = stringValue(data.content);
        updateAssistant(assistantId, (message) => ({
          ...message,
          content,
          failed: false,
        }));
      } else if (event.type === "tool_call") {
        toolSequenceRef.current += 1;
        setTools((current) => [
          ...current,
          {
            id: `${stringValue(data.name, "tool")}-${toolSequenceRef.current}`,
            name: stringValue(data.name, "unknown_tool"),
            status: "running",
            args:
              typeof data.args === "object" && data.args !== null
                ? (data.args as Record<string, unknown>)
                : {},
          },
        ]);
      } else if (event.type === "tool_result") {
        const toolName = stringValue(data.name, "unknown_tool");
        const ok = data.ok !== false;
        setTools((current) => {
          const target = [...current]
            .reverse()
            .find((tool) => tool.name === toolName && tool.status === "running");
          if (!target) {
            return [
              ...current,
              {
                id: `${toolName}-${Date.now()}`,
                name: toolName,
                status: ok ? "success" : "failed",
                args: {},
                meta: stringValue(data.meta),
              },
            ];
          }
          return current.map((tool) =>
            tool.id === target.id
              ? {
                  ...tool,
                  status: ok ? "success" : "failed",
                  meta: stringValue(data.meta),
                }
              : tool,
          );
        });
      } else if (event.type === "usage") {
        setUsage((current) => ({
          ...current,
          modelCalls: current.modelCalls + 1,
          promptTokens:
            current.promptTokens + numberValue(data.prompt_tokens),
          completionTokens:
            current.completionTokens + numberValue(data.completion_tokens),
          totalCost: current.totalCost + numberValue(data.cost),
          currency: stringValue(data.currency, current.currency),
          unpricedModelCount:
            current.unpricedModelCount + (data.cost_status === "estimated" ? 0 : 1),
        }));
      } else if (event.type === "error") {
        const detail = stringValue(data.detail, "Agent执行失败");
        const requestId = stringValue(data.request_id);
        setError(requestId ? `${detail} · request_id=${requestId}` : detail);
        updateAssistant(assistantId, (message) => ({
          ...message,
          failed: true,
          pending: false,
          content: message.content || "本次请求未能完成。",
        }));
      } else if (event.type === "done") {
        setUsage((current) => ({
          ...current,
          totalTokens: numberValue(data.total_tokens),
          totalCost: numberValue(data.total_cost, current.totalCost),
          currency: stringValue(data.currency, current.currency),
          totalMs: numberValue(data.total_ms),
          ttftMs:
            data.ttft_ms === null ? null : numberValue(data.ttft_ms, 0),
          unpricedModelCount: numberValue(
            data.unpriced_model_count,
            current.unpricedModelCount,
          ),
        }));
        updateAssistant(assistantId, (message) => ({
          ...message,
          pending: false,
        }));
      }
    },
    [setError, setTools, setUsage, updateAssistant],
  );

  const sendMessage = useCallback(
    async (rawMessage?: string) => {
      const prompt = (rawMessage ?? input).trim();
      if (!prompt) return;
      const sessionId = activeSessionId;
      const controller = runtime.beginStream(sessionId);
      if (controller === null) return;

      const userMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "user",
        content: prompt,
      };
      const assistantId = crypto.randomUUID();
      const assistantMessage: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        pending: true,
      };

      setMessages((current) => [...current, userMessage, assistantMessage]);
      setTools([]);
      setUsage(EMPTY_USAGE);
      setError(null);
      setInput("");

      setSessions((current) => {
        const updated = current.map((session) =>
          session.id === activeSessionId
            ? {
                ...session,
                title:
                  !session.customTitle && session.title === "新研究会话"
                    ? prompt.slice(0, 24)
                    : session.title,
                updatedAt: Date.now(),
              }
            : session,
        );
        return updated.sort((a, b) => b.updatedAt - a.updatedAt);
      });

      const eventBuffer = new StreamEventBuffer((event) => {
        if (runtime.ownsStream(sessionId, controller)) {
          handleEvent(event, assistantId);
        }
      });
      // 停止时先保留已经收到的文字；身份重置后旧请求不再拥有会话。
      controller.signal.addEventListener("abort", eventBuffer.flush, { once: true });

      try {
        await client.streamEvents(
          prompt,
          sessionId,
          (event) => {
            if (runtime.ownsStream(sessionId, controller) && !controller.signal.aborted) {
              eventBuffer.push(event);
            }
          },
          controller.signal,
        );
      } catch (caught) {
        if (!runtime.ownsStream(sessionId, controller)) return;
        eventBuffer.flush();
        if (controller.signal.aborted) {
          updateAssistant(assistantId, (message) => ({
            ...message,
            pending: false,
            content: message.content || "生成已停止。",
          }));
        } else {
          const detail =
            caught instanceof AgentApiError
              ? `${caught.message}${caught.requestId ? ` · request_id=${caught.requestId}` : ""}`
              : caught instanceof Error
                ? caught.message
                : "请求失败";
          setError(detail);
          updateAssistant(assistantId, (message) => ({
            ...message,
            pending: false,
            failed: true,
            content: message.content || "无法连接Agent API。",
          }));
        }
      } finally {
        eventBuffer.flush();
        eventBuffer.dispose();
        controller.signal.removeEventListener("abort", eventBuffer.flush);
        if (runtime.ownsStream(sessionId, controller)) {
          updateAssistant(assistantId, (message) => ({ ...message, pending: false }));
          runtime.finishStream(sessionId, controller);
        }
      }
    },
    [activeSessionId, client, handleEvent, input, runtime, setError, setInput,
      setMessages, setTools, setUsage, updateAssistant],
  );

  const stopStreaming = useCallback(() => {
    runtime.stop(activeSessionId);
  }, [activeSessionId, runtime]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">研</div>
          <div>
            <strong>研析</strong>
            <span>Research Agent</span>
          </div>
        </div>

        <button className="new-session" onClick={createSession} type="button">
          <PlusIcon />
          新建研究会话
        </button>

        <div className="sidebar-section-label">最近会话</div>
        <nav className="session-list" aria-label="最近会话">
          {sessions.map((session) => (
            <button
              className={`session-item ${session.id === activeSessionId ? "active" : ""}`}
              key={session.id}
              title={session.title}
              onClick={() => void loadHistory(session.id)}
              type="button"
            >
              <span className="session-title">{session.title}</span>
              <span className="session-time">
                {sessionViews[session.id]?.isStreaming ? "生成中" :
                  new Date(session.updatedAt).toLocaleDateString("zh-CN", {
                  month: "numeric",
                  day: "numeric",
                })}
              </span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <label className="api-key-field">
            <span><KeyIcon /> API Key</span>
            <input
              autoComplete="off"
              onChange={(event) => setApiKey(event.target.value)}
              placeholder="本地演示密钥"
              type="password"
              value={apiKey}
            />
          </label>
          <p>仅保存在当前浏览器标签页，不会写入前端源码。</p>
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <SessionIdentity
            key={activeSessionId}
            sessionId={activeSessionId}
            title={activeSession?.title ?? "研究会话"}
            onRename={renameCurrentSession}
          />
          <div className="topbar-actions">
            <div className={`health-pill ${healthError ? "offline" : ""}`}>
              <span className="status-dot" />
              {healthError
                ? "API不可用"
                : health
                  ? `${health.checkpoint_backend ?? "unknown"} · 已就绪`
                  : "正在检查服务"}
            </div>
            <button
              aria-label="删除当前会话"
              className="icon-button danger"
              disabled={isStreaming}
              title={isStreaming ? "请先停止当前会话的生成" : "删除当前会话"}
              onClick={() => void deleteCurrentSession()}
              type="button"
            >
              <TrashIcon />
            </button>
          </div>
        </header>

        <section className="conversation" aria-live="polite">
          {isLoadingHistory ? (
            <div className="center-state"><span className="spinner" />正在读取PostgreSQL会话状态</div>
          ) : messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-symbol">R</div>
              <p className="eyebrow">RESEARCH COPILOT</p>
              <h2>从一个值得研究的问题开始</h2>
              <p>
                Agent会按需检索内部研报、调用联网工具，并通过FastAPI将执行过程实时推送到这里。
              </p>
              <div className="prompt-grid">
                {EXAMPLE_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    onClick={() => void sendMessage(prompt)}
                    type="button"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => (
                <ChatMessageItem message={message} key={message.id} />
              ))}
              <div ref={messageEndRef} />
            </div>
          )}
        </section>

        {error && (
          <div className="error-banner" role="alert">
            <strong>请求未完成</strong>
            <span>{error}</span>
            <button onClick={() => setError(null)} type="button">关闭</button>
          </div>
        )}

        <footer className="composer-wrap">
          <div className="composer">
            <textarea
              disabled={isStreaming || isLoadingHistory}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void sendMessage();
                }
              }}
              placeholder="输入研究问题，Enter发送，Shift + Enter换行"
              rows={2}
              value={input}
            />
            {isStreaming ? (
              <button className="send-button stop" onClick={stopStreaming} type="button">
                <StopIcon />
                停止
              </button>
            ) : (
              <button
                className="send-button"
                disabled={!input.trim() || isLoadingHistory}
                onClick={() => void sendMessage()}
                type="button"
              >
                <SendIcon />
                发送
              </button>
            )}
          </div>
          <p>回答由模型生成，请结合原始来源核验关键结论。</p>
        </footer>
      </main>

      <aside className="inspector">
        <section className="inspector-section">
          <div className="section-heading">
            <div><ToolIcon /><h2>本轮实时轨迹</h2></div>
            <span>{tools.length}</span>
          </div>
          {tools.length === 0 ? (
            <div className="empty-panel">
              <ToolIcon />
              <p>本轮发生工具调用时会实时显示在这里</p>
            </div>
          ) : (
            <div className="tool-list">
              {tools.map((tool) => (
                <details className="tool-card" key={tool.id} open={tool.status === "running"}>
                  <summary>
                    <span className={`tool-status ${tool.status}`} />
                    <span>{tool.name}</span>
                    <small>
                      {tool.status === "running"
                        ? "执行中"
                        : tool.status === "success"
                          ? "完成"
                          : "失败"}
                    </small>
                  </summary>
                  <pre>{JSON.stringify(tool.args, null, 2)}</pre>
                  {tool.meta && <p>{tool.meta}</p>}
                </details>
              ))}
            </div>
          )}
        </section>

        <section className="inspector-section metrics-section">
          <div className="section-heading">
            <div><ClockIcon /><h2>本轮观测</h2></div>
          </div>
          <div className="metrics-grid">
            <div><span>总耗时</span><strong>{formatDuration(usage.totalMs)}</strong></div>
            <div><span>首字延迟</span><strong>{formatDuration(usage.ttftMs)}</strong></div>
            <div><span>Token</span><strong>{usage.totalTokens.toLocaleString()}</strong></div>
            <div><span>模型调用</span><strong>{usage.modelCalls} 次</strong></div>
          </div>
          <div className="cost-row">
            <span>估算成本</span>
            <strong>{formatCost(usage.totalCost, usage.unpricedModelCount)}</strong>
          </div>
        </section>

        <section className="inspector-section architecture-card">
          <div className="section-heading">
            <div><DatabaseIcon /><h2>当前链路</h2></div>
          </div>
          <ol>
            <li><span>1</span>React发送HTTP请求</li>
            <li><span>2</span>FastAPI建立SSE流</li>
            <li><span>3</span>Agent执行模型与工具</li>
            <li><span>4</span>Checkpoint写入PostgreSQL</li>
          </ol>
        </section>
      </aside>
    </div>
  );
}

export default App;
