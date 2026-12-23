import type { ChatMessage, ToolRun, UsageSummary } from "./types";

export const EMPTY_USAGE: UsageSummary = {
  modelCalls: 0, promptTokens: 0, completionTokens: 0, totalTokens: 0,
  totalCost: 0, currency: "CNY", totalMs: null, ttftMs: null, unpricedModelCount: 0,
};

export interface SessionView {
  messages: ChatMessage[];
  tools: ToolRun[];
  usage: UsageSummary;
  input: string;
  error: string | null;
  isStreaming: boolean;
  isLoadingHistory: boolean;
  historyLoaded: boolean;
}

function emptyView(): SessionView {
  return {
    messages: [], tools: [], usage: { ...EMPTY_USAGE }, input: "", error: null,
    isStreaming: false, isLoadingHistory: false, historyLoaded: false,
  };
}

type Update<T> = T | ((current: T) => T);

/** 浏览器内按会话持有运行状态；切换显示目标不会改变请求生命周期。 */
export class SessionRuntime {
  private views: Record<string, SessionView> = {};
  private listeners = new Set<() => void>();
  private streams = new Map<string, AbortController>();
  private histories = new Map<string, symbol>();

  getSnapshot = (): Record<string, SessionView> => this.views;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  get(sessionId: string): SessionView {
    return this.views[sessionId] ?? emptyView();
  }

  patch(sessionId: string, patch: Partial<SessionView>): void {
    this.views = { ...this.views, [sessionId]: { ...this.get(sessionId), ...patch } };
    this.listeners.forEach((listener) => listener());
  }

  setter<K extends keyof SessionView>(sessionId: string, field: K) {
    return (update: Update<SessionView[K]>): void => {
      const current = this.get(sessionId)[field];
      const value = typeof update === "function"
        ? (update as (value: SessionView[K]) => SessionView[K])(current)
        : update;
      this.patch(sessionId, { [field]: value });
    };
  }

  beginHistory(sessionId: string): symbol | null {
    const view = this.get(sessionId);
    if (view.historyLoaded || view.isStreaming || view.isLoadingHistory) return null;
    const token = Symbol(sessionId);
    this.histories.set(sessionId, token);
    this.patch(sessionId, { isLoadingHistory: true, error: null });
    return token;
  }

  finishHistory(sessionId: string, token: symbol, patch: Partial<SessionView>): void {
    if (this.histories.get(sessionId) !== token) return;
    this.histories.delete(sessionId);
    this.patch(sessionId, { historyLoaded: true, ...patch, isLoadingHistory: false });
  }

  beginStream(sessionId: string): AbortController | null {
    if (this.streams.has(sessionId) || this.get(sessionId).isLoadingHistory) return null;
    const controller = new AbortController();
    this.streams.set(sessionId, controller);
    this.histories.delete(sessionId);
    this.patch(sessionId, { isStreaming: true, historyLoaded: true });
    return controller;
  }

  ownsStream(sessionId: string, controller: AbortController): boolean {
    return this.streams.get(sessionId) === controller;
  }

  finishStream(sessionId: string, controller: AbortController): void {
    if (!this.ownsStream(sessionId, controller)) return;
    this.streams.delete(sessionId);
    this.patch(sessionId, { isStreaming: false });
  }

  stop(sessionId: string): void {
    this.streams.get(sessionId)?.abort();
  }

  remove(sessionId: string): void {
    this.stop(sessionId);
    this.streams.delete(sessionId);
    this.histories.delete(sessionId);
    const views = { ...this.views };
    delete views[sessionId];
    this.views = views;
    this.listeners.forEach((listener) => listener());
  }

  reset(): void {
    const controllers = [...this.streams.values()];
    this.streams.clear();
    this.histories.clear();
    this.views = {};
    controllers.forEach((controller) => controller.abort());
    this.listeners.forEach((listener) => listener());
  }
}
