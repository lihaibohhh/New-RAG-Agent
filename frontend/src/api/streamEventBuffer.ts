import type { AgentEvent } from "../types";

/** 合并连续文字增量；控制事件到达前同步提交，保持协议顺序。 */
export class StreamEventBuffer {
  private deltas: string[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  private disposed = false;

  constructor(
    private readonly onEvent: (event: AgentEvent) => void,
    private readonly intervalMs = 80,
  ) {}

  push(event: AgentEvent): void {
    if (this.disposed) return;
    if (event.type !== "token") {
      this.flush();
      this.onEvent(event);
      return;
    }
    if (typeof event.data.delta !== "string" || !event.data.delta) return;
    this.deltas.push(event.data.delta);
    if (this.timer === null) {
      this.timer = setTimeout(this.flush, this.intervalMs);
    }
  }

  flush = (): void => {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.deltas.length === 0) return;
    const delta = this.deltas.join("");
    this.deltas = [];
    this.onEvent({ type: "token", data: { delta } });
  };

  dispose(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.deltas = [];
    this.disposed = true;
  }
}
