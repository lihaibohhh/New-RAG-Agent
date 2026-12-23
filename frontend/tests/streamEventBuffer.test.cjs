const assert = require("node:assert/strict");
const path = require("node:path");
const { test } = require("node:test");

const { StreamEventBuffer } = require(path.join(process.env.FRONTEND_TEST_BUILD_DIR, "api/streamEventBuffer.js"));
const { SessionRuntime } = require(path.join(process.env.FRONTEND_TEST_BUILD_DIR, "sessionRuntime.js"));
const token = (delta) => ({ type: "token", data: { delta } });

test("a burst of tokens produces one lossless update and continues flushing during a stream", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const received = [];
  const buffer = new StreamEventBuffer((event) => received.push(event));
  const chunks = Array.from({ length: 1000 }, (_, i) => `片段${i}🙂`);
  chunks.forEach((chunk) => buffer.push(token(chunk)));
  assert.equal(received.length, 0);
  t.mock.timers.tick(80);
  assert.deepEqual(received, [token(chunks.join(""))]);
  buffer.push(token("后续"));
  t.mock.timers.tick(80);
  assert.deepEqual(received[1], token("后续"));
  buffer.dispose();
});

test("final answer replaces provisional text without a delayed token reappearing", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const received = [];
  let content = "";
  const buffer = new StreamEventBuffer((event) => {
    received.push(event.type);
    if (event.type === "token") content += event.data.delta;
    if (event.type === "answer_commit") content = event.data.content;
  });
  buffer.push(token("暂存"));
  buffer.push(token("回答"));
  buffer.push({ type: "answer_commit", data: { content: "最终确认的回答" } });
  buffer.push({ type: "done", data: {} });
  t.mock.timers.tick(1000);
  assert.equal(content, "最终确认的回答");
  assert.deepEqual(received, ["token", "answer_commit", "done"]);
  buffer.dispose();
});

test("tool and error events preserve order and stream close retains the final fragment", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const received = [];
  const buffer = new StreamEventBuffer((event) => received.push(event));
  buffer.push(token("之前"));
  buffer.push({ type: "tool_call", data: { name: "search" } });
  buffer.push(token("部分结果"));
  buffer.push({ type: "error", data: { detail: "连接断开" } });
  buffer.push(token("结尾"));
  buffer.flush();
  buffer.dispose();
  t.mock.timers.tick(1000);
  assert.deepEqual(received.map((event) => event.type), ["token", "tool_call", "token", "error", "token"]);
  assert.equal(received[4].data.delta, "结尾");
});

test("stopping one session flushes its text while reset rejects pending text from the old identity", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const runtime = new SessionRuntime();
  function start(id) {
    const controller = runtime.beginStream(id);
    runtime.patch(id, { messages: [{ id, role: "assistant", content: "" }] });
    const buffer = new StreamEventBuffer((event) => {
      if (!runtime.ownsStream(id, controller)) return;
      runtime.setter(id, "messages")((messages) => messages.map((message) => ({ ...message, content: message.content + event.data.delta })));
    });
    controller.signal.addEventListener("abort", buffer.flush, { once: true });
    return { buffer, controller };
  }
  const a = start("a");
  const b = start("b");
  a.buffer.push(token("A partial"));
  b.buffer.push(token("B partial"));
  runtime.stop("a");
  assert.equal(runtime.get("a").messages[0].content, "A partial");
  assert.equal(b.controller.signal.aborted, false);
  t.mock.timers.tick(80);
  assert.equal(runtime.get("b").messages[0].content, "B partial");
  b.buffer.push(token(" old identity"));
  runtime.reset();
  t.mock.timers.tick(1000);
  assert.deepEqual(runtime.getSnapshot(), {});
  a.buffer.dispose();
  b.buffer.dispose();
});
