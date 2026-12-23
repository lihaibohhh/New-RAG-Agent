const assert = require("node:assert/strict");
const path = require("node:path");
const { test } = require("node:test");
const { setImmediate: tick } = require("node:timers/promises");

const { SessionRuntime } = require(path.join(process.env.FRONTEND_TEST_BUILD_DIR, "sessionRuntime.js"));
const { ResearchAgentClient } = require(path.join(process.env.FRONTEND_TEST_BUILD_DIR, "api/agentClient.js"));

test("concurrent SSE streams keep their own answers when the visible session changes", async (t) => {
  const requests = new Map();
  const encoder = new TextEncoder();
  t.mock.method(globalThis, "fetch", async (_url, options) => {
    const id = JSON.parse(options.body).session_id;
    const request = { aborted: false };
    const stream = new ReadableStream({
      start(controller) {
        request.emit = (type, data) => controller.enqueue(encoder.encode(
          `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`,
        ));
        request.close = () => controller.close();
        options.signal.addEventListener("abort", () => {
          request.aborted = true;
          controller.error(new DOMException("Stopped", "AbortError"));
        }, { once: true });
      },
    });
    requests.set(id, request);
    return new Response(stream, { headers: { "Content-Type": "text/event-stream" } });
  });
  const runtime = new SessionRuntime();
  const client = new ResearchAgentClient();
  function start(id) {
    const controller = runtime.beginStream(id);
    assert.ok(controller);
    const setMessages = runtime.setter(id, "messages");
    setMessages([{ id, role: "assistant", content: "", pending: true }]);
    const promise = client.streamEvents("question", id, (event) => {
      if (controller.signal.aborted || !runtime.ownsStream(id, controller)) return;
      if (event.type === "token" || event.type === "answer_commit") {
        setMessages((messages) => messages.map((message) => ({
          ...message,
          content: event.type === "token" ? message.content + event.data.delta : event.data.content,
          pending: event.type !== "answer_commit",
        })));
      }
    }, controller.signal).catch((error) => {
      if (!controller.signal.aborted) throw error;
    }).finally(() => runtime.finishStream(id, controller));
    return { controller, promise };
  }

  const a = start("a");
  requests.get("a").emit("token", { delta: "A first" });
  await tick();
  // Creating and opening another session must leave A's connection intact.
  runtime.patch("b", { historyLoaded: true, input: "B draft" });
  assert.equal(runtime.beginHistory("a"), null);
  const b = start("b");
  requests.get("a").emit("token", { delta: " + background" });
  requests.get("b").emit("token", { delta: "B first" });
  await tick();
  assert.equal(runtime.get("a").messages[0].content, "A first + background");
  assert.equal(runtime.get("b").messages[0].content, "B first");
  assert.equal(runtime.get("a").isStreaming, true);
  assert.equal(a.controller.signal.aborted, false);
  assert.equal(runtime.beginStream("a"), null);

  // Stop B only; A continues through its final answer commit.
  runtime.stop("b");
  await b.promise;
  assert.equal(requests.get("b").aborted, true);
  assert.equal(requests.get("a").aborted, false);
  assert.equal(runtime.get("b").isStreaming, false);
  requests.get("a").emit("answer_commit", { content: "A final answer" });
  requests.get("a").emit("done", {});
  requests.get("a").close();
  await a.promise;
  assert.equal(runtime.get("a").messages[0].content, "A final answer");
  assert.equal(runtime.get("a").isStreaming, false);
  assert.equal(runtime.beginHistory("a"), null);
  assert.equal(runtime.get("b").messages[0].content, "B first");
});

test("late history responses update only their originating session", () => {
  const runtime = new SessionRuntime();
  const a = runtime.beginHistory("a");
  const b = runtime.beginHistory("b");
  assert.equal(runtime.beginHistory("a"), null);
  assert.equal(runtime.beginStream("a"), null);
  runtime.finishHistory("b", b, { messages: [{ id: "b", role: "user", content: "B history" }] });
  runtime.finishHistory("a", a, { messages: [{ id: "a", role: "user", content: "A history" }] });
  assert.equal(runtime.get("b").messages[0].content, "B history");
  assert.equal(runtime.get("a").messages[0].content, "A history");
  const stream = runtime.beginStream("a");
  runtime.finishHistory("a", a, { messages: [] });
  assert.equal(runtime.get("a").messages.length, 1);
  runtime.finishStream("a", stream);
});

test("tools, usage, errors and drafts are retained independently by session", () => {
  const runtime = new SessionRuntime();
  runtime.patch("a", {
    tools: [{ id: "t", name: "read", status: "running", args: {} }],
    usage: { ...runtime.get("a").usage, totalTokens: 123 },
    error: "A error", input: "A draft",
  });
  runtime.patch("b", { input: "B draft" });
  runtime.setter("a", "tools")((tools) => tools.map((tool) => ({ ...tool, status: "success" })));
  assert.equal(runtime.get("a").tools[0].status, "success");
  assert.equal(runtime.get("a").usage.totalTokens, 123);
  assert.equal(runtime.get("a").input, "A draft");
  assert.equal(runtime.get("b").input, "B draft");
  assert.deepEqual(runtime.get("b").tools, []);
  assert.equal(runtime.get("b").usage.totalTokens, 0);
  assert.equal(runtime.get("b").error, null);
});

test("identity reset cancels connections and rejects stale completions", () => {
  const runtime = new SessionRuntime();
  const oldStream = runtime.beginStream("a");
  const oldHistory = runtime.beginHistory("b");
  runtime.reset();
  assert.equal(oldStream.signal.aborted, true);
  assert.equal(runtime.ownsStream("a", oldStream), false);
  const currentStream = runtime.beginStream("a");
  runtime.finishStream("a", oldStream);
  runtime.finishHistory("b", oldHistory, { input: "old identity" });
  assert.equal(runtime.get("a").isStreaming, true);
  assert.equal(runtime.get("b").input, "");
  runtime.finishStream("a", currentStream);
});

test("removing a session prevents its pending history from resurrecting it", () => {
  const runtime = new SessionRuntime();
  const history = runtime.beginHistory("a");
  runtime.remove("a");
  runtime.finishHistory("a", history, { input: "late" });
  assert.equal(runtime.getSnapshot().a, undefined);
});

test("failed history reads can be retried", () => {
  const runtime = new SessionRuntime();
  const request = runtime.beginHistory("a");
  runtime.finishHistory("a", request, { error: "offline", historyLoaded: false });
  assert.ok(runtime.beginHistory("a"));
});
