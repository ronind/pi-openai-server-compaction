import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { normalizeContext } from "@earendil-works/pi-ai";
import { getModel } from "@earendil-works/pi-ai/compat";
import { streamSimple } from "@earendil-works/pi-ai/api/openai-codex-responses";
import { convertToLlm, createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import extension from "../src/index.ts";
import { buildCompactionInput, buildRemoteCompactionDetails, buildToolsPayload, messagesToResponseItems } from "../src/remote-compaction.ts";

const { createCodemodeTool } = await import(new URL(
  "./extensions/codemode/tool.js", import.meta.resolve("@earendil-works/pi-coding-agent"),
));
const model = getModel("openai-codex", "gpt-6.1-sol");
const tools = JSON.parse(JSON.stringify([createCodemodeTool()]));
const checkpoint = { type: "compaction", encrypted_content: "opaque-checkpoint" };
const id = "call_example|ctc_example";
const call = { type: "toolCall", name: "codemode", id, arguments: { code: "text(42)" } };
const answer = {
  role: "assistant", model: model.id, provider: model.provider, api: model.api,
  content: [call], stopReason: "toolUse", timestamp: 25,
  usage: { input: 10, output: 8, totalTokens: 18, cacheRead: 0, cacheWrite: 0, cost: { total: 0 } },
};
const output = {
  role: "toolResult", toolCallId: id, toolName: call.name,
  content: [{ type: "text", text: "42" }], isError: false, timestamp: 30,
};

async function render(messages) {
  const token = Buffer.from(JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: "offline" } })).toString("base64url");
  let request;
  const context = messages[0]?.role === "system"
    ? { messages: convertToLlm(messages) }
    : { systemPrompt: "Follow the project instructions.", tools, messages: convertToLlm(messages) };
  const result = await streamSimple(model, normalizeContext(context), {
    apiKey: `a.${token}.b`,
    onPayload(payload) {
      request = payload;
      throw new Error("offline capture");
    },
  }).result();
  assert.match(result.errorMessage, /offline capture/);
  return request;
}

function setup(t) {
  const sessionManager = SessionManager.inMemory();
  const ctx = { model, sessionManager, cwd: process.cwd(), hasUI: false };
  const hooks = new Map();
  extension({ registerProvider() {}, on: (name, handler) => hooks.set(name, handler) });
  const emit = (name, event = {}) => hooks.get(name)?.({ type: name, ...event }, ctx);
  t.after(() => { emit("session_shutdown"); });
  const retained = sessionManager.appendMessage({ role: "user", content: "already compacted", timestamp: 10 });
  sessionManager.appendCompaction("portable summary", retained, 1000, {
    remoteCompaction: buildRemoteCompactionDetails(model, [checkpoint]),
  }, true);
  emit("session_start");
  return { ctx, emit, sessionManager };
}

test("Codex replaces only the compacted span and keeps the host's live request intact", async (t) => {
  const { emit, sessionManager } = setup(t);
  sessionManager.appendCustomMessageEntry("plan-state", "plan changed while idle", false);
  sessionManager.appendMessage({ role: "user", content: "new question", timestamp: 20 });
  sessionManager.appendMessage(answer);
  sessionManager.appendMessage(output);
  const hint = { role: "custom", customType: "subagent-policy-context-usage", content: "temporary hint", timestamp: 31, display: false };
  const messages = [...sessionManager.buildSessionContext().messages, hint];
  const snapshot = structuredClone(messages);
  const projected = emit("context_with_system", { messages })?.messages ?? messages;
  const payload = await render(projected);
  const original = structuredClone(payload);
  const replay = emit("before_provider_request", { payload }) ?? payload;
  assert.deepEqual(payload, original);
  assert.deepEqual(messages, snapshot);
  assert.deepEqual(replay.input.filter(i => i.role === "developer"), payload.input.filter(i => i.role === "developer"));
  assert.ok(replay.input.some(i => i.role === "developer" && typeof i.content === "string"));
  assert.deepEqual(replay.input.filter(i => i.call_id), payload.input.filter(i => i.call_id));
  assert.ok(replay.input.some(i => i.type === "custom_tool_call" && i.input === "text(42)"));
  assert.deepEqual(replay.input.filter(i => i.type === "compaction"), [checkpoint]);
  const text = JSON.stringify(replay.input);
  for (const needle of ["new question", "plan changed while idle", "temporary hint"]) {
    assert.equal(text.split(needle).length - 1, 1, needle);
  }
  assert.doesNotMatch(text, /portable summary|already compacted/);
  assert.doesNotMatch(JSON.stringify(sessionManager.getEntries()), /temporary hint/);
  assert.deepEqual(emit("before_provider_request", { payload }), replay);
});

test("a resumed Pi session replays the checkpoint with its system tools and a fresh context hint", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "pi-compaction-session-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const sessionManager = SessionManager.inMemory(root);
  const [system] = normalizeContext({ systemPrompt: "host instructions", tools, messages: [] }).messages;
  sessionManager.appendMessage(system);
  const kept = sessionManager.appendMessage({ role: "user", content: "summarized question", timestamp: 1 });
  sessionManager.appendMessage({ ...answer, content: [{ type: "text", text: "summarized answer" }], stopReason: "stop" });
  sessionManager.appendCompaction("portable summary", kept, 1234, {
    remoteCompaction: buildRemoteCompactionDetails(model, [checkpoint]),
  }, true);
  sessionManager.appendCustomMessageEntry("plan-state", "current plan", false);
  sessionManager.appendMessage({ role: "user", content: "next question", timestamp: 2 });
  const settingsManager = SettingsManager.inMemory({ retry: { enabled: false } });
  const resourceLoader = new DefaultResourceLoader({
    cwd: root, agentDir: root, settingsManager, noExtensions: true, noSkills: true, noContextFiles: true,
    extensionFactories: [extension, pi => {
      pi.on("context", ({ messages }) => ({ messages: [...messages, {
        role: "custom", customType: "budget", display: false, content: "fresh hint", timestamp: 3,
      }] }));
    }],
  });
  await resourceLoader.reload();
  const { session } = await createAgentSession({
    cwd: root, agentDir: root, sessionManager, settingsManager, resourceLoader, model,
  });
  t.after(() => session.dispose());
  const errors = [];
  await session.bindExtensions({ onError: error => errors.push(error) });
  const messages = await session.agent.transformContext(session.messages);
  const request = await render(messages);
  const patched = await session.extensionRunner.emitBeforeProviderRequest(request);
  assert.deepEqual(errors, []);
  assert.deepEqual(patched.input.filter(i => i.type === "compaction"), [checkpoint]);
  const data = JSON.stringify(patched.input);
  for (const value of ["host instructions", "codemode", "current plan", "next question", "fresh hint"]) {
    assert.ok(data.includes(value), value);
  }
  assert.doesNotMatch(data, /summarized question|summarized answer|portable summary/);
  assert.match(JSON.stringify(session.messages), /portable summary/);
});

test("unrelated requests, model changes and newer local compactions retain Pi's original context", (t) => {
  const { ctx, emit, sessionManager } = setup(t);
  const messages = sessionManager.buildSessionContext().messages;
  const payload = { model: model.id, input: [{ role: "user", content: "separate request" }] };
  emit("context_with_system", { messages });
  assert.deepEqual(emit("before_provider_request", { payload }) ?? payload, payload);
  ctx.model = getModel("openai-codex", "gpt-6-luna");
  emit("model_select");
  assert.deepEqual(emit("context_with_system", { messages })?.messages ?? messages, messages);
  assert.equal(emit("before_provider_request", { payload }), undefined);
  ctx.model = model;
  sessionManager.appendCompaction("local summary", null, 500);
  emit("session_compact");
  assert.equal(emit("before_provider_request", { payload }), undefined);
});

test("a turn on another model keeps the portable conversation when switching back", async (t) => {
  const { emit, sessionManager } = setup(t);
  sessionManager.appendMessage({ role: "user", content: "question on another model", timestamp: 30 });
  sessionManager.appendMessage({
    ...answer, model: "gpt-6-luna", stopReason: "stop",
    content: [{ type: "text", text: "answer on another model" }],
  });
  emit("model_select");
  const messages = sessionManager.buildSessionContext().messages;
  const prepared = emit("context_with_system", { messages })?.messages ?? messages;
  assert.deepEqual(prepared, messages);
  const request = await render(prepared);
  assert.equal(emit("before_provider_request", { payload: request }), undefined);
  const { input } = buildCompactionInput(sessionManager.buildSessionProjection(), model, tools, ["codemode"]);
  const text = JSON.stringify(input);
  assert.match(text, /question on another model/);
  assert.match(text, /answer on another model/);
  assert.doesNotMatch(text, /opaque-checkpoint/);
});

test("a transformed retained message keeps Pi's full projection", (t) => {
  const { emit, sessionManager } = setup(t);
  const messages = structuredClone(sessionManager.buildSessionContext().messages);
  const last = messages.at(-1);
  last.content = "edited by an extension";
  assert.equal(emit("context_with_system", { messages }), undefined);
});

test("a second compaction uses the checkpoint and current branch including idle messages", () => {
  const session = SessionManager.inMemory();
  const [system] = normalizeContext({ systemPrompt: "instructions", tools, messages: [] }).messages;
  session.appendMessage(system);
  const retained = session.appendMessage({ role: "user", content: "already compacted", timestamp: 1 });
  session.appendCompaction("portable summary", retained, 1000, {
    remoteCompaction: buildRemoteCompactionDetails(model, [checkpoint]),
  }, true);
  session.appendCustomMessageEntry("plan-state", "plan changed while idle", false);
  session.appendMessage(answer);
  session.appendMessage(output);
  const definitions = tools.map(({ name, parameters, description }) => ({ name, parameters, description }));
  const next = buildCompactionInput(session.buildSessionProjection(), model, definitions, ["codemode"]);
  assert.equal(next.tools[0].type, "custom");
  assert.deepEqual(next.input.map(i => i.type), ["compaction", "message", "custom_tool_call", "custom_tool_call_output"]);
  assert.equal(next.input[1].content[0].text, "plan changed while idle");
  const other = buildCompactionInput(session.buildSessionProjection(), getModel("openai-codex", "gpt-6-luna"), definitions, []);
  assert.deepEqual(other.tools, []);
  assert.doesNotMatch(JSON.stringify(other.input), /opaque-checkpoint/);
  assert.match(JSON.stringify(other.input), /portable summary/);
});

test("remote compaction sends the same grammar declaration and call pair as the Codex provider", async () => {
  const payload = await render([{ role: "user", content: "go", timestamp: 0 }, answer, output]);
  const declared = [...(payload.tools ?? []), ...payload.input.flatMap(i => i.tools ?? [])];
  const code = declared.find(tool => tool.name === "codemode");
  assert.equal(code.type, "custom");
  assert.deepEqual(buildToolsPayload(tools, ["codemode"], model), [code]);
  const replay = messagesToResponseItems([answer, output], tools, model);
  assert.deepEqual(replay.map(i => i.type), ["custom_tool_call", "custom_tool_call_output"]);
  assert.equal(replay[0].input, "text(42)");
  assert.equal(replay[0].call_id, replay[1].call_id);
  assert.equal(replay[0].call_id, "call_example");
  const namespaced = { ...call, name: "lookup", id: "call_other|fc_other", namespace: "docs", arguments: { q: "pi" } };
  const [normal] = messagesToResponseItems([{ ...answer, content: [namespaced] }], tools, model);
  assert.equal(normal.type, "function_call");
  assert.equal(normal.namespace, "docs");
  assert.equal(normal.arguments, '{"q":"pi"}');
});
