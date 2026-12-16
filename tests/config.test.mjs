import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { loadConfig } from "../src/config.ts";

test("global config follows Pi's agent directory and allows project and environment overrides", (t) => {
  const root = mkdtempSync(join(tmpdir(), "pi-compaction-config-"));
  const agent = join(root, "agent");
  const project = join(root, "project");
  mkdirSync(agent);
  mkdirSync(join(project, ".pi"), { recursive: true });
  const original = { ...process.env };
  t.after(() => {
    for (const key of ["PI_CODING_AGENT_DIR", "PI_CONFIG_DIR", "PI_OPENAI_SERVER_COMPACTION_THRESHOLD"]) {
      if (original[key] === undefined) delete process.env[key];
      else process.env[key] = original[key];
    }
    rmSync(root, { recursive: true, force: true });
  });
  process.env.PI_CODING_AGENT_DIR = agent;
  process.env.PI_CONFIG_DIR = root;
  delete process.env.PI_OPENAI_SERVER_COMPACTION_THRESHOLD;
  const filename = "openai-server-compaction.json";
  writeFileSync(join(root, filename), '{"compactThreshold":1}');
  writeFileSync(join(agent, filename), '{"compactThreshold":12345}');
  assert.equal(loadConfig(project).compactThreshold, 12345);
  writeFileSync(join(project, ".pi", filename), '{"compactThreshold":23456}');
  assert.equal(loadConfig(project).compactThreshold, 23456);
  process.env.PI_OPENAI_SERVER_COMPACTION_THRESHOLD = "34567";
  assert.equal(loadConfig(project).compactThreshold, 34567);
});
