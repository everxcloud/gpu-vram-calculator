import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const bin = fileURLToPath(new URL("../bin/gpu-vram.js", import.meta.url));

test("cli 70B BF16", () => {
  const out = execFileSync(process.execPath, [bin, "--preset", "70B", "--precision", "bf16"], { encoding: "utf8" });
  assert.match(out, /Total {8}157\.0 GB/);
  assert.match(out, /GPUs that hold it:/);
});

test("cli rejects bad overhead", () => {
  const run = spawnSync(process.execPath, [bin, "--overhead", "150"], { encoding: "utf8" });
  assert.equal(run.status, 2);
  assert.match(run.stderr, /overhead/);
});

test("cli rejects an unknown preset", () => {
  const run = spawnSync(process.execPath, [bin, "--preset", "9B"], { encoding: "utf8" });
  assert.equal(run.status, 2);
});
