import { test } from "node:test";
import assert from "node:assert/strict";
import { estimateVram, gpusThatFit, kvCacheGb, weightGb, GPUS, PRESETS, PRECISION_BYTES } from "../index.js";

test("weights", () => {
  // 70 x 2 = 140 GB in BF16, 70 x 0.5 = 35 GB in INT4.
  assert.equal(weightGb(70, 2), 140);
  assert.equal(weightGb(70, 0.5), 35);
});

test("kv cache", () => {
  // 2 x 80 x 1024 x 8192 x 1 x 2 = 2,684,354,560 bytes.
  assert.ok(Math.abs(kvCacheGb(80, 1024, 8192, 1) - 2.68435456) < 1e-9);
});

test("total 70B BF16", () => {
  // (140 + 2.68435456) x 1.1 = 156.952790016 GB.
  const result = estimateVram(70, "bf16", 80, 1024, { contextTokens: 8192, batch: 1, overheadPercent: 10 });
  assert.ok(Math.abs(result.totalGb - 156.952790016) < 1e-9);
});

test("defaults match the Python package", () => {
  const [billions, layers, kvDim] = PRESETS["70B"];
  const result = estimateVram(billions, "bf16", layers, kvDim);
  assert.ok(Math.abs(result.totalGb - 156.952790016) < 1e-9);
});

test("gpus that fit: fewest cards first, then smallest memory", () => {
  const gpus = [["A 80", 80], ["B 141", 141], ["C 192", 192], ["D 24", 24], ["E 16", 16]];
  const names = gpusThatFit(157, gpus).map((g) => [g.name, g.count]);
  assert.deepEqual(names, [["C 192", 1], ["A 80", 2], ["B 141", 2], ["D 24", 8]]);
});

test("70B BF16 on one GPU needs at least 157 GB", () => {
  const first = gpusThatFit(156.952790016)[0];
  assert.equal(first.count, 1);
  assert.equal(first.name, "NVIDIA B200 180GB");
});

test("rejects invalid input", () => {
  assert.throws(() => estimateVram(70, "bf16", 80, 1024, { overheadPercent: 150 }), /overhead/);
  assert.throws(() => estimateVram(0, "bf16", 80, 1024), /invalid/);
  assert.throws(() => estimateVram(70, "fp2", 80, 1024), /precision/);
});

test("catalog and constants are frozen", () => {
  assert.ok(Object.isFrozen(GPUS) && Object.isFrozen(PRESETS) && Object.isFrozen(PRECISION_BYTES));
  assert.equal(GPUS.length, 61);
});
