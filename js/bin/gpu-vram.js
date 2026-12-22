#!/usr/bin/env node
import { parseArgs } from "node:util";
import { createRequire } from "node:module";
import { PRECISION_BYTES, PRESETS, estimateVram, gpusThatFit } from "../index.js";

const { version } = createRequire(import.meta.url)("../package.json");
const presetNames = Object.keys(PRESETS).sort((a, b) => parseFloat(a) - parseFloat(b));

const HELP = `usage: gpu-vram [options]

Estimate the GPU memory an LLM needs for inference (decimal GB).

  --preset <size>     typical model size: ${presetNames.join(", ")} (default: 70B)
  --params <n>        billions of parameters (overrides the preset)
  --layers <n>        number of transformer layers (overrides the preset)
  --kv-dim <n>        KV heads x head size (overrides the preset)
  --precision <p>     ${Object.keys(PRECISION_BYTES).join(", ")} (default: bf16)
  --context <n>       context tokens (default: 8192)
  --batch <n>         concurrent sequences (default: 1)
  --overhead <pct>    runtime overhead in percent (default: 10)
  --top <n>           number of fitting GPUs to list (default: 5)
  --version           show the version
  --help              show this help

Guide: https://everxcloud.ai/en/guides/how-much-vram-for-an-llm?utm_source=npm&utm_medium=social&utm_campaign=vram-calculator`;

function fail(message) {
  process.stderr.write(`gpu-vram: ${message}\n`);
  return 2;
}

function main(argv) {
  let values;
  try {
    ({ values } = parseArgs({
      args: argv,
      options: {
        preset: { type: "string", default: "70B" },
        params: { type: "string" },
        layers: { type: "string" },
        "kv-dim": { type: "string" },
        precision: { type: "string", default: "bf16" },
        context: { type: "string", default: "8192" },
        batch: { type: "string", default: "1" },
        overhead: { type: "string", default: "10" },
        top: { type: "string", default: "5" },
        version: { type: "boolean" },
        help: { type: "boolean", short: "h" },
      },
    }));
  } catch (err) {
    return fail(err.message);
  }
  if (values.help) { process.stdout.write(`${HELP}\n`); return 0; }
  if (values.version) { process.stdout.write(`gpu-vram ${version}\n`); return 0; }
  if (!Object.hasOwn(PRESETS, values.preset)) return fail(`unknown preset "${values.preset}", use one of ${presetNames.join(", ")}`);
  if (!Object.hasOwn(PRECISION_BYTES, values.precision)) return fail(`unknown precision "${values.precision}"`);

  const num = (key, integer) => {
    const n = Number(values[key]);
    if (values[key] === undefined) return undefined;
    if (!Number.isFinite(n) || (integer && !Number.isInteger(n))) throw new RangeError(`--${key} must be a number`);
    return n;
  };
  let result, billions, context, batch;
  try {
    const [pb, pl, pk] = PRESETS[values.preset];
    billions = num("params") ?? pb;
    const layers = num("layers", true) ?? pl;
    const kvDim = num("kv-dim", true) ?? pk;
    context = num("context", true);
    batch = num("batch", true);
    result = estimateVram(billions, values.precision, layers, kvDim, {
      contextTokens: context, batch, overheadPercent: num("overhead"),
    });
  } catch (err) {
    return fail(err.message);
  }

  const gb = (n) => `${n.toFixed(1).padStart(8)} GB`;
  const out = [
    `${billions}B parameters, ${values.precision.toUpperCase()}, ${context} tokens, batch ${batch}`,
    `  Weights   ${gb(result.weightsGb)}`,
    `  KV cache  ${gb(result.kvCacheGb)}`,
    `  Overhead  ${gb(result.overheadGb)}`,
    `  Total     ${gb(result.totalGb)}`,
  ];
  const top = Math.max(Number.parseInt(values.top, 10) || 0, 0);
  const fits = gpusThatFit(result.totalGb).slice(0, top);
  if (fits.length) {
    out.push("GPUs that hold it:");
    for (const { name, vramGb, count } of fits) out.push(`  ${count} x ${name} (${count * vramGb} GB)`);
  } else {
    out.push("No GPU in the catalog holds it on 8 cards or fewer.");
  }
  process.stdout.write(`${out.join("\n")}\n`);
  return 0;
}

process.exitCode = main(process.argv.slice(2));
