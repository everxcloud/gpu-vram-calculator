# GPU VRAM calculator for LLMs

Estimate how much GPU memory a large language model needs for inference, and which GPUs can hold it alone or in 2, 4 or 8 cards. Plain JavaScript with TypeScript types, no dependencies, MIT licensed. Same formulas as the Python package [gpu-vram-calculator](https://pypi.org/project/gpu-vram-calculator/).

For the reasoning behind the numbers (weights, KV cache, quantization) and worked examples up to 405B, read the guide [How much VRAM do you need for an LLM?](https://everxcloud.ai/en/guides/how-much-vram-for-an-llm?utm_source=npm&utm_medium=parasite&utm_campaign=ps-vram-llama-70b)

## Install

```bash
npm install @everxcloud/gpu-vram-calculator
```

Or run the command line tool without installing:

```bash
npx @everxcloud/gpu-vram-calculator --preset 70B --precision bf16 --context 8192
```

## Example

```js
import { estimateVram, gpusThatFit, PRESETS } from "@everxcloud/gpu-vram-calculator";

const [billions, layers, kvDim] = PRESETS["70B"];
const result = estimateVram(billions, "bf16", layers, kvDim, { contextTokens: 8192, batch: 1, overheadPercent: 10 });
console.log(result.totalGb.toFixed(1)); // 157.0
console.log(gpusThatFit(result.totalGb).slice(0, 3)); // [{ name: "NVIDIA B200 180GB", vramGb: 180, count: 1 }, ...]
```

```text
$ gpu-vram --preset 70B
70B parameters, BF16, 8192 tokens, batch 1
  Weights      140.0 GB
  KV cache       2.7 GB
  Overhead      14.3 GB
  Total        157.0 GB
GPUs that hold it:
  1 x NVIDIA B200 180GB (180 GB)
  ...
```

## Formulas

- Weights (GB) = billions of parameters x bytes per parameter: 4 in FP32, 2 in BF16/FP16, 1 in FP8/INT8, 0.5 in INT4.
- KV cache (GB) = 2 x layers x KV dimension x context tokens x batch x 2 bytes / 10^9. The KV dimension is the number of key/value heads x the size of one head.
- Total (GB) = (weights + KV cache) x (1 + overhead %), the overhead covering activations and runtime buffers.

These are planning estimates: real usage depends on the architecture, the inference engine and quantization metadata.

## Online version

An interactive version with the full GPU catalog is available on EverXCloud: https://everxcloud.ai/en/tools/llm-vram-calculator?utm_source=npm&utm_medium=readme&utm_campaign=vram-calculator

EverXCloud is a US spot exchange for renting cloud GPUs by the hour.
