/**
 * LLM inference memory estimate: weights + KV cache + runtime overhead, in decimal GB.
 *
 * Same formulas as the EverXCloud LLM VRAM calculator and the Python package gpu-vram-calculator:
 * https://everxcloud.ai/en/tools/llm-vram-calculator?utm_source=npm&utm_medium=package&utm_campaign=vram-calculator
 */

/** Bytes per parameter for each weight precision. */
export const PRECISION_BYTES = Object.freeze({ fp32: 4, bf16: 2, fp16: 2, fp8: 1, int8: 1, int4: 0.5 });

/**
 * Typical architecture for each size: [billions of parameters, layers, KV dimension per layer].
 * KV dimension = number of key/value heads x size of one head.
 */
export const PRESETS = Object.freeze({
  "7B": Object.freeze([7, 32, 4096]),
  "8B": Object.freeze([8, 32, 1024]),
  "13B": Object.freeze([13, 40, 5120]),
  "34B": Object.freeze([34, 48, 1024]),
  "70B": Object.freeze([70, 80, 1024]),
  "405B": Object.freeze([405, 126, 1024]),
});

/** Keys and values stored in BF16 / FP16. */
export const KV_CACHE_BYTES = 2;
export const GPU_COUNTS = Object.freeze([1, 2, 4, 8]);

/** GPU name and memory per GPU (GB), from the EverXCloud GPU catalog. */
export const GPUS = Object.freeze([
  Object.freeze(["NVIDIA RTX A2000 6GB", 6]),
  Object.freeze(["NVIDIA RTX A2000 12GB", 12]),
  Object.freeze(["NVIDIA A16 16GB", 16]),
  Object.freeze(["NVIDIA A2 16GB", 16]),
  Object.freeze(["NVIDIA RTX 2000 Ada 16GB", 16]),
  Object.freeze(["NVIDIA RTX A4000 16GB", 16]),
  Object.freeze(["NVIDIA RTX PRO 2000 Blackwell 16GB", 16]),
  Object.freeze(["NVIDIA Tesla P100 16GB", 16]),
  Object.freeze(["NVIDIA Tesla T4 16GB", 16]),
  Object.freeze(["NVIDIA Tesla V100 16GB", 16]),
  Object.freeze(["NVIDIA RTX 4000 Ada 20GB", 20]),
  Object.freeze(["NVIDIA RTX 4000 SFF Ada 20GB", 20]),
  Object.freeze(["NVIDIA RTX A4500 20GB", 20]),
  Object.freeze(["NVIDIA A10 24GB", 24]),
  Object.freeze(["NVIDIA A30 24GB", 24]),
  Object.freeze(["NVIDIA GeForce RTX 3090 24GB", 24]),
  Object.freeze(["NVIDIA GeForce RTX 3090 Ti 24GB", 24]),
  Object.freeze(["NVIDIA GeForce RTX 4090 24GB", 24]),
  Object.freeze(["NVIDIA GeForce RTX 4090 D 24GB", 24]),
  Object.freeze(["NVIDIA L4 24GB", 24]),
  Object.freeze(["NVIDIA Quadro RTX 6000 24GB", 24]),
  Object.freeze(["NVIDIA RTX 4500 Ada 24GB", 24]),
  Object.freeze(["NVIDIA RTX A5000 24GB", 24]),
  Object.freeze(["NVIDIA RTX A5500 24GB", 24]),
  Object.freeze(["NVIDIA RTX PRO 4000 Blackwell 24GB", 24]),
  Object.freeze(["NVIDIA RTX PRO 4000 Blackwell SFF 24GB", 24]),
  Object.freeze(["NVIDIA Tesla P40 24GB", 24]),
  Object.freeze(["NVIDIA TITAN RTX 24GB", 24]),
  Object.freeze(["NVIDIA GeForce RTX 5090 32GB", 32]),
  Object.freeze(["NVIDIA RTX 5000 Ada 32GB", 32]),
  Object.freeze(["NVIDIA RTX PRO 4500 Blackwell 32GB", 32]),
  Object.freeze(["NVIDIA Tesla V100 32GB", 32]),
  Object.freeze(["NVIDIA A100 PCIe 40GB", 40]),
  Object.freeze(["NVIDIA A100 SXM 40GB", 40]),
  Object.freeze(["NVIDIA A40 48GB", 48]),
  Object.freeze(["NVIDIA L40 48GB", 48]),
  Object.freeze(["NVIDIA L40S 48GB", 48]),
  Object.freeze(["NVIDIA Quadro RTX 8000 48GB", 48]),
  Object.freeze(["NVIDIA RTX 5880 Ada 48GB", 48]),
  Object.freeze(["NVIDIA RTX 6000 Ada 48GB", 48]),
  Object.freeze(["NVIDIA RTX A6000 48GB", 48]),
  Object.freeze(["NVIDIA RTX PRO 5000 Blackwell 48GB", 48]),
  Object.freeze(["NVIDIA RTX PRO 5000 Blackwell 72GB", 72]),
  Object.freeze(["NVIDIA A100 PCIe 80GB", 80]),
  Object.freeze(["NVIDIA A100 SXM 80GB", 80]),
  Object.freeze(["NVIDIA A800 PCIe 80GB", 80]),
  Object.freeze(["NVIDIA H100 PCIe 80GB", 80]),
  Object.freeze(["NVIDIA H100 SXM 80GB", 80]),
  Object.freeze(["NVIDIA H100 NVL 94GB", 94]),
  Object.freeze(["Google TPU v5p", 95]),
  Object.freeze(["NVIDIA GH200", 96]),
  Object.freeze(["NVIDIA RTX PRO 6000 Blackwell 96GB", 96]),
  Object.freeze(["NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB", 96]),
  Object.freeze(["NVIDIA H200 141GB", 141]),
  Object.freeze(["NVIDIA H200 NVL 141GB", 141]),
  Object.freeze(["NVIDIA B200 180GB", 180]),
  Object.freeze(["NVIDIA GB200 NVL", 186]),
  Object.freeze(["AMD Instinct MI300X 192GB", 192]),
  Object.freeze(["AMD Instinct MI325X 256GB", 256]),
  Object.freeze(["NVIDIA B300 288GB", 288]),
  Object.freeze(["NVIDIA GB300 NVL", 288])
,
]);

/** Weights: billions of parameters x bytes per parameter = decimal GB. */
export function weightGb(billions, bytesPerParameter) {
  return billions * bytesPerParameter;
}

/** KV cache: 2 (keys and values) x layers x KV dimension x context tokens x batch x bytes. */
export function kvCacheGb(layers, kvDim, contextTokens, batch, bytesPerValue = KV_CACHE_BYTES) {
  return (2 * layers * kvDim * contextTokens * batch * bytesPerValue) / 1e9;
}

/** Return weights, KV cache, overhead and total in decimal GB. */
export function estimateVram(billions, precision, layers, kvDim, options = {}) {
  const { contextTokens = 8192, batch = 1, overheadPercent = 10 } = options;
  const valid = (n) => typeof n === "number" && Number.isFinite(n);
  if (![billions, layers, kvDim, contextTokens, batch, overheadPercent].every(valid)
      || billions <= 0 || layers < 1 || kvDim < 1 || contextTokens < 0 || batch < 1) {
    throw new RangeError("invalid model size, layers, KV dimension, context or batch");
  }
  if (!(overheadPercent >= 0 && overheadPercent <= 100)) {
    throw new RangeError("overhead must be between 0 and 100 percent");
  }
  if (!Object.hasOwn(PRECISION_BYTES, precision)) {
    throw new RangeError(`unknown precision "${precision}", use one of ${Object.keys(PRECISION_BYTES).join(", ")}`);
  }
  const weightsGb = weightGb(billions, PRECISION_BYTES[precision]);
  const kv = kvCacheGb(layers, kvDim, contextTokens, batch);
  const overheadGb = ((weightsGb + kv) * overheadPercent) / 100;
  return { weightsGb, kvCacheGb: kv, overheadGb, totalGb: weightsGb + kv + overheadGb };
}

/** GPUs whose 1, 2, 4 or 8 cards hold totalGb, fewest cards first, then smallest memory, then name. */
export function gpusThatFit(totalGb, gpus = GPUS) {
  const fits = [];
  for (const [name, vramGb] of gpus) {
    const count = GPU_COUNTS.find((n) => n * vramGb >= totalGb);
    if (count !== undefined) fits.push({ name, vramGb, count });
  }
  return fits.sort((a, b) => a.count - b.count || a.vramGb - b.vramGb || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}
