<p align="center">
  <a href="https://everxcloud.ai/?utm_source=github&utm_medium=social&utm_campaign=brand">
    <picture><p align="center">
  <a href="https://everxcloud.ai/?utm_source=github&utm_medium=social&utm_campaign=brand">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everxcloud/gpu-vram-calculator/main/assets/brand/everxcloud-logo-on-dark.png">
      <img src="https://raw.githubusercontent.com/everxcloud/gpu-vram-calculator/main/assets/brand/everxcloud-logo-on-light.png" alt="EverXCloud: Every GPU. One provider." width="420">
    </picture>
  </a>
</p>

# GPU VRAM calculator for LLMs

Estimate how much GPU memory a large language model needs for inference, and which GPUs can hold it alone or in 2, 4 or 8 cards. Pure Python, no dependencies, MIT licensed.

For the reasoning behind the numbers (weights, KV cache, quantization) and worked examples up to 405B, read the guide [How much VRAM do you need for an LLM?](https://everxcloud.ai/en/guides/how-much-vram-for-an-llm?utm_source=pypi&utm_medium=parasite&utm_campaign=ps-vram-llama-70b)

## Install

```bash
pip install gpu-vram-calculator
```

A JavaScript version with the same formulas is on npm (`npm install @everxcloud/gpu-vram-calculator`); its source is in [`js/`](js/).

## Example

```bash
gpu-vram --preset 70B --precision bf16 --context 8192
```

```python
from gpu_vram_calculator import estimate_vram, gpus_that_fit, PRESETS

billions, layers, kv_dim = PRESETS["70B"]
result = estimate_vram(billions, "bf16", layers, kv_dim, context_tokens=8192, batch=1, overhead_percent=10)
print(round(result["total_gb"], 1))   # 157.0
print(gpus_that_fit(result["total_gb"])[:3])
```

## Formulas

- Weights (GB) = billions of parameters x bytes per parameter: 4 in FP32, 2 in BF16/FP16, 1 in FP8/INT8, 0.5 in INT4.
- KV cache (GB) = 2 x layers x KV dimension x context tokens x batch x 2 bytes / 10^9. The KV dimension is the number of key/value heads x the size of one head.
- Total (GB) = (weights + KV cache) x (1 + overhead %), the overhead covering activations and runtime buffers.

These are planning estimates: real usage depends on the architecture, the inference engine and quantization metadata.

## Live prices

`gpu_vram_calculator/prices.py` reads https://everxcloud.ai/pricing.json and returns the cheapest in-stock, on-demand single GPU with enough memory. Marketplace and Premium are two separate price spaces and are reported apart.

```bash
python -m gpu_vram_calculator.prices 141   # one GPU with at least 141 GB
gpu-vram --preset 70B --prices              # estimate, then live prices
```

Snapshot read on 2027-01-01 (pricing file updated 2027-01-01 03:33 UTC), lowest in-stock on-demand price per GPU-hour for a 1-GPU server (spot rows excluded; multi-GPU servers can cost less per GPU):

| Memory needed on one GPU | Marketplace | Premium |
|---|---|---|
| 48 GB | RTX PRO 6000 Blackwell Server Edition 96 GB, $1.29 | RTX 6000 Ada 48 GB, $0.82 |
| 80 GB | RTX PRO 6000 Blackwell Server Edition 96 GB, $1.29 | A100 SXM 80 GB, $1.49 (Asia-Pacific, 8-GPU server) |
| 141 GB | Premium only today | H200 NVL 141 GB, $2.75 |
| 288 GB | B300 288 GB, $7.50 (whole 8-GPU server, Asia-Pacific) | B300 288 GB, Premium: $13.66 (1-GPU server), $9.00 per GPU (8-GPU server) |

Prices change within minutes; the file is the source of truth. Current terms: https://everxcloud.ai/en/pricing

Rent a card that fits, prices as shown on each card page on 2027-01-01: [RTX 4090 24GB from $0.66/hr](https://everxcloud.ai/en/gpu/rtx-4090-24gb?utm_source=github&utm_medium=social&utm_campaign=vram-calculator) · [RTX PRO 6000 96GB from $1.29/hr](https://everxcloud.ai/en/gpu/rtx-pro-6000-96gb?utm_source=github&utm_medium=social&utm_campaign=vram-calculator) · [H100 SXM 80GB, Premium from $4.80/hr](https://everxcloud.ai/en/gpu/h100-sxm-80gb?utm_source=github&utm_medium=social&utm_campaign=vram-calculator) · [H200 141GB from $7.80/hr](https://everxcloud.ai/en/gpu/h200-141gb?utm_source=github&utm_medium=social&utm_campaign=vram-calculator). New accounts get $5 free credit.

## Tests

```bash
pip install -e . pytest
python -m pytest
```

## Online version

An interactive version with the full GPU catalog and live rental prices is available on EverXCloud: https://everxcloud.ai/en/tools/llm-vram-calculator?utm_source=github&utm_medium=social&utm_campaign=vram-calculator

EverXCloud is a US spot exchange for renting cloud GPUs by the hour.
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everxcloud/gpu-vram-calculator/main/assets/brand/everxcloud-logo-on-dark.png">
      <img src="https://raw.githubusercontent.com/everxcloud/gpu-vram-calculator/main/assets/brand/everxcloud-logo-on-light.png" alt="EverXCloud: Every GPU. One provider." width="420">
    </picture>
  </a>
</p>

# GPU VRAM calculator for LLMs

Estimate how much GPU memory a large language model needs for inference, and which GPUs can hold it alone or in 2, 4 or 8 cards. Pure Python, no dependencies, MIT licensed.

For the reasoning behind the numbers (weights, KV cache, quantization) and worked examples up to 405B, read the guide [How much VRAM do you need for an LLM?](https://everxcloud.ai/en/guides/how-much-vram-for-an-llm?utm_source=pypi&utm_medium=parasite&utm_campaign=ps-vram-llama-70b)

## Install

```bash
pip install gpu-vram-calculator
```

A JavaScript version with the same formulas is on npm (`npm install @everxcloud/gpu-vram-calculator`); its source is in [`js/`](js/).

## Example

```bash
gpu-vram --preset 70B --precision bf16 --context 8192
```

```python
from gpu_vram_calculator import estimate_vram, gpus_that_fit, PRESETS

billions, layers, kv_dim = PRESETS["70B"]
result = estimate_vram(billions, "bf16", layers, kv_dim, context_tokens=8192, batch=1, overhead_percent=10)
print(round(result["total_gb"], 1))   # 157.0
print(gpus_that_fit(result["total_gb"])[:3])
```

## Formulas

- Weights (GB) = billions of parameters x bytes per parameter: 4 in FP32, 2 in BF16/FP16, 1 in FP8/INT8, 0.5 in INT4.
- KV cache (GB) = 2 x layers x KV dimension x context tokens x batch x 2 bytes / 10^9. The KV dimension is the number of key/value heads x the size of one head.
- Total (GB) = (weights + KV cache) x (1 + overhead %), the overhead covering activations and runtime buffers.

These are planning estimates: real usage depends on the architecture, the inference engine and quantization metadata.

## Live prices

`gpu_vram_calculator/prices.py` reads https://everxcloud.ai/pricing.json and returns the cheapest in-stock, on-demand single GPU with enough memory. Marketplace and Premium are two separate price spaces and are reported apart.

```bash
python -m gpu_vram_calculator.prices 141   # one GPU with at least 141 GB
gpu-vram --preset 70B --prices              # estimate, then live prices
```

Snapshot read on 2027-01-01 (pricing file updated 2027-01-01 03:33 UTC), lowest in-stock on-demand price per GPU-hour for a 1-GPU server (spot rows excluded; multi-GPU servers can cost less per GPU):

| Memory needed on one GPU | Marketplace | Premium |
|---|---|---|
| 48 GB | RTX PRO 6000 Blackwell Server Edition 96 GB, $1.29 | RTX 6000 Ada 48 GB, $0.82 |
| 80 GB | RTX PRO 6000 Blackwell Server Edition 96 GB, $1.29 | A100 SXM 80 GB, $1.49 (Asia-Pacific, 8-GPU server) |
| 141 GB | Premium only today | H200 NVL 141 GB, $2.75 |
| 288 GB | B300 288 GB, $7.50 (whole 8-GPU server, Asia-Pacific) | B300 288 GB, Premium: $13.66 (1-GPU server), $9.00 per GPU (8-GPU server) |

Prices change within minutes; the file is the source of truth. Current terms: https://everxcloud.ai/en/pricing

## Tests

```bash
pip install -e . pytest
python -m pytest
```

## Online version

An interactive version with the full GPU catalog and live rental prices is available on EverXCloud: https://everxcloud.ai/en/tools/llm-vram-calculator?utm_source=github&utm_medium=social&utm_campaign=vram-calculator

EverXCloud is a US spot exchange for renting cloud GPUs by the hour.
