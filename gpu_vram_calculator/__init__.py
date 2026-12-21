"""Estimate the GPU memory an LLM needs for inference and which GPUs can hold it."""
from .prices import PRICING_URL, cheapest_fit, fetch_pricing
from .vram import GPUS, PRECISION_BYTES, PRESETS, estimate_vram, gpus_that_fit, kv_cache_gb, weight_gb

__version__ = "0.1.0"

__all__ = [
    "GPUS",
    "PRECISION_BYTES",
    "PRESETS",
    "PRICING_URL",
    "cheapest_fit",
    "estimate_vram",
    "fetch_pricing",
    "gpus_that_fit",
    "kv_cache_gb",
    "weight_gb",
]
