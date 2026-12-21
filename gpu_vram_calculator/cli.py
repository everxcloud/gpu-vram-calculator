"""Command line entry point: `gpu-vram`."""
import argparse
import sys

from . import __version__
from .prices import cheapest_fit, fetch_pricing
from .vram import PRECISION_BYTES, PRESETS, estimate_vram, gpus_that_fit


def build_parser():
    parser = argparse.ArgumentParser(
        prog="gpu-vram",
        description="Estimate the GPU memory an LLM needs for inference (decimal GB).",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS, key=lambda k: float(k[:-1])), default="70B",
                        help="typical model size (default: 70B)")
    parser.add_argument("--params", type=float, help="billions of parameters (overrides the preset)")
    parser.add_argument("--layers", type=int, help="number of transformer layers (overrides the preset)")
    parser.add_argument("--kv-dim", type=int, help="KV heads x head size (overrides the preset)")
    parser.add_argument("--precision", choices=list(PRECISION_BYTES), default="bf16")
    parser.add_argument("--context", type=int, default=8192, help="context tokens (default: 8192)")
    parser.add_argument("--batch", type=int, default=1, help="concurrent sequences (default: 1)")
    parser.add_argument("--overhead", type=float, default=10.0, help="runtime overhead in percent (default: 10)")
    parser.add_argument("--top", type=int, default=5, help="number of fitting GPUs to list (default: 5)")
    parser.add_argument("--prices", action="store_true",
                        help="also look up the cheapest in-stock single GPU on everxcloud.ai/pricing.json")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    billions, layers, kv_dim = PRESETS[args.preset]
    billions = args.params if args.params is not None else billions
    layers = args.layers if args.layers is not None else layers
    kv_dim = args.kv_dim if args.kv_dim is not None else kv_dim
    try:
        result = estimate_vram(billions, args.precision, layers, kv_dim, args.context, args.batch, args.overhead)
    except ValueError as exc:
        print(f"gpu-vram: {exc}", file=sys.stderr)
        return 2

    print(f"{billions:g}B parameters, {args.precision.upper()}, {args.context} tokens, batch {args.batch}")
    print(f"  Weights   {result['weights_gb']:8.1f} GB")
    print(f"  KV cache  {result['kv_cache_gb']:8.1f} GB")
    print(f"  Overhead  {result['overhead_gb']:8.1f} GB")
    print(f"  Total     {result['total_gb']:8.1f} GB")
    fits = gpus_that_fit(result["total_gb"])[: max(args.top, 0)]
    if fits:
        print("GPUs that hold it:")
        for name, vram, count in fits:
            print(f"  {count} x {name} ({count * vram} GB)")
    else:
        print("No GPU in the catalog holds it on 8 cards or fewer.")

    if args.prices:
        try:
            data = fetch_pricing()
        except OSError as exc:
            print(f"gpu-vram: could not read live prices: {exc}", file=sys.stderr)
            return 1
        best = cheapest_fit(data, result["total_gb"])
        print(f"Cheapest single GPU in stock (pricing file updated {best['updated_at']}):")
        for tier in ("marketplace", "premium"):
            row = best[tier]
            print(f"  {tier.capitalize():<12}", "none in stock" if row is None else
                  f"{row['model']} {row['vram_gb']} GB, ${row['price']:.2f}/GPU-hour ({row['region']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
