"""Cheapest in-stock EverXCloud GPU that holds a given amount of memory.

Reads https://everxcloud.ai/pricing.json. Marketplace and Premium are separate price
spaces and are returned apart, never merged. Prices are USD per GPU-hour.
"""
import json
import urllib.request

PRICING_URL = "https://everxcloud.ai/pricing.json"


def fetch_pricing(url=PRICING_URL, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "gpu-vram-calculator"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def cheapest_fit(data, needed_gb):
    """Per tier, the cheapest in-stock on-demand full-GPU offer with at least needed_gb on one card.

    Spot (interruptible) rows are skipped: they can be stopped at any time, so they are not
    comparable with on-demand prices.
    """
    best = {"marketplace": None, "premium": None}
    for offer in data.get("offers", []):
        tier = offer.get("tier")
        vram = offer.get("vram_gb")
        price = offer.get("price_usd_per_gpu_hour")
        if tier not in best or offer.get("kind") != "full_gpu" or not vram or price is None:
            continue
        if offer.get("pricing_type", "on-demand") == "spot":
            continue
        if offer.get("availability") != "in_stock" or vram < needed_gb:
            continue
        if best[tier] is None or price < best[tier]["price"]:
            best[tier] = {"model": offer["model"], "vram_gb": vram, "price": price, "region": offer.get("region")}
    return {"updated_at": data.get("updated_at"), **best}


if __name__ == "__main__":
    import sys

    need = float(sys.argv[1]) if len(sys.argv) > 1 else 80
    result = cheapest_fit(fetch_pricing(), need)
    print(f"Pricing file updated {result['updated_at']}; one GPU with at least {need:g} GB")
    for tier in ("marketplace", "premium"):
        row = result[tier]
        print(f"  {tier.capitalize():<12}", "none in stock" if row is None else
              f"{row['model']} {row['vram_gb']} GB, ${row['price']:.2f}/GPU-hour ({row['region']})")
