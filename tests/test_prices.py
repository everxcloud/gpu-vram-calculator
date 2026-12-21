from gpu_vram_calculator.prices import cheapest_fit

DATA = {"updated_at": "t", "offers": [
    {"tier": "marketplace", "kind": "full_gpu", "model": "H100 SXM", "vram_gb": 80, "availability": "in_stock", "price_usd_per_gpu_hour": 4.3, "region": "EU"},
    {"tier": "marketplace", "kind": "full_gpu", "model": "A10", "vram_gb": 24, "availability": "in_stock", "price_usd_per_gpu_hour": 1.55, "region": "US"},
    {"tier": "marketplace", "kind": "full_gpu", "model": "RTX 4090", "vram_gb": 24, "availability": "out_of_stock", "price_usd_per_gpu_hour": 0.35, "region": "EU"},
    {"tier": "premium", "kind": "full_gpu", "model": "H100 SXM", "vram_gb": 80, "availability": "in_stock", "price_usd_per_gpu_hour": 3.66, "region": "-"},
]}


def test_tiers_stay_apart():
    r = cheapest_fit(DATA, 80)
    assert r["marketplace"]["price"] == 4.3 and r["premium"]["price"] == 3.66


def test_skips_out_of_stock_and_small_cards():
    assert cheapest_fit(DATA, 24)["marketplace"]["model"] == "A10"
    assert cheapest_fit(DATA, 141)["marketplace"] is None


def test_skips_spot_rows():
    data = {"updated_at": "t", "offers": DATA["offers"] + [
        {"tier": "marketplace", "kind": "full_gpu", "model": "H100 SXM", "vram_gb": 80, "availability": "in_stock",
         "pricing_type": "spot", "price_usd_per_gpu_hour": 1.0, "region": "EU"},
    ]}
    assert cheapest_fit(data, 80)["marketplace"]["price"] == 4.3
