"""Stage 7A-2: Compatibility & initialization verification for Moondream 2 0.5B INT4."""

import json
import torch
import moondream as md

from benchmark_utils import BENCH_DIR, get_ram_mb, get_sys_ram


def run_benchmark() -> dict:
    sys_before = get_sys_ram()
    ram_before = get_ram_mb()
    cuda_ok = torch.cuda.is_available()

    error = None
    try:
        # Attempt official local initialization for 0.5B
        md.vl(local=True, model="moondream-0.5b")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    out = {
        "model": "Moondream 2 0.5B INT4 (moondream SDK 2.6.1 / kestrel 0.9.1)",
        "license": "Apache 2.0 (for 0.5B/2B)",
        "runtime": "moondream + kestrel (requires CUDA / no official 0.5B INT4 ONNX on HF)",
        "download_cache_mb": 0.0,
        "load_time_s": None,
        "first_latency_s": None,
        "subsequent_avg_s": None,
        "avg_latency_s": None,
        "ram_before_mb": round(ram_before, 1),
        "ram_after_load_mb": None,
        "peak_ram_mb": round(get_ram_mb(), 1),
        "ram_after_cleanup_mb": round(get_ram_mb(), 1),
        "sys_before": sys_before,
        "sys_after_load": get_sys_ram(),
        "cpu_percent": 0.0,
        "cuda_available": cuda_ok,
        "init_error": error,
        "results": [],
    }
    (BENCH_DIR / "results_moondream.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Moondream 0.5B] Stopped candidate cleanly:", error)
    return out


if __name__ == "__main__":
    run_benchmark()
