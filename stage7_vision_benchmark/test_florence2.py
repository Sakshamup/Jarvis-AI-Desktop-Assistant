"""Stage 7A-2: Standalone CPU benchmark for microsoft/Florence-2-base-ft."""

import gc
import json
import os
import time

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from benchmark_utils import (
    BENCH_DIR,
    CACHE_DIR,
    check_memory_safety,
    get_dataset,
    get_ram_mb,
    get_sys_ram,
)

MODEL_ID = "microsoft/Florence-2-base-ft"


def _dir_size_mb(path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return round(total / (1024 * 1024), 2)


def run_benchmark() -> dict:
    check_memory_safety(0.8)
    sys_before = get_sys_ram()
    ram_before = get_ram_mb()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, trust_remote_code=True, cache_dir=str(CACHE_DIR)
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        cache_dir=str(CACHE_DIR),
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    load_s = round(time.perf_counter() - t_load0, 2)
    ram_after_load = get_ram_mb()
    sys_after_load = get_sys_ram()

    results = []
    peak_ram = ram_after_load

    for item in get_dataset():
        check_memory_safety(0.5)
        img = item["builder"]()
        # Florence-2-base-ft is task-prompted (does not take free-form chat questions reliably;
        # <MORE_DETAILED_CAPTION> + <OCR> is its standard visual understanding mode).
        prompt = "<MORE_DETAILED_CAPTION>"
        t0 = time.perf_counter()
        error = None
        answer = ""
        try:
            inputs = processor(text=prompt, images=img, return_tensors="pt")
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=150,
                    num_beams=1,
                    do_sample=False,
                    use_cache=False,
                )
            answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            del inputs, generated_ids
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        finally:
            img.close()
            del img
            gc.collect()

        latency_s = round(time.perf_counter() - t0, 3)
        cur_ram = get_ram_mb()
        peak_ram = max(peak_ram, cur_ram)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "prompt_used": prompt,
            "ground_truth": item["ground_truth"],
            "answer": answer,
            "latency_s": latency_s,
            "ram_mb": round(cur_ram, 1),
            "error": error,
        })
        print(f"[Florence-2] {item['id']}: {latency_s}s | RAM={cur_ram:.1f}MB | {answer[:90]}")

    cpu_pct = proc.cpu_percent(interval=None)
    del model, processor
    gc.collect()
    ram_after_cleanup = get_ram_mb()

    latencies = [r["latency_s"] for r in results if r["error"] is None]
    out = {
        "model": MODEL_ID,
        "license": "MIT",
        "runtime": "PyTorch CPU (transformers trust_remote_code)",
        "download_cache_mb": _dir_size_mb(CACHE_DIR / "models--microsoft--Florence-2-base-ft"),
        "load_time_s": load_s,
        "first_latency_s": latencies[0] if latencies else None,
        "subsequent_avg_s": round(sum(latencies[1:]) / len(latencies[1:]), 3) if len(latencies) > 1 else None,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "ram_before_mb": round(ram_before, 1),
        "ram_after_load_mb": round(ram_after_load, 1),
        "peak_ram_mb": round(peak_ram, 1),
        "ram_after_cleanup_mb": round(ram_after_cleanup, 1),
        "sys_before": sys_before,
        "sys_after_load": sys_after_load,
        "cpu_percent": round(cpu_pct, 1),
        "results": results,
    }
    (BENCH_DIR / "results_florence2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_benchmark()
