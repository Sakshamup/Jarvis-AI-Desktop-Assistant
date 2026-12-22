"""Stage 7A-3: Standalone Florence-2-base-ft CPU Optimization Experiments."""

import gc
import json
import os
import subprocess
import sys
import time

import psutil
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from benchmark_utils import (
    BENCH_DIR,
    CACHE_DIR,
    check_memory_safety,
    get_dataset,
    get_ram_mb,
    get_sys_ram,
)
from generate_report import score_answer

MODEL_ID = "microsoft/Florence-2-base-ft"


def fast_greedy_kv(model, processor, inp, max_new_tokens: int = 90) -> str:
    """Manual greedy decode with KV-cache enabled (bypasses transformers 4.57.6 DynamicCache bug)."""
    with torch.inference_mode():
        img_feats = model._encode_image(inp["pixel_values"])
        txt_embeds = model.get_input_embeddings()(inp["input_ids"])
        inputs_embeds, attention_mask = model._merge_input_ids_with_image_features(
            img_feats, txt_embeds
        )
        enc_out = model.language_model.get_encoder()(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True
        )
        dec_id = torch.tensor([[model.config.text_config.decoder_start_token_id]], dtype=torch.long)
        eos_id = model.config.text_config.eos_token_id
        past = None
        gen = []
        for _ in range(max_new_tokens):
            out = model.language_model(
                decoder_input_ids=dec_id,
                encoder_outputs=enc_out,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            next_id = int(out.logits[0, -1, :].argmax())
            if next_id == eos_id:
                break
            gen.append(next_id)
            past = out.past_key_values
            dec_id = torch.tensor([[next_id]], dtype=torch.long)
        return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


def run_one_experiment(cfg: dict) -> dict:
    check_memory_safety(0.8)
    threads = cfg.get("threads", 4)
    torch.set_num_threads(threads)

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
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    if cfg.get("quantize_int8", False):
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    load_s = round(time.perf_counter() - t_load0, 2)
    ram_after_load = get_ram_mb()
    sys_after_load = get_sys_ram()

    peak_ram = ram_after_load
    results = []
    resize_w = cfg.get("resize_width")
    max_tok = cfg.get("max_new_tokens", 90)
    use_kv = cfg.get("use_kv_cache", True)

    for item in get_dataset():
        check_memory_safety(0.5)
        img = item["builder"]()
        if resize_w and resize_w < img.width:
            new_h = max(1, int(img.height * (resize_w / img.width)))
            resized = img.resize((resize_w, new_h), Image.Resampling.LANCZOS)
            img.close()
            img = resized

        t0 = time.perf_counter()
        error = None
        answer = ""
        try:
            inp = processor(text="<MORE_DETAILED_CAPTION>", images=img, return_tensors="pt")
            if use_kv:
                answer = fast_greedy_kv(model, processor, inp, max_new_tokens=max_tok)
            else:
                with torch.inference_mode():
                    out_ids = model.generate(
                        input_ids=inp["input_ids"],
                        pixel_values=inp["pixel_values"],
                        max_new_tokens=max_tok,
                        num_beams=1,
                        do_sample=False,
                        use_cache=False,
                    )
                answer = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
                del out_ids
            del inp
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        finally:
            img.close()
            del img
            gc.collect()

        latency_s = round(time.perf_counter() - t0, 3)
        cur_ram = get_ram_mb()
        peak_ram = max(peak_ram, cur_ram)
        sc, hal, note = score_answer(item, {"answer": answer, "error": error})
        results.append({
            "id": item["id"],
            "category": item["category"],
            "latency_s": latency_s,
            "ram_mb": round(cur_ram, 1),
            "score": sc,
            "hallucination": hal,
            "note": note,
            "answer": answer,
            "error": error,
        })
        print(f"[{cfg['name']}] {item['id']}: {latency_s}s | score={sc}/5 | RAM={cur_ram:.1f}MB")

    cpu_pct = proc.cpu_percent(interval=None)
    del model, processor
    gc.collect()

    latencies = [r["latency_s"] for r in results if r["error"] is None]
    cats = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r["score"])

    return {
        "name": cfg["name"],
        "config": cfg,
        "load_time_s": load_s,
        "first_latency_s": latencies[0] if latencies else None,
        "subsequent_avg_s": round(sum(latencies[1:]) / len(latencies[1:]), 3) if len(latencies) > 1 else None,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "ram_before_mb": round(ram_before, 1),
        "ram_after_load_mb": round(ram_after_load, 1),
        "peak_ram_mb": round(peak_ram, 1),
        "ram_after_cleanup_mb": round(get_ram_mb(), 1),
        "sys_before": sys_before,
        "sys_after_load": sys_after_load,
        "cpu_percent": round(cpu_pct, 1),
        "cat_scores": {k: round(sum(v) / len(v), 2) for k, v in cats.items()},
        "overall_score": round(sum(r["score"] for r in results) / len(results), 2),
        "hallucinations": sum(r["hallucination"] for r in results),
        "failures": sum(1 for r in results if r["error"] or not r["answer"]),
        "results": results,
    }


EXPERIMENTS = [
    {"name": "ExpA1_kv_cache_90tok", "use_kv_cache": True, "max_new_tokens": 90, "threads": 4},
    {"name": "ExpA2_nocache_90tok", "use_kv_cache": False, "max_new_tokens": 90, "threads": 4},
    {"name": "ExpB_resize_480w", "use_kv_cache": True, "max_new_tokens": 90, "resize_width": 480, "threads": 4},
    {"name": "ExpC_threads_2", "use_kv_cache": True, "max_new_tokens": 90, "threads": 2},
    {"name": "ExpC_threads_6", "use_kv_cache": True, "max_new_tokens": 90, "threads": 6},
    {"name": "ExpD_int8_dynamic", "use_kv_cache": True, "max_new_tokens": 90, "threads": 4, "quantize_int8": True},
]


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--all":
        all_out = []
        for cfg in EXPERIMENTS:
            out_file = BENCH_DIR / f"opt_{cfg['name']}.json"
            print(f"\n>>> Running {cfg['name']} in isolated subprocess <<<")
            subprocess.run(
                [sys.executable, __file__, cfg["name"]],
                cwd=str(BENCH_DIR),
                check=True,
            )
            all_out.append(json.loads(out_file.read_text(encoding="utf-8")))
        (BENCH_DIR / "results_stage7a3_all.json").write_text(
            json.dumps(all_out, indent=2), encoding="utf-8"
        )
        return

    target = sys.argv[1] if len(sys.argv) > 1 else EXPERIMENTS[0]["name"]
    cfg = next(c for c in EXPERIMENTS if c["name"] == target)
    res = run_one_experiment(cfg)
    (BENCH_DIR / f"opt_{cfg['name']}.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
