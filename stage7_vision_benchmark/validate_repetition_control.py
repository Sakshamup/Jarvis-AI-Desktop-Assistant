"""Stage 7A-3.1: Validate Florence-2 no_repeat_ngram_size=3 in manual KV-cache greedy decoder."""

import gc
import json
import os
import subprocess
import sys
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
from generate_report import score_answer

MODEL_ID = "microsoft/Florence-2-base-ft"


def _banned_next_tokens(gen: list[int], ngram_size: int) -> list[int]:
    """Return token IDs that would recreate an existing n-gram in `gen`."""
    if ngram_size <= 0 or len(gen) < ngram_size - 1:
        return []
    prefix_len = ngram_size - 1
    cur_prefix = tuple(gen[-prefix_len:])
    banned = []
    for i in range(len(gen) - ngram_size + 1):
        if tuple(gen[i : i + prefix_len]) == cur_prefix:
            banned.append(gen[i + prefix_len])
    return banned


def count_repeated_trigrams(token_ids: list[int]) -> int:
    """Count how many repeated 3-token sequences appear in `token_ids`."""
    if len(token_ids) < 3:
        return 0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(trigrams) - len(set(trigrams))


def fast_greedy_kv(
    model,
    processor,
    inp,
    max_new_tokens: int = 90,
    no_repeat_ngram_size: int = 0,
) -> tuple[str, list[int]]:
    """Manual greedy KV-cache decode with optional token-level n-gram repetition prevention."""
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
        gen: list[int] = []

        for _ in range(max_new_tokens):
            out = model.language_model(
                decoder_input_ids=dec_id,
                encoder_outputs=enc_out,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            raw_logits = out.logits[0, -1, :]
            banned = _banned_next_tokens(gen, no_repeat_ngram_size)
            if banned:
                scores = raw_logits.clone()
                scores[banned] = -float("inf")
                if torch.isneginf(scores).all():
                    next_id = int(raw_logits.argmax())
                else:
                    next_id = int(scores.argmax())
            else:
                next_id = int(raw_logits.argmax())

            if next_id == eos_id:
                break
            gen.append(next_id)
            past = out.past_key_values
            dec_id = torch.tensor([[next_id]], dtype=torch.long)

        text = processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return text, gen


def run_config(name: str, no_repeat_ngram_size: int) -> dict:
    check_memory_safety(0.8)
    torch.set_num_threads(6)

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
    load_s = round(time.perf_counter() - t_load0, 2)
    ram_after_load = get_ram_mb()
    peak_ram = ram_after_load

    results = []
    for item in get_dataset():
        check_memory_safety(0.5)
        img = item["builder"]()
        t0 = time.perf_counter()
        error = None
        answer = ""
        gen_ids: list[int] = []
        try:
            inp = processor(text="<MORE_DETAILED_CAPTION>", images=img, return_tensors="pt")
            answer, gen_ids = fast_greedy_kv(
                model,
                processor,
                inp,
                max_new_tokens=90,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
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
        rep_tri = count_repeated_trigrams(gen_ids)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "latency_s": latency_s,
            "ram_mb": round(cur_ram, 1),
            "score": sc,
            "hallucination": hal,
            "repeated_trigrams": rep_tri,
            "note": note,
            "answer": answer,
            "error": error,
        })
        print(
            f"[{name}] {item['id']}: {latency_s}s | score={sc}/5 | "
            f"rep_tri={rep_tri} | RAM={cur_ram:.1f}MB"
        )

    cpu_pct = proc.cpu_percent(interval=None)
    del model, processor
    gc.collect()

    latencies = [r["latency_s"] for r in results if r["error"] is None]
    cats = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r["score"])

    return {
        "name": name,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "threads": 6,
        "max_new_tokens": 90,
        "load_time_s": load_s,
        "first_latency_s": latencies[0] if latencies else None,
        "subsequent_avg_s": round(sum(latencies[1:]) / len(latencies[1:]), 3) if len(latencies) > 1 else None,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "ram_before_mb": round(ram_before, 1),
        "ram_after_load_mb": round(ram_after_load, 1),
        "peak_ram_mb": round(peak_ram, 1),
        "ram_after_cleanup_mb": round(get_ram_mb(), 1),
        "sys_before": sys_before,
        "cpu_percent": round(cpu_pct, 1),
        "cat_scores": {k: round(sum(v) / len(v), 2) for k, v in cats.items()},
        "overall_score": round(sum(r["score"] for r in results) / len(results), 2),
        "hallucinations": sum(r["hallucination"] for r in results),
        "failures": sum(1 for r in results if r["error"] or not r["answer"]),
        "total_repeated_trigrams": sum(r["repeated_trigrams"] for r in results),
        "results": results,
    }


def write_report(res_a: dict, res_b: dict) -> None:
    b1_a = next(r for r in res_a["results"] if r["id"] == "B1_water_cycle")
    b1_b = next(r for r in res_b["results"] if r["id"] == "B1_water_cycle")

    rec = (
        "Accuracy recovered: proceed to integration planning."
        if res_b["overall_score"] >= 3.8 and res_b["failures"] == 0
        else "Accuracy not recovered: investigate other decoding and prompting issues."
    )

    lines = [
        "# Stage 7A-3.1 — Florence-2 Repetition Control Validation Report",
        "",
        "## 1. Implementation Approach",
        "- Added token-level `no_repeat_ngram_size=3` masking inside `fast_greedy_kv()` in `validate_repetition_control.py`.",
        "- Before `argmax` at each step (`len(gen) >= 2`), all tokens that would complete an already-seen 3-token sequence are masked to `-inf` on a cloned logit vector (`raw_logits.clone()`), with an all-masked fallback guard.",
        "- Both configurations ran sequentially in isolated subprocesses (`threads=6`, `FP32`, `640x420`, `max_new_tokens=90`, `use_cache=True`).",
        "",
        "## 2. Controlled Comparison (A vs. B)",
        "",
        "| Metric | Config A (`no_repeat_ngram_size=0`) | Config B (`no_repeat_ngram_size=3`) |",
        "| :--- | :--- | :--- |",
        f"| First Inference Latency | {res_a['first_latency_s']} s | {res_b['first_latency_s']} s |",
        f"| Subsequent Avg Latency | {res_a['subsequent_avg_s']} s | {res_b['subsequent_avg_s']} s |",
        f"| Overall Avg Latency | **{res_a['avg_latency_s']} s** | **{res_b['avg_latency_s']} s** |",
        f"| Peak Process RAM | {res_a['peak_ram_mb']} MB | {res_b['peak_ram_mb']} MB |",
        f"| CPU Utilization | {res_a['cpu_percent']}% | {res_b['cpu_percent']}% |",
        f"| Overall Accuracy | **{res_a['overall_score']} / 5** | **{res_b['overall_score']} / 5** |",
        f"| Hallucination Count | {res_a['hallucinations']} | {res_b['hallucinations']} |",
        f"| Failed Outputs | {res_a['failures']} | {res_b['failures']} |",
        f"| Total Repeated Trigrams | {res_a['total_repeated_trigrams']} | {res_b['total_repeated_trigrams']} |",
        "",
        "## 3. Accuracy by Category",
        "",
        "| Category | Config A (`ngram=0`) | Config B (`ngram=3`) |",
        "| :--- | :--- | :--- |",
    ]
    for cat in ("A_Photographs", "B_Illustrations", "C_Icons_UI", "D_Diagrams"):
        lines.append(
            f"| {cat} | {res_a['cat_scores'].get(cat, 0)} / 5 | {res_b['cat_scores'].get(cat, 0)} / 5 |"
        )

    lines += [
        "",
        "## 4. Changed Output Comparison (`B1_water_cycle` & Any Differences)",
        f"- **`B1_water_cycle` (Config A, score {b1_a['score']}/5, rep_trigrams={b1_a['repeated_trigrams']}):** `{b1_a['answer']}`",
        f"- **`B1_water_cycle` (Config B, score {b1_b['score']}/5, rep_trigrams={b1_b['repeated_trigrams']}):** `{b1_b['answer']}`",
        "",
    ]

    for ra, rb in zip(res_a["results"], res_b["results"]):
        if ra["id"] != "B1_water_cycle" and ra["answer"] != rb["answer"]:
            lines.append(
                f"- **`{ra['id']}`** (A: {ra['score']}/5, rep={ra['repeated_trigrams']} -> "
                f"B: {rb['score']}/5, rep={rb['repeated_trigrams']}):\n"
                f"  - A: `{ra['answer']}`\n"
                f"  - B: `{rb['answer']}`"
            )

    lines += [
        "",
        "## 5. Recommendation",
        f"**{rec}**",
        "",
    ]

    out_path = BENCH_DIR / "STAGE7A31_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] in ("A", "B"):
        mode = sys.argv[1]
        res = run_config(
            f"Config_{mode}",
            no_repeat_ngram_size=0 if mode == "A" else 3,
        )
        (BENCH_DIR / f"results_7a31_{mode}.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8"
        )
        return

    for mode in ("A", "B"):
        print(f"\n>>> Running Config {mode} in isolated subprocess <<<")
        subprocess.run([sys.executable, __file__, mode], cwd=str(BENCH_DIR), check=True)

    res_a = json.loads((BENCH_DIR / "results_7a31_A.json").read_text(encoding="utf-8"))
    res_b = json.loads((BENCH_DIR / "results_7a31_B.json").read_text(encoding="utf-8"))
    write_report(res_a, res_b)


if __name__ == "__main__":
    main()
