"""Stage 7A-2: Standalone CPU benchmark for HuggingFaceTB/SmolVLM-500M-Instruct ONNX INT4 (q4)."""

import gc
import json
import os
import time

import numpy as np
import onnxruntime as ort
import psutil
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoProcessor

from benchmark_utils import (
    BENCH_DIR,
    CACHE_DIR,
    check_memory_safety,
    get_dataset,
    get_ram_mb,
    get_sys_ram,
)

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"


def _dir_size_mb(path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return round(total / (1024 * 1024), 2)


def _generate_onnx(
    processor,
    config,
    vis_sess: ort.InferenceSession,
    emb_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    img,
    question: str,
    max_new_tokens: int = 120,
) -> str:
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[img], return_tensors="np")

    input_ids = inputs["input_ids"].astype(np.int64)
    attention_mask = inputs["attention_mask"].astype(np.int64)
    pixel_values = inputs["pixel_values"].astype(np.float32)
    pixel_attention_mask = inputs["pixel_attention_mask"].astype(bool)

    image_features = vis_sess.run(
        None,
        {"pixel_values": pixel_values, "pixel_attention_mask": pixel_attention_mask},
    )[0]  # shape: (num_patches, 64, 960)

    inputs_embeds = emb_sess.run(None, {"input_ids": input_ids})[0]
    image_token_id = getattr(config, "image_token_id", 49190)
    mask = input_ids == image_token_id
    inputs_embeds[mask] = image_features.reshape(-1, image_features.shape[-1])

    # Discover KV cache layers from decoder inputs
    past_names = [i.name for i in dec_sess.get_inputs() if i.name.startswith("past_key_values.")]
    num_heads_kv = 5
    head_dim = 64
    past_kv = {
        name: np.zeros((1, num_heads_kv, 0, head_dim), dtype=np.float32)
        for name in past_names
    }

    eos_id = processor.tokenizer.eos_token_id
    generated_ids = []
    cur_embeds = inputs_embeds
    cur_mask = attention_mask
    seq_len = input_ids.shape[1]
    pos_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1)

    for _ in range(max_new_tokens):
        feed = {
            "inputs_embeds": cur_embeds,
            "attention_mask": cur_mask,
            "position_ids": pos_ids,
            **past_kv,
        }
        outputs = dec_sess.run(None, feed)
        logits = outputs[0]
        next_token = int(np.argmax(logits[0, -1, :]))
        if next_token == eos_id:
            break
        generated_ids.append(next_token)

        # Update KV cache from present.* outputs
        out_names = [o.name for o in dec_sess.get_outputs()]
        for name, val in zip(out_names[1:], outputs[1:]):
            past_name = name.replace("present.", "past_key_values.", 1)
            past_kv[past_name] = val

        next_id_arr = np.array([[next_token]], dtype=np.int64)
        cur_embeds = emb_sess.run(None, {"input_ids": next_id_arr})[0]
        cur_mask = np.concatenate([cur_mask, np.ones((1, 1), dtype=np.int64)], axis=1)
        pos_ids = np.array([[cur_mask.shape[1] - 1]], dtype=np.int64)

    return processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_benchmark() -> dict:
    check_memory_safety(0.8)
    sys_before = get_sys_ram()
    ram_before = get_ram_mb()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    t_load0 = time.perf_counter()
    config = AutoConfig.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))

    vis_path = hf_hub_download(MODEL_ID, "onnx/vision_encoder_q4.onnx", cache_dir=str(CACHE_DIR))
    emb_path = hf_hub_download(MODEL_ID, "onnx/embed_tokens_q4.onnx", cache_dir=str(CACHE_DIR))
    dec_path = hf_hub_download(MODEL_ID, "onnx/decoder_model_merged_q4.onnx", cache_dir=str(CACHE_DIR))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    vis_sess = ort.InferenceSession(vis_path, opts, providers=["CPUExecutionProvider"])
    emb_sess = ort.InferenceSession(emb_path, opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(dec_path, opts, providers=["CPUExecutionProvider"])
    load_s = round(time.perf_counter() - t_load0, 2)

    ram_after_load = get_ram_mb()
    sys_after_load = get_sys_ram()
    peak_ram = ram_after_load
    results = []

    for item in get_dataset():
        check_memory_safety(0.5)
        img = item["builder"]()
        t0 = time.perf_counter()
        error = None
        answer = ""
        try:
            answer = _generate_onnx(
                processor, config, vis_sess, emb_sess, dec_sess, img, item["question"]
            )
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
            "ground_truth": item["ground_truth"],
            "answer": answer,
            "latency_s": latency_s,
            "ram_mb": round(cur_ram, 1),
            "error": error,
        })
        print(f"[SmolVLM-500M-q4] {item['id']}: {latency_s}s | RAM={cur_ram:.1f}MB | {answer[:90]}")

    cpu_pct = proc.cpu_percent(interval=None)
    del vis_sess, emb_sess, dec_sess, processor, config
    gc.collect()
    ram_after_cleanup = get_ram_mb()

    latencies = [r["latency_s"] for r in results if r["error"] is None]
    out = {
        "model": f"{MODEL_ID} (ONNX q4)",
        "license": "Apache 2.0",
        "runtime": f"ONNX Runtime {ort.__version__} (CPUExecutionProvider)",
        "download_cache_mb": _dir_size_mb(CACHE_DIR / "models--HuggingFaceTB--SmolVLM-500M-Instruct"),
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
    (BENCH_DIR / "results_smolvlm_onnx.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_benchmark()
