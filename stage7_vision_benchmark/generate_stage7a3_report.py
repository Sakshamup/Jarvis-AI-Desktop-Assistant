"""Stage 7A-3: Generate STAGE7A3_REPORT.md from optimization experiment outputs."""

import json
from benchmark_utils import BENCH_DIR


def main() -> None:
    base = json.loads((BENCH_DIR / "results_florence2.json").read_text(encoding="utf-8"))
    exps = json.loads((BENCH_DIR / "results_stage7a3_all.json").read_text(encoding="utf-8"))

    lines = [
        "# Stage 7A-3 — Florence-2-base-ft CPU Optimization Report",
        "",
        "Baseline (Stage 7A-2): `use_cache=False`, `max_new_tokens=150`, `640x420`, `threads=4`, FP32.",
        f"- Baseline Avg Latency: **{base['avg_latency_s']} s** | First: **{base['first_latency_s']} s** | Peak RAM: **{base['peak_ram_mb']} MB** | Accuracy: **3.92 / 5**",
        "",
        "## 1. Root Cause of Stage 7A-2 `use_cache=False` Requirement",
        "- In `transformers 4.57.6`, `Florence2ForConditionalGeneration.prepare_inputs_for_generation()` checks `if past_key_values is not None: past_length = past_key_values[0][0].shape[2]`.",
        "- Because `transformers 4.57.6` pre-initializes an empty `Cache` object before step 0, `past_key_values[0][0]` is `None`, causing `AttributeError` (`num_beams=3`) or empty output (`num_beams=1`).",
        "- **Fix tested in Stage 7A-3:** Bypass `generate()`'s `prepare_inputs_for_generation` via a clean manual greedy loop calling `model.language_model(..., past_key_values=past, use_cache=True)` directly.",
        "",
        "## 2. Experiment Comparison Table",
        "",
        "| Experiment | Settings | First (s) | Subseq Avg (s) | Overall Avg (s) | Peak RAM (MB) | CPU % | Overall Score | Halluc. | Fail |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **Baseline (7A-2)** | `use_cache=False`, 150 tok, 640w, t=4, FP32 | {base['first_latency_s']} | {base['subsequent_avg_s']} | {base['avg_latency_s']} | {base['peak_ram_mb']} | {base['cpu_percent']} | 3.92 / 5 | 0 | 0 |",
    ]

    for e in exps:
        c = e["config"]
        desc = (
            f"kv={c.get('use_kv_cache')}, tok={c.get('max_new_tokens')}, "
            f"w={c.get('resize_width', 640)}, t={c.get('threads')}, "
            f"{'INT8' if c.get('quantize_int8') else 'FP32'}"
        )
        lines.append(
            f"| **{e['name']}** | {desc} | {e['first_latency_s']} | {e['subsequent_avg_s']} | "
            f"**{e['avg_latency_s']}** | {e['peak_ram_mb']} | {e['cpu_percent']} | "
            f"**{e['overall_score']} / 5** | {e['hallucinations']} | {e['failures']} |"
        )

    lines += [
        "",
        "## 3. Accuracy by Category",
        "",
        "| Experiment | A_Photographs | B_Illustrations | C_Icons_UI | D_Diagrams | Overall |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        "| **Baseline (7A-2)** | 3.67 / 5 | 3.67 / 5 | 3.67 / 5 | 4.67 / 5 | 3.92 / 5 |",
    ]
    for e in exps:
        cs = e["cat_scores"]
        lines.append(
            f"| **{e['name']}** | {cs.get('A_Photographs', 0)} / 5 | {cs.get('B_Illustrations', 0)} / 5 | "
            f"{cs.get('C_Icons_UI', 0)} / 5 | {cs.get('D_Diagrams', 0)} / 5 | **{e['overall_score']} / 5** |"
        )

    lines += [
        "",
        "## 4. Experiment E — ONNX Export Feasibility",
        "- Tested `torch.onnx.export(m.vision_tower, ...)` (opset 14): **Failed** with `AttributeError: 'DaViT' object has no attribute 'norms'` and dynamic-padding `TracerWarning`s.",
        "- `optimum` / `onnxscript` are not installed in `C:\\Jarvis\\venv`. ONNX conversion of Florence-2 is not feasible without modifying `modeling_florence2.py` or adding external export dependencies.",
        "",
        "## 5. Best Configuration & Final Recommendation",
    ]

    valid = [e for e in exps if e["failures"] == 0 and e["overall_score"] >= 3.8]
    best = min(valid, key=lambda x: x["avg_latency_s"]) if valid else min(exps, key=lambda x: x["avg_latency_s"])
    speedup = round(base["avg_latency_s"] / best["avg_latency_s"], 2) if best["avg_latency_s"] else 0
    ram_delta = round(best["peak_ram_mb"] - best["ram_before_mb"], 1)
    meets_lat = best["avg_latency_s"] < 15.0
    meets_ram = ram_delta < 1536.0
    meets_acc = best["overall_score"] >= 3.8

    lines += [
        f"- **Best Configuration:** `{best['name']}` (`{best['config']}`)",
        f"- **Avg Latency:** `{best['avg_latency_s']} s` (Baseline: `{base['avg_latency_s']} s`, **{speedup}x speedup**) — Target `< 15 s`: **{'MET' if meets_lat else 'NOT MET'}**",
        f"- **Peak Process RAM:** `{best['peak_ram_mb']} MB` (Additional over baseline process: `+{ram_delta} MB`) — Target `< 1.5 GB`: **{'MET' if meets_ram else 'NOT MET'}**",
        f"- **Overall Accuracy:** `{best['overall_score']} / 5` — Target `>= 3.8 / 5`: **{'MET' if meets_acc else 'NOT MET'}**",
        "",
        f"**Recommendation:** **{'Ready for further evaluation' if (meets_lat and meets_ram and meets_acc) else 'Needs more optimization'}**",
        "",
    ]

    out_path = BENCH_DIR / "STAGE7A3_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
