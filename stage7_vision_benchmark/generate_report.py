"""Stage 7A-2: Score model outputs against ground truth (0-5) and generate STAGE7A2_REPORT.md."""

import json
from pathlib import Path

from benchmark_utils import BENCH_DIR, get_dataset


def score_answer(item: dict, result: dict) -> tuple[int, int, str]:
    """Return (score_0_to_5, hallucination_flag, note) based on ground truth keywords & factual checks."""
    if result.get("error"):
        return 0, 0, f"Error: {result['error']}"
    ans = (result.get("answer") or "").strip().lower()
    if not ans:
        return 0, 0, "Empty response"

    kws = item["expected_keywords"]
    hits = sum(1 for k in kws if k in ans)
    ratio = hits / len(kws)

    # Check obvious hallucinations / repetition loops
    words = ans.split()
    hallucination = 0
    if len(words) > 25 and len(set(words)) / len(words) < 0.35:
        hallucination = 1
    # Check specific factual contradictions
    if item["id"] == "B2_bar_infographic" and ("decreas" in ans or "downward" in ans):
        hallucination = 1
    if item["id"] == "B3_traffic_light" and "green light is on" in ans:
        hallucination = 1

    if ratio >= 0.75 and not hallucination:
        score = 5
    elif ratio >= 0.55 and not hallucination:
        score = 4
    elif ratio >= 0.35:
        score = 3 if not hallucination else 2
    elif ratio >= 0.15:
        score = 2 if not hallucination else 1
    else:
        score = 1 if len(ans) > 10 else 0

    return score, hallucination, f"matched {hits}/{len(kws)} key facts"


def load_json(name: str) -> dict | None:
    p = BENCH_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_model(data: dict, ds_map: dict) -> dict:
    if not data or not data.get("results"):
        return {
            "cat_scores": {},
            "overall": 0.0,
            "hallucinations": 0,
            "failures": 12,
            "scored": [],
        }

    cats: dict[str, list[int]] = {}
    scored = []
    hallucinations = 0
    failures = 0

    for r in data["results"]:
        item = ds_map[r["id"]]
        sc, hal, note = score_answer(item, r)
        if r.get("error") or not (r.get("answer") or "").strip():
            failures += 1
        hallucinations += hal
        cats.setdefault(r["category"], []).append(sc)
        scored.append({**r, "score": sc, "hallucination": hal, "note": note})

    cat_avg = {c: round(sum(v) / len(v), 2) for c, v in cats.items()}
    all_scores = [s["score"] for s in scored]
    overall = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0.0
    return {
        "cat_scores": cat_avg,
        "overall": overall,
        "hallucinations": hallucinations,
        "failures": failures,
        "scored": scored,
    }


def main() -> None:
    ds_map = {it["id"]: it for it in get_dataset()}
    fl = load_json("results_florence2.json")
    sv = load_json("results_smolvlm_onnx.json")
    md = load_json("results_moondream.json")

    s_fl = summarize_model(fl, ds_map)
    s_sv = summarize_model(sv, ds_map)
    s_md = summarize_model(md, ds_map)

    lines = [
        "# Stage 7A-2 — Standalone Lightweight Vision Model Benchmark Report",
        "",
        "Hardware: Intel Core i5 CPU, 8 GB RAM, integrated graphics (no CUDA/GPU), Windows.",
        "",
        "## 1. Model Compatibility & Download Size",
        "",
        "| Model | License | Runtime | Cache / Download Size | Status |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| `microsoft/Florence-2-base-ft` | MIT | PyTorch CPU (`transformers`, `use_cache=False`) | {fl.get('download_cache_mb', 0)} MB | Ran all 12 images |",
        f"| `HuggingFaceTB/SmolVLM-500M-Instruct` (ONNX q4) | Apache 2.0 | ONNX Runtime CPU (`CPUExecutionProvider`) | {sv.get('download_cache_mb', 0)} MB | Ran all 12 images |",
        f"| `Moondream 2 0.5B INT4` (`moondream` 2.6.1) | Apache 2.0 | `kestrel` (requires CUDA; `0.5b` removed in SDK 2.6.1) | 0.0 MB | Stopped at init |",
        "",
        "## 2. Performance & Memory Measurements",
        "",
        "| Metric | Florence-2-base-ft | SmolVLM-500M ONNX q4 | Moondream 2 0.5B INT4 |",
        "| :--- | :--- | :--- | :--- |",
        f"| Model Load Time | {fl.get('load_time_s')} s | {sv.get('load_time_s')} s | N/A (init error) |",
        f"| First Inference | {fl.get('first_latency_s')} s | {sv.get('first_latency_s')} s | N/A |",
        f"| Subsequent Avg | {fl.get('subsequent_avg_s')} s | {sv.get('subsequent_avg_s')} s | N/A |",
        f"| Overall Avg Latency | {fl.get('avg_latency_s')} s | {sv.get('avg_latency_s')} s | N/A |",
        f"| RAM Before -> After Load | {fl.get('ram_before_mb')} -> {fl.get('ram_after_load_mb')} MB | {sv.get('ram_before_mb')} -> {sv.get('ram_after_load_mb')} MB | {md.get('ram_before_mb')} MB |",
        f"| Peak Process RAM | {fl.get('peak_ram_mb')} MB | {sv.get('peak_ram_mb')} MB | {md.get('peak_ram_mb')} MB |",
        f"| RAM After Cleanup | {fl.get('ram_after_cleanup_mb')} MB | {sv.get('ram_after_cleanup_mb')} MB | {md.get('ram_after_cleanup_mb')} MB |",
        f"| System RAM (Before -> After) | {fl.get('sys_before', {}).get('used_gb')} -> {fl.get('sys_after_load', {}).get('used_gb')} GB | {sv.get('sys_before', {}).get('used_gb')} -> {sv.get('sys_after_load', {}).get('used_gb')} GB | {md.get('sys_before', {}).get('used_gb')} GB |",
        "",
        "## 3. Accuracy Evaluation (0–5 Scale across 12 Controlled Images)",
        "",
        "| Category | Florence-2-base-ft | SmolVLM-500M ONNX q4 | Moondream 2 0.5B INT4 |",
        "| :--- | :--- | :--- | :--- |",
    ]

    for cat in ("A_Photographs", "B_Illustrations", "C_Icons_UI", "D_Diagrams"):
        lines.append(
            f"| {cat} | {s_fl['cat_scores'].get(cat, 0)} / 5 | {s_sv['cat_scores'].get(cat, 0)} / 5 | 0 / 5 (N/A) |"
        )
    lines += [
        f"| **Overall Score** | **{s_fl['overall']} / 5** | **{s_sv['overall']} / 5** | **0.0 / 5** |",
        f"| Hallucination Count | {s_fl['hallucinations']} | {s_sv['hallucinations']} | N/A |",
        f"| Failed / Empty Responses | {s_fl['failures']} | {s_sv['failures']} | 12 (blocked at init) |",
        "",
        "## 4. Per-Image Detailed Results",
        "",
    ]

    for label, summ in [("Florence-2-base-ft", s_fl), ("SmolVLM-500M-Instruct ONNX q4", s_sv)]:
        lines.append(f"### {label}")
        for r in summ["scored"]:
            lines.append(
                f"- **{r['id']}** (score **{r['score']}/5**, {r['latency_s']}s, {r['note']}): "
                f"`{r['answer'][:220]}`"
            )
        lines.append("")

    if md and md.get("init_error"):
        lines += [
            "### Moondream 2 0.5B INT4",
            f"- Initialization stopped: `{md['init_error']}`",
            "- Also requires CUDA via `kestrel` (`cuda_available=False` on this laptop).",
            "",
        ]

    report_path = BENCH_DIR / "STAGE7A2_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
