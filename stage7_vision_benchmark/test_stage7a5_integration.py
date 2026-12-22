"""Stage 7A-5: Comprehensive Integration Test Suite for Florence-2 + RapidOCR + OpenCV."""

import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import psutil
from fastapi.testclient import TestClient

from backend import screen, screen_vlm
from backend.main import app
from stage7_vision_benchmark.benchmark_utils import BENCH_DIR, get_dataset
from test_local_vlm import make_chart_image, make_ui_image


def ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def main() -> None:
    report: dict = {"tests": {}, "ram_start_mb": ram_mb()}
    client = TestClient(app)

    # 1. Conditional activation modes (auto, always, off)
    assert screen_vlm.should_run("What error is on my screen?", "X" * 300)[0] is False
    assert screen_vlm.should_run("Describe what is in this photo", "X" * 300)[0] is True
    assert screen_vlm.should_run("Summarize this", "short")[0] is True
    with patch.dict(os.environ, {"JARVIS_FLORENCE_MODE": "off"}):
        assert screen_vlm.should_run("Describe this photo", "")[0] is False
    with patch.dict(os.environ, {"JARVIS_FLORENCE_MODE": "always"}):
        assert screen_vlm.should_run("Read error", "X" * 500)[0] is True
    report["tests"]["modes_auto_always_off"] = "PASSED"
    print("[PASS] 1. Conditional activation (auto/always/off)")

    # 2. Insufficient memory fallback
    with patch("backend.screen_vlm.has_enough_memory", return_value=(False, 0.4)):
        cap, ms, err = screen_vlm.describe_image(make_ui_image())
        assert cap is None and "Insufficient" in (err or "")
    report["tests"]["insufficient_memory_fallback"] = "PASSED"
    print("[PASS] 2. Insufficient memory fallback")

    # 3. Model loading failure & graceful degradation
    with patch("backend.screen_vlm.load", return_value=(False, "Simulated load failure")):
        with patch("backend.screen.ImageGrab.grab", return_value=make_ui_image()):
            res_lf = screen._analyze_sync("Describe this photo")
        assert res_lf["ok"] is True and res_lf["vlm_used"] is False
    report["tests"]["model_load_failure_fallback"] = "PASSED"
    print("[PASS] 3. Model load failure -> OCR+OpenCV fallback")

    # 4. Permission denial & token reuse
    tok = client.post("/screen/request").json()["token"]
    assert client.post("/screen/deny", json={"token": tok}).json()["denied"] is True
    assert client.post("/screen/analyze", json={"token": tok, "approved": True, "question": "test"}).status_code == 403
    assert client.get("/screen/status").json()["active"] is False
    report["tests"]["permission_and_token_reuse"] = "PASSED"
    print("[PASS] 4. Permission denial & token reuse prevention")

    # 5. Non-screen /chat commands & existing regression
    r_time = client.post("/chat", json={"message": "what time is it"})
    assert r_time.status_code == 200 and ("AM" in r_time.json()["reply"] or "PM" in r_time.json()["reply"])
    assert screen_vlm.status()["loaded"] is False  # lazy load preserved!
    report["tests"]["existing_chat_lazy_vlm"] = f"PASSED ({r_time.json()['reply']})"
    print("[PASS] 5. Existing /chat works & Florence-2 stays lazy-unloaded")

    # 6. Text-heavy UI fast path (auto mode skips Florence-2)
    with patch("backend.screen.ImageGrab.grab", return_value=make_ui_image()):
        res_ui = screen._analyze_sync("What error is shown in the terminal?")
    assert res_ui["ok"] is True and res_ui["vlm_used"] is False
    report["tests"]["text_heavy_fast_path"] = f"PASSED (ocr+cv only, cv_ms={res_ui['cv_ms']})"
    print("[PASS] 6. Text-heavy UI fast path skipped Florence-2")

    # 7. Real Florence-2 init, reuse, manual KV-cache, trigram prevention, and visual categories
    ds = {it["id"]: it for it in get_dataset()}
    visual_checks = [
        ("A1_desk_scene", ds["A1_desk_scene"]["builder"](), ds["A1_desk_scene"]["question"]),
        ("B1_water_cycle", ds["B1_water_cycle"]["builder"](), ds["B1_water_cycle"]["question"]),
        ("C1_ui_settings", ds["C1_ui_settings"]["builder"](), ds["C1_ui_settings"]["question"]),
        ("D1_diag_auth", ds["D1_diag_auth"]["builder"](), ds["D1_diag_auth"]["question"]),
        ("Chart", make_chart_image(), "Explain this chart and which month is highest."),
    ]
    cat_results = []
    for idx, (label, img, q) in enumerate(visual_checks):
        try:
            with patch("backend.screen.ImageGrab.grab", return_value=img):
                t0 = time.perf_counter()
                res = screen._analyze_sync(q)
                total_ms = round((time.perf_counter() - t0) * 1000, 1)
            assert res["ok"] is True and res["vlm_used"] is True
            cat_results.append({
                "label": label,
                "vlm_ms": res["vlm_ms"],
                "total_ms": total_ms,
                "provider": res["provider"],
                "ram_mb": ram_mb(),
                "reply": res["reply"],
            })
            print(f"[PASS] 7.{idx+1} {label}: vlm_ms={res['vlm_ms']}ms | RAM={ram_mb()}MB | {res['reply'][:85]}")
        finally:
            img.close()
    report["visual_checks"] = cat_results
    assert screen_vlm.status()["loaded"] is True
    report["tests"]["model_reuse_and_visuals"] = "PASSED"

    # 8. Concurrent request protection (2 threads calling describe_image)
    errors = []
    outs = []
    def worker():
        im = make_ui_image()
        try:
            c, _, e = screen_vlm.describe_image(im)
            if e:
                errors.append(e)
            outs.append(c)
        finally:
            im.close()
    t1, t2 = threading.Thread(target=worker), threading.Thread(target=worker)
    t1.start(); t2.start(); t1.join(); t2.join()
    assert not errors and len(outs) == 2 and all(outs)
    report["tests"]["concurrent_protection"] = "PASSED"
    print("[PASS] 8. Concurrent Florence-2 lock protection")

    # 9. Inference failure fallback
    with patch("backend.screen_vlm._fast_greedy_kv", side_effect=RuntimeError("Simulated inference crash")):
        with patch("backend.screen.ImageGrab.grab", return_value=make_ui_image()):
            res_inf = screen._analyze_sync("Describe this photo")
        assert res_inf["ok"] is True and res_inf["vlm_used"] is False
    report["tests"]["inference_failure_fallback"] = "PASSED"
    print("[PASS] 9. Inference failure -> OCR+OpenCV fallback")

    # 10. Unload check & disk privacy check
    screen_vlm.unload()
    assert screen_vlm.status()["loaded"] is False
    report["ram_after_unload_mb"] = ram_mb()
    imgs_on_disk = [
        str(p) for p in Path("C:/Jarvis").rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        and "\\venv\\" not in str(p)
    ]
    assert len(imgs_on_disk) == 0, f"Found image files: {imgs_on_disk}"
    report["tests"]["unload_and_no_disk_images"] = "PASSED"
    print("[PASS] 10. Unload & zero disk images verified")

    (BENCH_DIR / "results_stage7a5.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
