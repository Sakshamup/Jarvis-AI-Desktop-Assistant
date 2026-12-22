"""Conditional, lazy-loaded local Florence-2 visual captioner (CPU-only, in-memory)."""

import gc
import os
import re
import threading
import time
from pathlib import Path

import psutil
import torch
from PIL import Image

MODEL_ID = "microsoft/Florence-2-base-ft"
MAX_WIDTH = 640
MAX_HEIGHT = 420
MAX_NEW_TOKENS = 90
NO_REPEAT_NGRAM_SIZE = 3
DEFAULT_MIN_FREE_GB = 1.3
DEFAULT_THREADS = 6
DEFAULT_TIMEOUT_S = 20.0

_BENCH_CACHE = Path(__file__).resolve().parent.parent / "stage7_vision_benchmark" / "model_cache"

_lock = threading.Lock()
_processor = None
_model = None
_last_error: str | None = None

_VISUAL_QUERY_RE = re.compile(
    r"\b(?:photo|photograph|picture|image|illustration|drawing|icon|symbol|logo|"
    r"diagram|flowchart|architecture|chart|graph|plot|layout|button|toggle|badge|"
    r"color|colour|describe what|looking at|what is on|whats on|what's on|"
    r"what do you see|what is this|what's this|whats this|screen dekho)\b",
    re.I,
)
_TEXT_ONLY_HINT_RE = re.compile(
    r"\b(?:traceback|syntaxerror|stack trace|line \d+|code|function|script|"
    r"terminal|console|log|error message|read this|summarize this text)\b",
    re.I,
)


def get_mode() -> str:
    """Return JARVIS_FLORENCE_MODE: 'auto' (default), 'always', or 'off'."""
    mode = os.getenv("JARVIS_FLORENCE_MODE", "auto").strip().lower()
    return mode if mode in ("auto", "always", "off") else "auto"


def _min_free_gb() -> float:
    try:
        return max(0.4, float(os.getenv("JARVIS_FLORENCE_MIN_FREE_GB", str(DEFAULT_MIN_FREE_GB))))
    except ValueError:
        return DEFAULT_MIN_FREE_GB


def _cpu_threads() -> int:
    try:
        req = int(os.getenv("JARVIS_FLORENCE_THREADS", str(DEFAULT_THREADS)))
    except ValueError:
        req = DEFAULT_THREADS
    cores = os.cpu_count() or 4
    return max(1, min(req, max(1, cores)))


def has_enough_memory() -> tuple[bool, float]:
    """Check whether available system RAM meets the conservative safety threshold."""
    avail_gb = psutil.virtual_memory().available / (1024**3)
    return avail_gb >= _min_free_gb(), round(avail_gb, 2)


def should_run(question: str, ocr_text: str, visual: dict | None = None) -> tuple[bool, str]:
    """Decide whether Florence-2 should run for this Screen Awareness request."""
    mode = get_mode()
    if mode == "off":
        return False, "mode=off"
    if mode == "always":
        return True, "mode=always"

    q = (question or "").strip()
    ocr_len = len((ocr_text or "").strip())

    # If the user explicitly asks about visual elements/diagrams/photos/icons, run Florence-2
    if _VISUAL_QUERY_RE.search(q):
        return True, "visual_query"

    # If OCR extracted very little text (e.g. photo, illustration, unlabeled UI), run Florence-2
    if ocr_len < 120 and not _TEXT_ONLY_HINT_RE.search(q):
        return True, "low_ocr_text"

    # Text-heavy screens (code, errors, documents) stay on the fast RapidOCR + OpenCV path
    return False, "text_heavy_fast_path"


def status() -> dict:
    ok_mem, avail_gb = has_enough_memory()
    return {
        "mode": get_mode(),
        "loaded": _model is not None and _processor is not None,
        "available_ram_gb": avail_gb,
        "memory_ok": ok_mem,
        "last_error": _last_error,
    }


def _cache_kwargs() -> dict:
    if _BENCH_CACHE.exists():
        return {"cache_dir": str(_BENCH_CACHE)}
    return {}


def load() -> tuple[bool, str | None]:
    """Lazy-load Florence-2 once under a lock, checking available RAM first."""
    global _processor, _model, _last_error
    with _lock:
        if _model is not None and _processor is not None:
            return True, None
        ok_mem, avail_gb = has_enough_memory()
        if not ok_mem:
            _last_error = f"Insufficient free RAM ({avail_gb:.2f} GB < {_min_free_gb():.2f} GB)"
            return False, _last_error
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor

            kwargs = _cache_kwargs()
            proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, **kwargs)
            mdl = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
                dtype=torch.float32,
                attn_implementation="eager",
                **kwargs,
            )
            mdl.eval()
            _processor = proc
            _model = mdl
            _last_error = None
            return True, None
        except Exception as e:
            _processor = None
            _model = None
            _last_error = f"{type(e).__name__}: {e}"
            gc.collect()
            return False, _last_error


def unload() -> None:
    """Release Florence-2 model and processor from memory."""
    global _processor, _model
    with _lock:
        _model = None
        _processor = None
    gc.collect()


def _banned_next_tokens(gen: list[int], ngram_size: int) -> list[int]:
    if ngram_size <= 0 or len(gen) < ngram_size - 1:
        return []
    prefix_len = ngram_size - 1
    cur_prefix = tuple(gen[-prefix_len:])
    banned = []
    for i in range(len(gen) - ngram_size + 1):
        if tuple(gen[i : i + prefix_len]) == cur_prefix:
            banned.append(gen[i + prefix_len])
    return banned


def _resize_for_vlm(image: Image.Image) -> Image.Image:
    """Resize in memory preserving aspect ratio within MAX_WIDTH x MAX_HEIGHT."""
    if image.width <= MAX_WIDTH and image.height <= MAX_HEIGHT:
        return image.convert("RGB") if image.mode != "RGB" else image
    scale = min(MAX_WIDTH / float(image.width), MAX_HEIGHT / float(image.height))
    new_w = max(1, int(image.width * scale))
    new_h = max(1, int(image.height * scale))
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _fast_greedy_kv(model, processor, inp, timeout_s: float) -> str:
    """Manual KV-cache greedy decode with trigram repetition prevention (transformers 4.57.6 safe)."""
    t_start = time.perf_counter()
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

        for _ in range(MAX_NEW_TOKENS):
            if (time.perf_counter() - t_start) > timeout_s:
                break
            out = model.language_model(
                decoder_input_ids=dec_id,
                encoder_outputs=enc_out,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            raw_logits = out.logits[0, -1, :]
            banned = _banned_next_tokens(gen, NO_REPEAT_NGRAM_SIZE)
            if banned:
                scores = raw_logits.clone()
                scores[banned] = -float("inf")
                next_id = int(raw_logits.argmax() if torch.isneginf(scores).all() else scores.argmax())
            else:
                next_id = int(raw_logits.argmax())

            if next_id == eos_id:
                break
            gen.append(next_id)
            past = out.past_key_values
            dec_id = torch.tensor([[next_id]], dtype=torch.long)

        return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


def describe_image(image: Image.Image, timeout_s: float = DEFAULT_TIMEOUT_S) -> tuple[str | None, float, str | None]:
    """Generate a local visual description for an in-memory PIL image.

    Returns:
        (caption_or_None, elapsed_ms, error_or_None)
    """
    ok, load_err = load()
    if not ok:
        return None, 0.0, load_err

    ok_mem, avail_gb = has_enough_memory()
    if not ok_mem:
        return None, 0.0, f"Insufficient free RAM for inference ({avail_gb:.2f} GB)"

    work_img = None
    inp = None
    t0 = time.perf_counter()
    try:
        with _lock:
            if _model is None or _processor is None:
                return None, 0.0, "Florence-2 model is not loaded"
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(_cpu_threads())
            try:
                work_img = _resize_for_vlm(image)
                inp = _processor(text="<MORE_DETAILED_CAPTION>", images=work_img, return_tensors="pt")
                caption = _fast_greedy_kv(_model, _processor, inp, timeout_s=timeout_s)
            finally:
                torch.set_num_threads(prev_threads)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if not caption:
            return None, elapsed_ms, "Florence-2 returned an empty caption"
        return caption, elapsed_ms, None
    except Exception as e:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return None, elapsed_ms, f"{type(e).__name__}: {e}"
    finally:
        if work_img is not None and work_img is not image:
            work_img.close()
        del work_img, inp
        gc.collect()
