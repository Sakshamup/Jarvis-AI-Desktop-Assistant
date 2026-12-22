import os
import threading
import time

THRESHOLD = 0.5         # same value you tested
COOLDOWN = 2.0          # seconds to ignore repeat detections
FRAME = 1280            # 80 ms of 16 kHz audio

_count = 0
_error = None
_running = False
_paused = threading.Event()     # set = ignore the microphone
_stop = threading.Event()
_flush = threading.Event()      # set = clear old audio from the model
_thread = None


def _loop():
    global _count, _error, _running
    try:
        import sounddevice as sd
        from openwakeword.model import Model
        model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    except Exception as e:
        _error = f"{type(e).__name__}: {e}"
        print(f"[JARVIS] wake listener failed to start: {_error}")
        return

    _running = True
    print("[JARVIS] wake listener ready (say 'Hey Jarvis')")
    last = 0.0
    while not _stop.is_set():
        try:
            with sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                                blocksize=FRAME) as stream:
                while not _stop.is_set():
                    data, _ = stream.read(FRAME)
                    if _paused.is_set():
                        continue                      # keep reading, ignore the audio
                    if _flush.is_set():
                        _flush.clear()
                        if hasattr(model, "reset"):
                            model.reset()
                        last = time.time()            # brief quiet period after resuming
                    scores = model.predict(data[:, 0])
                    score = max(scores.values()) if scores else 0.0
                    if score >= THRESHOLD and time.time() - last > COOLDOWN:
                        last = time.time()
                        _count += 1
                        print(f"[JARVIS] wake word heard (score {score:.2f}, #{_count})")
        except Exception as e:                        # e.g. microphone unplugged
            _error = f"{type(e).__name__}: {e}"
            print(f"[JARVIS] wake listener error: {_error}. Retrying in 3 seconds.")
            time.sleep(3)


def start():
    global _thread
    if os.getenv("JARVIS_WAKE", "1") == "0":
        print("[JARVIS] wake listener disabled (JARVIS_WAKE=0)")
        return
    if _thread is None:
        _thread = threading.Thread(target=_loop, name="wake", daemon=True)
        _thread.start()


def stop():
    _stop.set()
    if _thread is not None:
        _thread.join(timeout=2)


def pause():
    _paused.set()


def resume():
    _flush.set()
    _paused.clear()


def status():
    return {"count": _count, "paused": _paused.is_set(),
            "running": _running, "error": _error}