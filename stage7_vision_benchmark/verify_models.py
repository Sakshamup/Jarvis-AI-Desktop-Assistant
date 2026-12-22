"""Stage 7A-2: Verify model repositories, licenses, files, and venv compatibility."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import PIL
import psutil
import torch
import transformers
from huggingface_hub import HfApi


def check_env() -> dict:
    vm = psutil.virtual_memory()
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "onnxruntime": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "system_ram_total_gb": round(vm.total / (1024**3), 2),
        "system_ram_available_gb": round(vm.available / (1024**3), 2),
        "optional_pkgs": {},
    }
    for pkg in ("einops", "timm", "moondream", "onnxruntime_genai"):
        try:
            m = __import__(pkg)
            info["optional_pkgs"][pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            info["optional_pkgs"][pkg] = None
    return info


def inspect_repo(api: HfApi, repo_id: str) -> dict:
    try:
        info = api.model_info(repo_id, files_metadata=True)
        files = []
        for s in info.siblings or []:
            files.append({"name": s.rfilename, "size_mb": round((s.size or 0) / (1024 * 1024), 2)})
        return {
            "repo_id": info.id,
            "license": getattr(info.card_data, "license", None),
            "tags": info.tags or [],
            "files": files,
            "error": None,
        }
    except Exception as e:
        return {"repo_id": repo_id, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    api = HfApi()
    env = check_env()
    repos = {
        "florence2": inspect_repo(api, "microsoft/Florence-2-base-ft"),
        "smolvlm_500m": inspect_repo(api, "HuggingFaceTB/SmolVLM-500M-Instruct"),
        "moondream_05b_search": [
            {"id": m.id, "likes": m.likes, "downloads": m.downloads}
            for m in api.list_models(author="vikhyatk", search="moondream", limit=15)
        ],
        "moondream_org_search": [
            {"id": m.id, "likes": m.likes, "downloads": m.downloads}
            for m in api.list_models(author="moondream", limit=15)
        ],
    }
    out = {"env": env, "repos": repos}
    out_path = Path(__file__).resolve().parent / "verify_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Environment ===")
    for k, v in env.items():
        print(f"  {k}: {v}")

    print("\n=== Florence-2-base-ft ===")
    fl = repos["florence2"]
    print("  license:", fl.get("license"), "| error:", fl.get("error"))
    for f in fl.get("files", [])[:15]:
        print(f"   - {f['name']} ({f['size_mb']} MB)")

    print("\n=== SmolVLM-500M-Instruct (ONNX files) ===")
    sv = repos["smolvlm_500m"]
    print("  license:", sv.get("license"), "| error:", sv.get("error"))
    for f in sv.get("files", []):
        if "onnx" in f["name"].lower() or f["name"].endswith(".json"):
            print(f"   - {f['name']} ({f['size_mb']} MB)")

    print("\n=== Moondream official repos (vikhyatk / moondream) ===")
    for m in repos["moondream_org_search"] + repos["moondream_05b_search"]:
        print(f"   - {m['id']} (downloads={m['downloads']})")


if __name__ == "__main__":
    main()
