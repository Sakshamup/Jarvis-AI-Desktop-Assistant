"""Stage 7A-2: Run all three candidate benchmarks sequentially in isolated subprocesses."""

import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent


def run_step(script_name: str) -> int:
    print(f"\n>>> Running {script_name} <<<")
    res = subprocess.run([sys.executable, str(BENCH_DIR / script_name)], cwd=str(BENCH_DIR))
    print(f"<<< {script_name} exited with code {res.returncode} >>>")
    return res.returncode


def main() -> None:
    for script in ("verify_models.py", "test_moondream.py", "test_florence2.py", "test_smolvlm_onnx.py"):
        run_step(script)
    print("\nAll candidate runs finished. Run generate_report.py to score and build STAGE7A2_REPORT.md.")


if __name__ == "__main__":
    main()
