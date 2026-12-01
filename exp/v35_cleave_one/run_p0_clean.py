"""Remote Stage P0 runner (clean process cleanup + unbuffered data curation/cache + P0 encoder probe)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from exp.v35_cleave_one import CACHE_DIR, ROOT
from src.utils.runtime import sanitize_cuda_env


def main():
    os.chdir(ROOT)
    my_pid = os.getpid()
    if os.name == "nt":
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-Process python -ErrorAction SilentlyContinue).Id"],
            capture_output=True,
            text=True,
        )
        for tok in r.stdout.split():
            if tok.isdigit() and int(tok) != my_pid:
                subprocess.run(["taskkill", "/F", "/PID", tok], capture_output=True)
        time.sleep(1)

    mm = CACHE_DIR / "seen_train_rgb224.npy"
    if mm.exists() and not (CACHE_DIR / "seen_train_cache.pt").exists():
        mm.unlink(missing_ok=True)

    env = sanitize_cuda_env()
    for mod, args in [
        ("exp.v35_cleave_one.prepare_data", ["--max-train", "20000", "--batch-size", "10"]),
        ("exp.v35_cleave_one.probe_encoder", ["--steps", "1200", "--batch-size", "32"]),
    ]:
        print(f"=== RUN {mod} ===", flush=True)
        rc = subprocess.run([sys.executable, "-u", "-m", mod, *args], env=env).returncode
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
