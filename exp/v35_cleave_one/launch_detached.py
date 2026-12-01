"""Detached Windows/POSIX background job runner for long 3060 GPU stages.
Immune to SSH socket disconnects: spawns DETACHED_PROCESS writing logs and a .status JSON marker.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from exp.v35_cleave_one import OUT, ROOT
from src.utils.runtime import sanitize_cuda_env, save_json, utc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cmd", required=True, help="Shell-free module invocation, e.g. 'exp.v35_cleave_one.prepare_data --max-train 20000'")
    ap.add_argument("--kill-existing", action="store_true")
    a = ap.parse_args()

    os.chdir(ROOT)
    if a.kill_existing and os.name == "nt":
        skip_pids = {os.getpid(), os.getppid()}
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-Process python -ErrorAction SilentlyContinue).Id"],
            capture_output=True, text=True,
        )
        for tok in r.stdout.split():
            if tok.isdigit() and int(tok) not in skip_pids:
                subprocess.run(["taskkill", "/F", "/PID", tok], capture_output=True)

    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_p = log_dir / f"{a.name}.log"
    done_p = log_dir / f"{a.name}.status.json"
    if done_p.exists():
        done_p.unlink()

    # Build a small self-contained wrapper script that opens log_p directly and writes completion status
    torch_home = str(Path.home() / ".cache/torch")
    cmds = [seg.strip() for seg in a.cmd.split(";") if seg.strip()]
    runner_py = log_dir / f"_job_{a.name}.py"
    runner_py.write_text(
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {repr(str(ROOT))})\n"
        "from src.utils.runtime import sanitize_cuda_env, save_json, utc\n"
        f"os.chdir({repr(str(ROOT))})\n"
        "env = sanitize_cuda_env()\n"
        f"env.setdefault('TORCH_HOME', {repr(torch_home)})\n"
        f"cmds = {repr(cmds)}\n"
        f"log_p = Path({repr(str(log_p))})\n"
        f"done_p = Path({repr(str(done_p))})\n"
        "results = []\n"
        "with open(log_p, 'w', encoding='utf-8', buffering=1) as lf:\n"
        "    for c in cmds:\n"
        "        parts = c.split()\n"
        "        lf.write(f'=== START {c} ({utc()}) ===\\n')\n"
        "        lf.flush()\n"
        "        rc = subprocess.run([sys.executable, '-u', '-m', *parts], env=env, stdout=lf, stderr=subprocess.STDOUT).returncode\n"
        "        results.append({'cmd': c, 'rc': rc, 'utc': utc()})\n"
        "        if rc != 0:\n"
        "            save_json(done_p, {'ok': False, 'results': results, 'utc': utc()})\n"
        "            sys.exit(rc)\n"
        "    lf.write(f'=== JOB DONE ({utc()}) ===\\n')\n"
        "save_json(done_p, {'ok': True, 'results': results, 'utc': utc()})\n",
        encoding="utf-8",
    )

    if os.name == "nt":
        # Windows Task Scheduler runs in an independent svchost session immune to SSH Job Object / disconnect
        task_name = f"WEAVE_{a.name}"
        tr_cmd = f'"{sys.executable}" -u "{runner_py}"'
        rc_create = subprocess.run(
            ["schtasks", "/Create", "/TN", task_name, "/TR", tr_cmd, "/SC", "ONCE", "/ST", "23:59", "/F"],
            capture_output=True, text=True,
        )
        if rc_create.returncode == 0:
            rc_run = subprocess.run(["schtasks", "/Run", "/TN", task_name], capture_output=True, text=True)
            if rc_run.returncode == 0:
                print(f"LAUNCHED_SCHTASKS name={a.name} task={task_name} log={log_p}", flush=True)
                return
        # Fallback: WMI Win32_Process.Create
        ps_cmd = (
            "$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
            f"-Arguments @{{CommandLine='\"{sys.executable}\" -u \"{runner_py}\"'; CurrentDirectory='{ROOT}'}}; "
            "Write-Output $res.ProcessId"
        )
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True).strip()
        pid = int(out.splitlines()[-1])
        print(f"LAUNCHED_WMI name={a.name} pid={pid} log={log_p}", flush=True)
    else:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(runner_py)],
            cwd=str(ROOT),
            env=sanitize_cuda_env(),
            start_new_session=True,
            close_fds=True,
        )
        print(f"LAUNCHED_POSIX name={a.name} pid={proc.pid} log={log_p}", flush=True)


if __name__ == "__main__":
    main()
