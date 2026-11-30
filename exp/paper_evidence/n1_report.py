"""CPU-only N1 export: judge controls, clustered preferences and fixed examples."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .common import ROOT, read, sha, write
from .n1_inputs import BASE, require

SESSION = "cleave-r3-n1-report"


def render(base=BASE):
    base = Path(base)
    out = base / "report"
    out.mkdir(parents=True, exist_ok=True)
    status = read(base / "followthrough_status.json")
    gate_path = base / "n0_calibration.json"
    summary_path = base / "n1_summary.json"
    gate = read(gate_path) if gate_path.is_file() else None
    summary = read(summary_path) if summary_path.is_file() else None
    manifest = read(base / "inputs_manifest.json")
    protocol_path = base / "protocol.json"
    if summary:
        require(gate and gate["status"] == "pass", "Formal results require the passed N0 gate")
        protocol = read(protocol_path)
        require(summary["protocol_hash"] == protocol["protocol_hash"] and
                protocol["manifest_sha256"] == sha(base / "inputs_manifest.json"),
                "Report inputs differ from frozen judge protocol")
    report = {"schema": "n1_paper_export_v1", "queue_state": status["state"],
        "calibration": gate, "visual_results": summary,
        "inputs_sha256": sha(base / "inputs_manifest.json"),
        "protocol_sha256": sha(protocol_path) if protocol_path.is_file() else None,
        "boundary": "Automated judge evidence; same-task position averaging and source-cluster CI. Old 27B votes excluded.",
        "code_sha256": sha(Path(__file__)), "artifacts": {}}
    lines = ["# N1 automated visual judging", "", report["boundary"], "",
             "Queue state: " + status["state"], "",
             "N0: " + (gate["status"] if gate else "not completed"), ""]
    if gate:
        lines += ["First-response JSON valid: " + str(gate["first_response_json_valid_rate"]),
                  "", "Control rates: " + str(gate["control_rates"]), ""]
    if summary:
        lines += [f"Formal valid calls: {summary['n_valid_calls']}/{summary['n_expected_calls']}.",
                  "", "| Comparison | Complete pairs | Overall A preference | Source CI95 |", "|---|---:|---:|---|"]
        for name, block in summary["comparisons"].items():
            result = block["axes"]["overall_winner"].get("source_cluster")
            value = f"{result['mean']:.3f}" if result else "missing"
            ci = str(result["ci95"]) if result else "missing"
            lines.append(f"| {name} | {block['valid_two_position_pairs']}/{block['expected_pairs']} | {value} | {ci} |")
        report["artifacts"].update(_figures(summary, manifest, out))
        lines += ["", "Ties count .5; no incomplete position pair is treated as complete evidence.", "",
                  "Examples are the first two frozen tasks per comparison, selected before observing judge votes."]
    else:
        lines += ["Formal judging did not produce a result. Queue error: " + str(status.get("error", "none"))]
    (out / "N1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(out / "n1_paper_export.json", report)
    return {"status": "exported", "queue_state": status["state"], "path": str(out)}


def _figures(summary, manifest, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from .n1_vlm import AXES
    groups = summary["comparisons"]
    fig, axes = plt.subplots(1, len(AXES), figsize=(16, 4), sharey=True)
    names = list(groups)
    for plot, axis in zip(axes, AXES):
        for pos, name in enumerate(names):
            metric = groups[name]["axes"][axis].get("source_cluster")
            if metric:
                low, high = metric["ci95"]
                plot.plot([low, high], [pos, pos], color="#266d88")
                plot.plot(metric["mean"], pos, "o", color="#266d88")
        plot.axvline(.5, color="#888888", linestyle="--", linewidth=1)
        plot.set(xlim=(0, 1), title=axis.replace("_winner", ""), xlabel="A preference (tie = .5)",
                 yticks=list(range(len(names))), yticklabels=names)
    fig.suptitle("N1 automated judge: source-cluster 95% intervals")
    fig.tight_layout()
    fig.savefig(out / "n1_preferences.svg")
    fig.savefig(out / "n1_preferences.png", dpi=140)
    plt.close(fig)
    chosen = []
    for name in names:
        chosen.extend([p for p in manifest["pairs"] if p["pair_id"] == name][:2])
    canvas = Image.new("RGB", (4 * 192, len(chosen) * 218), "white")
    draw = ImageDraw.Draw(canvas)
    for row, pair in enumerate(chosen):
        for col, role in enumerate(("source", "reference", "candidate_a", "candidate_b")):
            item = pair["images"][role]
            if item.get("resolved"):
                require(sha(item["path"]) == item["sha256"], "Frozen qualitative image changed")
                with Image.open(item["path"]) as image:
                    canvas.paste(image.convert("RGB").resize((192, 192), Image.Resampling.BICUBIC), (192 * col, 218 * row))
            draw.text((192 * col + 3, 218 * row + 194), pair["pair_id"] + " " + role, fill="black")
    canvas.save(out / "n1_fixed_examples.png")
    return {name: {"path": str(out / name), "sha256": sha(out / name)}
            for name in ("n1_preferences.svg", "n1_preferences.png", "n1_fixed_examples.png")}


def run(base, wait=False):
    if wait:
        while True:
            path = base / "followthrough_status.json"
            if path.is_file() and read(path).get("state") in ("complete", "partial", "failed"):
                break
            time.sleep(30)
    return render(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.launch:
        socket = read(args.base / "launch.json")["socket"]
        require(subprocess.run(["tmux", "-S", socket, "has-session", "-t", SESSION],
                               capture_output=True).returncode != 0, "Existing report worker")
        command = shlex.join([sys.executable, "-u", "-m", "exp.paper_evidence.n1_report",
                              "--base", str(args.base), "--wait"])
        command += " > " + shlex.quote(str(args.base / "report_worker.log")) + " 2>&1"
        subprocess.run(["tmux", "-S", socket, "new-session", "-d", "-s", SESSION,
                        "-c", str(ROOT), command], check=True)
        print("QUEUED", SESSION, flush=True)
    else:
        import json
        print(json.dumps(run(args.base, args.wait), indent=2), flush=True)


if __name__ == "__main__":
    main()
