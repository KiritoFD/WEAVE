"""Compile both manuscripts, render review copies and publish a verified ZIP."""
import csv
import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "icme2027"
SOURCE = PAPER / "submission"
FILES = (
    "supplementary.pdf", "demo.mp4", "README.txt",
    "data/evaluation_results.csv", "data/paired_sources.csv", "data/mechanistic_ablations.csv",
    "data/perceptual_evaluation.csv", "data/efficiency.csv",
    "methods/final_configuration.json", "scripts/reproduce_results.py",
)
PRIVATE = re.compile(
    r"weave|cleave|\b[a-z]:[\\/]|" + "/" + "root/|" + "/" + "home/|127[.]0[.]0[.]1|localhost",
    re.I,
)


def check_text(name, text):
    leak = PRIVATE.search(text)
    if leak:
        raise ValueError(f"{name}: check identifying text {leak[0]!r}")


def write_points():
    with (SOURCE / "data/evaluation_results.csv").open(encoding="utf-8-sig") as f:
        points = {(r["method"], r["strength"], r["split"]): r for r in csv.DictReader(f)}
    lines = []
    for (method, strength, split), row in points.items():
        if split != "All750" or method not in ("HELIOS-E", "HELIOS-P"):
            continue
        cells = [method[-1] + " " + strength.lstrip("0")]
        for group in ("All750", "Cross600", "Same150"):
            v = points[method, strength, group]
            cells.extend(f"{float(v[k]):.4f}".lstrip("0") for k in ("dino_c", "dino_s"))
            cells.append(f"{float(v['csd_top1_pct']):.2f}")
            if group == "All750":
                cells.append(f"{float(row['bss']):.4f}".lstrip("0"))
        lines.append(" & ".join(cells) + r"\\")
    if len(lines) != 14:
        raise ValueError(lines)
    lines.insert(6, r"\midrule")
    (SOURCE / "points.tex").write_text("\n".join(lines) + "\n", encoding="ascii")


def build_package():
    write_points()
    preview = ROOT / "tmp" / "icme-review"
    preview.mkdir(parents=True, exist_ok=True)
    tex_path = "template//" + os.pathsep
    env = dict(os.environ, TEXINPUTS=tex_path, BSTINPUTS=tex_path)
    for name, count in (("paper", 6), ("supplementary", 8)):
        tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"]
        commands = [tex, ["bibtex", name], tex, tex] if name == "paper" else [tex, tex]
        for command in commands:
            subprocess.run(command, cwd=PAPER, env=env, check=True, stdout=subprocess.DEVNULL)
        log = (PAPER / f"{name}.log").read_text(encoding="latin1")
        issues = re.findall(r"^.*(?:Overfull|undefined references|Citation .+ undefined|multiply defined).*", log, re.M)
        if issues:
            raise ValueError((name, issues))
        with pymupdf.open(PAPER / f"{name}.pdf") as pdf:
            if len(pdf) != count:
                raise ValueError((name, len(pdf)))
            text = " ".join(page.get_text() for page in pdf)
            check_text(name, text + str(pdf.metadata))
            for token in ("79.43", ".5681", "Anonymous ICME Submission"):
                if token not in text:
                    raise ValueError((name, token))
            for page in pdf:
                page.get_pixmap(dpi=120).save(preview / f"{name}-{page.number+1}.png")

    with TemporaryDirectory(dir=preview) as folder:
        stage = Path(folder)
        archive = stage / "supplementary.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as package:
            for name in FILES:
                path = (PAPER if name == "supplementary.pdf" else SOURCE) / name
                if path.suffix not in (".pdf", ".mp4"):
                    check_text(name, path.read_text(encoding="utf-8"))
                package.write(path, name)
        size = archive.stat().st_size
        if size >= 20_000_000:
            raise ValueError(size)
        with ZipFile(archive) as package:
            if package.namelist() != list(FILES) or package.testzip() is not None:
                raise ValueError("Unexpected members or damaged ZIP")
            package.extractall(stage)
        digest = sha256((PAPER / "supplementary.pdf").read_bytes()).hexdigest()
        if digest != sha256((stage / "supplementary.pdf").read_bytes()).hexdigest():
            raise ValueError("Supplement mismatch")
        subprocess.run([sys.executable, "scripts/reproduce_results.py"], cwd=stage,
                       env=dict(os.environ, MPLBACKEND="Agg"), check=True)
        archive.replace(PAPER / "supplementary.zip")
        print(f"{len(FILES)} files, {size} bytes, supplementary.pdf SHA256 {digest}")
