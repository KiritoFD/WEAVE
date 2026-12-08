#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
export TEXINPUTS="template//;"
export BSTINPUTS="template//;"
export WSLENV="${WSLENV:+$WSLENV:}TEXINPUTS:BSTINPUTS"
pdflatex.exe -interaction=nonstopmode -halt-on-error paper.tex > /dev/null
bibtex.exe paper
pdflatex.exe -interaction=nonstopmode -halt-on-error paper.tex > /dev/null
pdflatex.exe -interaction=nonstopmode -halt-on-error paper.tex | grep -E "Overfull|Output written|Warning"
pdflatex.exe -interaction=nonstopmode -halt-on-error supplementary.tex > /dev/null
pdflatex.exe -interaction=nonstopmode -halt-on-error supplementary.tex | grep -E "Overfull|Output written|Warning"
