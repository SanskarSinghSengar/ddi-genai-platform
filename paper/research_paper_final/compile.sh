#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
bibtex output/research_paper
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
