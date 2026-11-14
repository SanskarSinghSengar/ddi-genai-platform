@echo off
cd /d "%~dp0"
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
if errorlevel 1 exit /b %errorlevel%
bibtex output/research_paper
if errorlevel 1 exit /b %errorlevel%
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
if errorlevel 1 exit /b %errorlevel%
pdflatex -jobname=research_paper -interaction=nonstopmode -halt-on-error -output-directory=output main.tex
