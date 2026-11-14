"""Validate source links and create an Overleaf-ready ZIP without project data."""
from pathlib import Path
import re, shutil, subprocess, zipfile

PROJECT=Path(__file__).resolve().parents[1]
REPO=PROJECT.parents[1]
MAIN=PROJECT/'main.tex'
text=MAIN.read_text(encoding='utf-8')
all_tex='\n'.join(p.read_text(encoding='utf-8') for p in PROJECT.rglob('*.tex'))
errors=[]
bib=(PROJECT/'references.bib').read_text(encoding='utf-8')
bibkeys=set(re.findall(r'@\w+\s*\{\s*([^,]+)',bib))
cites=set()
for group in re.findall(r'\\cite\w*\{([^}]+)\}',all_tex): cites.update(k.strip() for k in group.split(','))
for key in sorted(cites-bibkeys): errors.append(f'Missing bibliography key: {key}')
labels=set(re.findall(r'\\label\{([^}]+)\}',all_tex))
refs=set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',all_tex))
for label in sorted(refs-labels): errors.append(f'Unresolved LaTeX label: {label}')
for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):
    stem=PROJECT/'figures'/name
    if not stem.is_file() and not any(Path(str(stem)+ext).is_file() for ext in ('.pdf','.png','.jpg')):
        errors.append(f'Missing figure: {name}')
for name in re.findall(r'\\input\{([^}]+)\}',text):
    if not (PROJECT/name).is_file(): errors.append(f'Missing input: {name}')
for path in (PROJECT/'figures').glob('*.pdf'):
    if path.stat().st_size == 0: errors.append(f'Empty PDF asset: {path.name}')
if errors:
    raise SystemExit('\n'.join(errors))

tex=shutil.which('pdflatex')
build='not run: pdflatex was not found'
if tex:
    PROJECT.joinpath('output').mkdir(exist_ok=True)
    p=subprocess.run([tex,'-jobname=research_paper','-interaction=nonstopmode','-halt-on-error','-output-directory=output','main.tex'],cwd=PROJECT,text=True,capture_output=True)
    if p.returncode: raise SystemExit('Initial pdfLaTeX run failed:\n'+p.stdout[-4000:]+p.stderr[-2000:])
    bibtex=shutil.which('bibtex')
    if not bibtex: raise SystemExit('pdfLaTeX exists but bibtex is unavailable')
    p=subprocess.run([bibtex,'output/research_paper'],cwd=PROJECT,text=True,capture_output=True)
    if p.returncode: raise SystemExit('BibTeX failed:\n'+p.stdout[-3000:]+p.stderr[-1000:])
    for _ in range(2):
        p=subprocess.run([tex,'-jobname=research_paper','-interaction=nonstopmode','-halt-on-error','-output-directory=output','main.tex'],cwd=PROJECT,text=True,capture_output=True)
        if p.returncode: raise SystemExit('Final pdfLaTeX run failed:\n'+p.stdout[-4000:]+p.stderr[-2000:])
    pdf=PROJECT/'output/research_paper.pdf'
    built=PROJECT/'output/main.pdf'
    if built.exists() and not pdf.exists(): built.replace(pdf)
    if not pdf.exists(): raise SystemExit('LaTeX commands completed but PDF was not created')
    build='compiled successfully with pdfLaTeX/BibTeX; visual page review still required'
elif (PROJECT/'output/research_paper.pdf').is_file():
    build='verified compiled PDF already present; no rebuild performed in this packaging pass'

report=PROJECT/'evidence/validation_report.md'
previous=report.read_text(encoding='utf-8')
if '## Automated source validation' not in previous:
    previous += ('\n## Automated source validation\n\n- Citation keys, cross-reference labels, figure paths, and included LaTeX files: passed.\n'
                 f'- TeX build: {build}.\n')
    report.write_text(previous,encoding='utf-8')
else:
    previous=re.sub(r'- TeX build:.*',f'- TeX build: {build}.',previous)
    report.write_text(previous,encoding='utf-8')

zip_path=REPO/'DDI_Research_Paper_Overleaf.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for path in PROJECT.rglob('*'):
        if not path.is_file() or 'output' in path.relative_to(PROJECT).parts and path.suffix in {'.aux','.log','.bbl','.blg','.out','.toc'}:
            continue
        z.write(path,path.relative_to(PROJECT).as_posix())
print(f'Project: {PROJECT}')
print(f'Citation keys: {len(cites)}; figures: {len(list((PROJECT/"figures").glob("*.pdf")))} PDFs')
print(f'TeX build: {build}')
print(f'ZIP: {zip_path} ({zip_path.stat().st_size:,} bytes)')
