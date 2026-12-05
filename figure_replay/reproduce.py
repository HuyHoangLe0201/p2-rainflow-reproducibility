from pathlib import Path
import os,shutil,subprocess,sys
out=Path(sys.argv[1]).resolve()
tex=shutil.which('pdflatex')
if not tex:raise SystemExit('Add pdfLaTeX to PATH')
out.mkdir(parents=True,exist_ok=False)
here=Path(__file__).resolve().parent
archive=here.parent/'P2_Reviewer_Reproducibility'
env=dict(os.environ,NUMBA_CACHE_DIR=str(out/'numba-cache'))
for script,args in [('transition.py',[archive,out/'transition.json']),('curves.py',[archive,out]),('draw.py',[out])]:
    subprocess.run([sys.executable,'-I','-B',str(here/script),*map(str,args)],check=True,env=env)
for _ in range(2):
    subprocess.run([tex,'-interaction=batchmode','-halt-on-error','seven_figures.tex'],cwd=out,check=True)
print(out/'seven_figures.pdf')
