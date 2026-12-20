"""Compile the authors' separate ISPRS source archive into a new directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("source_zip",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--regenerated-figures",action="store_true",help="use the 20 PDFs from reproduce.py --figures")
a=p.parse_args()
exe=shutil.which("xelatex")
if not exe:
    p.error("Install XeLaTeX with the LaTeX packages and fonts listed in the paper source archive.")
out=a.output.resolve()
out.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(a.source_zip) as z:
    for n in z.namelist():
        if n.startswith("LaTeX/") and not n.endswith("/"):
            target=(out/n.removeprefix("LaTeX/")).resolve()
            if not target.is_relative_to(out):
                raise ValueError("Unsafe archive path")
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(n))
if a.regenerated_figures:
    for i in range(1,21):
        name=f"Figure_{i:02}.pdf"
        shutil.copyfile(ROOT/"figures/figures"/name,out/"figures"/name)
for f in ("proof","main","supplement"):
    with (out/(f+".build.log")).open("w") as log:
        for _ in range(2):
            subprocess.run([exe,"-no-shell-escape","-interaction=nonstopmode","-halt-on-error",f+".tex"],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
print("Compiled proof.pdf (two columns), main.pdf (line numbered), supplement.pdf in",out)
print("The submission PDFs include additional navigation postprocessing. Page breaks may vary with fonts and regenerated figures.")
