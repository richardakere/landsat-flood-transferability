"""Run from any directory after installing requirements.txt."""
from pathlib import Path
import os,subprocess,sys
os.chdir(Path(__file__).resolve().parent)
for file in ['audit.py','render.py','gallery.py']:
    print('Running',file,flush=True)
    subprocess.run([sys.executable,file],check=True)
import fitz
out=Path('png_300dpi')
out.mkdir(exist_ok=True)
for i in range(1,21):
    f=Path('figures')/f'Figure_{i:02}.pdf'
    with fitz.open(f) as doc:
        assert len(doc)==1
        doc[0].get_pixmap(dpi=300,alpha=False).save(out/(f.stem+'.png'))
with fitz.open('gallery.pdf') as doc:
    assert len(doc)==20
print('Completed 20 individual PDFs, 20 PNG exports and the captioned gallery.')
