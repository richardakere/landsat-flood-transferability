"""Render only the Nigeria locator and Landsat panels from the bundled inputs."""
from pathlib import Path
import fitz
from render import f1

if __name__ == '__main__':
    f1()
    root = Path(__file__).resolve().parent
    output = root/'png_300dpi'
    output.mkdir(exist_ok=True)
    with fitz.open(root/'figures'/'Figure_01.pdf') as pdf:
        pdf[0].get_pixmap(dpi=300, alpha=False).save(output/'Figure_01.png')
    print('Wrote figures/Figure_01.pdf and png_300dpi/Figure_01.png')
