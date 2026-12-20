import fitz,json
from pathlib import Path
import os
from matplotlib.font_manager import FontProperties,findfont
os.chdir(Path(__file__).resolve().parent)
topics=['Study regions and Landsat observations','Five-frame classification workflow','Terrain, flood labels and geographic partitions','Spatial support in the test blocks','Eight-model comparison','Transfer between regions','Within-region susceptibility','Transfer into Sokoto','Transfer into Borno','Label budgets and adaptation','Exposure and reported impacts','Optical differences and model sensitivity','Capacity-matched transfer','Spatial uncertainty','Pretraining and reflectance scaling','Learning rates selected in the source region','Influence of individual test blocks','Sensitivity to the observation window','False alarms and missed positives','Variation across local validation samples']
d=fitz.open()
caps=json.loads(Path('captions.json').read_text())
blue=ink=(0,0,0)
for i,cap in enumerate(caps,1):
 f=fitz.open(f'figures/Figure_{i:02d}.pdf')
 p=d.new_page(width=792,height=684)
 for a,b in zip(['reg','bold'],['Regular','Bold']):
  p.insert_font(fontname=a,fontfile=findfont(FontProperties(family=['Liberation Sans','Arial','DejaVu Sans'],weight=b.lower() if b=='Bold' else 'normal')))
 p.insert_text((28,34),f'FIGURE  {i:02d}',fontname='bold',fontsize=12,color=blue)
 p.insert_text((134,35),topics[i-1],fontname='bold',fontsize=16.5,color=ink)
 p.draw_line((28,48),(764,48),color=blue,width=.8)
 p.show_pdf_page(fitz.Rect(26,64,766,584),f,0,keep_proportion=True)
 p.draw_line((28,600),(764,600),color=(0,0,0),width=.6)
 v=p.insert_textbox((28,611,764,676),cap,fontname='reg',fontsize=11.3,lineheight=1.23,color=ink)
 assert v>=0,(v,i)
d.set_toc([[1,f'{i:02d}   {t}',i] for i,t in enumerate(topics,1)])
d.set_metadata({'title':'Flood susceptibility transfer in Nigeria | Figures 1–20','author':'Richard Joshua Akeredolu, Homa Bahmani, Ao Yibin and Ologun Sodiq Babatunde'})
d.subset_fonts()
d.save('gallery.pdf',garbage=4,deflate=True)
