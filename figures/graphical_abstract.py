"""Draw the ISPRS graphical abstract from the Table S31 means, in the order used in Figure 5."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import pandas as pd
import numpy as np

base = Path(__file__).resolve().parent
df = pd.read_csv(base / 'data/distance/means.csv').set_index('model').rename(columns={'0-1':'transfer_near','>10':'transfer'})
labels = {'Prithvi FT + aux.':'Prithvi, fine-tuned + aux.', 'Frozen + aux.':'Prithvi, frozen + aux.',
          'Frozen optical':'Prithvi, frozen optical', 'CNN-LSTM':'CNN-LSTM',
          'Random forest':'Random forest','CNN-TAE':'CNN-TAE','XGBoost':'XGBoost','Static ResNet':'Static ResNet'}
assert set(labels)==set(df.index) and (df.transfer_near<df.transfer).all()
mpl.rcParams.update({'font.family':'Liberation Sans','pdf.fonttype':42,'axes.unicode_minus':False})
fig=plt.figure(figsize=(14,5.59),facecolor='white')
blue,orange,sea='#006698','#bd481c','#087b72'
def text(x,y,t,sz=15,bold=False,align='left'):
    fig.text(x,y,t,fontsize=sz,ha=align,va='center',color='#111111',weight='bold' if bold else 'normal')
text(.5,.932,'All eight models had lower mean transfer AUC with negatives near mapped floods',22,True,'center')
fig.add_artist(Line2D([.027,.973],[.862,.862],lw=1,color='#404040',transform=fig.transFigure))
text(.165,.795,'Four landscapes in Nigeria',16,True,'center')
m=fig.add_axes([.02,.24,.288,.505])
feat=next(f for f in json.loads((base/'raw/world.geojson').read_text())['features'] if f['properties']['ADMIN']=='Nigeria')
geom=feat['geometry']
for part in (geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]):
    x,y=zip(*part[0])
    m.fill(x,y,fc='#e7f1ee',ec='#25473e',lw=1.15)
# Approximate study windows from the graticule used in Figure 1.
for name,x,y,w,h,tx,ty in [('Kogi',6,6.5,2.5,2,5.05,9.35),('Anambra',6.5,5.5,1.3,1.3,10.75,4.48),
                           ('Sokoto',4.5,12,2,1.5,8.7,12.85),('Borno',12.5,10.5,2,2,10.05,10.55)]:
    m.add_patch(Rectangle((x,y),w,h,facecolor='#97cec2',edgecolor=sea,lw=1.4))
    m.annotate(name,xy=(x+w/2,y+h/2),xytext=(tx,ty),ha='center',va='center',fontsize=14,weight='bold',arrowprops=dict(arrowstyle='-',lw=1,color='black'),bbox=dict(fc='white',ec='none',pad=.5))
m.set(xlim=(1.5,15.6),ylim=(3.7,14.3),aspect='equal')
m.axis('off')
text(.165,.173,'12 directed transfers',16,True,'center')
text(.165,.101,'861 positive patches retained',14.5,False,'center')
fig.add_artist(Line2D([.317,.317],[.076,.808],lw=.8,color='#b3beba',transform=fig.transFigure))
text(.338,.792,'Mean transfer AUC',16,True)
for x,col,mark,lab in [(.562,blue,'o','Beyond 10 km (5,718)'),(.772,orange,'D','Within 1 km (265)')]:
    fig.add_artist(Line2D([x],[.792],marker=mark,color=col,ms=9,transform=fig.transFigure))
    text(x+.014,.792,lab,14.8)
ax=fig.add_axes([.595,.155,.353,.55])
ax.set(xlim=(.525,1.0),ylim=(-.5,7.5),yticks=[],xticks=[.6,.7,.8,.9])
ax.spines[:].set_visible(False)
ax.tick_params(axis='x',length=0,pad=5,labelsize=13.5)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dae0e1',linewidth=.8)
for j,(k,lab) in enumerate(labels.items()):
    y=7-j
    a,b=df.loc[k,['transfer_near','transfer']]
    ax.text(.514,y,lab,ha='right',va='center',fontsize=15.5)
    ax.plot([a,b],[y,y],lw=2.2,color='#a2afb6')
    for x,sgn,mark,col in [(a,-1,'D',orange),(b,1,'o',blue)]:
        ax.plot(x,y,marker=mark,color=col,ms=8)
        ax.text(x+sgn*.013,y,f'{x:.3f}',ha='left' if sgn>0 else 'right',va='center',fontsize=13.7)
text(.656,.045,'Same predictions in both evaluations. Only the negative sample changes.',14,False,'center')
fig.savefig(base/'Graphical_Abstract.pdf',metadata={'Title':'How reference sampling shapes transferability estimates for Landsat-based flood susceptibility models: evidence from four Nigerian landscapes'})
fig.savefig(base/'Graphical_Abstract.png',dpi=240)
