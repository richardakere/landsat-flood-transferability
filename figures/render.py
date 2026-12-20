"""Regenerate the Nigeria manuscript plates from the archived map panels and CSVs."""
import os,sys,json,math
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, patches as pa, lines as li, colors as mc, ticker as tick
from matplotlib.patches import FancyArrowPatch
from matplotlib import patheffects as pe
from PIL import Image
from shapely.geometry import box,shape
from itertools import product
import string
INK='#000000';GRAY='#000000';GRID='#d5dde2';blue='#08649b';teal='#008679';red='#c54b24';gold='#ce8d0d';purple='#785399';marine='#204976'
C=[blue,teal,red,purple];zones=['Kogi','Anambra','Sokoto','Borno'];code=['KO','AN','SO','BO'];Z=dict(zip(zones,code));zc=dict(zip(zones,C))
dirs=[(s,t) for t in zones for s in zones if s!=t];pairs=pd.MultiIndex.from_tuples(dirs,names=['source','target'])
dl=[Z[s]+' → '+Z[t] for s,t in dirs]
ml=['ViT-S','CNN-S'];MM=['vit_S','cnn_S']
per=['original','historical'];period=['Through 2024','Through 2018']
mpl.rcParams.update({'font.family':['Liberation Sans' if any(f.name=='Liberation Sans' for f in mpl.font_manager.fontManager.ttflist) else 'DejaVu Sans'],'font.size':9.5,'axes.linewidth':.62,'axes.edgecolor':GRAY,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':8.6,'ytick.labelsize':8.6,'axes.labelsize':9.2,'axes.titleweight':'bold','axes.titlesize':10.4,'grid.color':GRID,'grid.linewidth':.46,'axes.axisbelow':True,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'pdf.compression':9,'savefig.facecolor':'white','mathtext.fontset':'dejavusans','axes.unicode_minus':True})
def read(k):return pd.read_csv('data/'+k+'.csv')
def raw(k):return np.asarray(Image.open('raw/'+k+'.png').convert('RGB'))
def panel(a,n,t,sz=10.4,pad=6):
 a.set_title('('+string.ascii_lowercase[n]+')  '+t,loc='left',fontsize=sz,pad=pad)
def simple(a,axis='y'):
 a.spines[['top','right']].set_visible(False)
 a.grid(axis=axis)
def line(c,t,m='o',ls='-',lw=1.6):
 return li.Line2D([],[],color=c,label=t,marker=m,ms=4,lw=lw,ls=ls)
def legend(f,handles,y=1,n=None,sz=9.4):
 return f.legend(handles=handles,ncol=n or len(handles),loc='lower center',bbox_to_anchor=(.5,y),frameon=False,handlelength=2.1,handletextpad=.5,columnspacing=1.55,borderaxespad=0,fontsize=sz)
def patch(c,txt,**kw):return pa.Patch(facecolor=c,label=txt,**kw)
def save(f,num):
 for label in f.findobj(match=mpl.text.Text):
  if label.get_color()=='white':
   label.set_bbox(dict(fc='white',ec='none',pad=.12))
  if num != 4 or label.get_color() not in (blue,red):
   label.set_color('black')
 P('figures').mkdir(exist_ok=True); P('check').mkdir(exist_ok=True)
 name=f'Figure_{num:02}'
 f.savefig('figures/'+name+'.pdf',bbox_inches='tight',pad_inches=.035,dpi=420,metadata={'Title':name,'Creator':'Matplotlib'})
 f.savefig('check/'+name+'.png',bbox_inches='tight',pad_inches=.035,dpi=116)
 plt.close(f)
def fig(w,h):return plt.figure(figsize=(w,h))
def words(f,x,y,txt,sz=9,c=INK,bold=False,ha='center',**kw):
 return f.text(x,y,txt,ha=ha,va='center',fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
def mapax(a,data):
 a.imshow(data,interpolation='none');a.axis('off')
def geo(a,bounds,af=False):
 with open('raw/world.geojson') as stream:q=json.load(stream)
 west,south,east,north=bounds
 clip=box(*bounds)
 a.set_facecolor('#c6e4ee')
 for ent in q['features']:
  if not ent['geometry']:continue
  sh=shape(ent['geometry'])
  if not sh.intersects(clip):continue
  area=sh.intersection(clip)
  ng=ent['properties']['ADMIN']=='Nigeria'
  for part in getattr(area,'geoms',[area]):
   if not hasattr(part,'exterior'):continue
   x,y=part.exterior.xy
   a.fill(x,y,facecolor=(teal if af else '#fdfbf0') if ng else '#e4e5df',edgecolor=INK if ng else '#a0a8a6',lw=.78 if ng else .35,zorder=2 if ng else 1)
 a.set(xlim=(west,east),ylim=(south,north))
 a.set_aspect('equal')
 if af:a.set(xticks=[],yticks=[])
 else:
  a.set_xticks([4,6,8,10,12,14],[f'{v}°E' for v in [4,6,8,10,12,14]])
  a.set_yticks([4,6,8,10,12,14],[f'{v}°N' for v in [4,6,8,10,12,14]])
  a.set_axisbelow(False);a.grid(c='#9eafba',lw=.35,ls=':')
def link_extent(figure, overview, detail):
 """Frame the actual detail view using the shared longitude/latitude axes."""
 west, east = detail.get_xlim()
 south, north = detail.get_ylim()
 stroke = '#242e34'
 halo = [pe.withStroke(linewidth=1.85, foreground='white')]
 frame = pa.Rectangle((west, south), east-west, north-south, fill=False,
                      ec=stroke, lw=.85, zorder=6, path_effects=halo)
 overview.add_patch(frame)
 # The two right corners of this geographic box expand to the left edge of panel b.
 for latitude, edge in ((north, 1), (south, 0)):
  connector = pa.ConnectionPatch(
      xyA=(east, latitude), coordsA=overview.transData,
      xyB=(0, edge), coordsB=detail.transAxes,
      color=stroke, lw=.6, clip_on=False, zorder=5,
      path_effects=[pe.withStroke(linewidth=1.55, foreground='white')])
  figure.add_artist(connector)

def f1():
 f=fig(7.45,5.15)
 a=f.add_axes([.002,.428,.32,.562]);geo(a,(-19,-36,54,38),True);panel(a,0,'Nigeria in Africa')
 b=f.add_axes([.365,.434,.64,.562]);geo(b,(2,3.28,15.3,14.9))
 b.yaxis.tick_right()
 panel(b,1,'Study regions')
 link_extent(f,a,b)
 a.annotate('Nigeria',xy=(b.get_xlim()[0],b.get_ylim()[0]),xytext=(-12,-10),ha='left',color=INK,fontsize=9,
            weight='bold',arrowprops=dict(arrowstyle='-',lw=.7,color=INK,shrinkB=0))
 for la,x,y in [('N I G E R',8.5,14.2),('Gulf of Guinea',4.45,4.14),('CAMEROON',12.75,6.25),('BENIN',2.45,9)]:
  b.text(x,y,la,ha='center',va='center',rotation=90 if la=='BENIN' else 0,color=GRAY,fontsize=7.6)
 # Approximate extents digitised from the labelled graticule in raw/landsat.png, panel B.
 for i,(x0,y0,x1,y1,tx,ty) in enumerate([
   (6,6.5,8.5,8.5,5.25,9.55),(6.5,5.5,7.8,6.8,10.27,5.02),
   (4.5,12,6.5,13.5,8.92,12.37),(12.5,10.5,14.5,12.5,10.28,10.39)]):
  x=(x0+x1)/2;y=(y0+y1)/2
  b.add_patch(pa.Rectangle((x0,y0),x1-x0,y1-y0,ec=C[i],lw=1.25,fc=mc.to_rgba(C[i],.14),zorder=5))
  b.plot([x,tx],[y,ty],c=INK,lw=.74,zorder=6)
  b.plot(x,y,marker='+',mew=1.2,ms=6,c=INK,zorder=7)
  for dy,lab,sz,wt in [(.21,zones[i],9.4,'bold'),(-.24,f'{y:.2f}°N  {x:.2f}°E',8.05,'normal')]:
   b.text(tx,ty+dy,lab,ha='center',va='center',fontsize=sz,weight=wt,
          bbox=dict(fc='white',ec='none',pad=.7),zorder=8)
 b.plot([3.05,5.75],[5.02]*2,c=INK,lw=2.1);b.text(4.4,5.25,'300 km',ha='center',fontsize=7.5)
 b.annotate('N',xy=(14.65,14.55),xytext=(14.65,13),ha='center',fontsize=9,weight='bold',arrowprops=dict(arrowstyle='-|>',color=INK))
 ras=raw('landsat')
 for i,(x,y) in enumerate([(1166,34),(1612,34),(1166,489),(1612,489)]):
  a=f.add_axes([i*.252,.008,.241,.347]);mapax(a,ras[y:y+433,x:x+432])
  a.text(.5,-.096,['1,363','1,853','680','711'][i]+' mm per year',transform=a.transAxes,ha='center',fontsize=9.2)
 save(f,1)
def f2():
 f=fig(7.65,5.19);a=f.add_axes([0,0,1,1]);a.set(xlim=(0,765),ylim=(519,0));a.axis('off')
 def txt(x,y,t,sz=9.5,c=INK,b=False,ha='center'):
  a.text(x,y,t,fontsize=sz,color=c,weight='bold' if b else 'normal',va='center',ha=ha)
 def arr(x,y,X,Y,c=GRAY):
  a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=10,linewidth=1.08,color=c,shrinkA=1,shrinkB=1))
 def rect(x,y,w,h,c,fill='white'):
  a.add_patch(pa.Rectangle((x,y),w,h,ec=c,fc=fill,lw=1))
 def col(x,y,n,step,c,r=6):
  yy=np.arange(n)*step+y
  for u in yy:a.add_patch(pa.Circle((x,u),r,facecolor='white',edgecolor=c,lw=1.25,zorder=5))
  return yy
 def connect(x,yy,x1,yy1,c=GRAY):
  for y in yy:
   for u in yy1:a.plot([x,x1],[y,u],c=c,lw=.54,alpha=.52,zorder=1)
 txt(1,15,'(a)  Five optical frames',11,INK,True,'left');txt(278,15,'(b)  Temporal encoders',11,INK,True,'left')
 txt(555,15,'(c)  Classification head',11,INK,True,'left')
 for x1,x2 in [(0,247),(277,522),(555,765)]:a.plot([x1,x2],[31,31],lw=.7,c=GRAY)
 # One schematic grid per frame. No fabricated satellite observations.
 for k in range(5):
  x=10+22*k;y=105-12*k
  for layer in range(5,-1,-1):
   rect(x-layer*1.5,y+layer*1.5,88,88,blue,'#e7f3f9')
  for q in range(1,4):
   a.plot([x+q*22]*2,[y,y+88],lw=.56,c=blue);a.plot([x,x+88],[y+22]*2,lw=.56,c=blue)
 txt(94,224,'6 bands per frame',10,INK,True)
 txt(94,246,'32 × 32 to 64 × 64 pixels',9)
 txt(94,266,'Fixed reflectance scaling',9)
 arr(190,102,270,102);a.plot([225,225,266],[102,242,242],c=GRAY,lw=1.05);arr(250,242,270,242)
 for i,(y,t,c) in enumerate([(53,'Vision transformer',blue),(193,'Temporal CNN',red)]):
  txt(392,y,t,10.7,c,True)
  if i==0:
   for j,lab in enumerate(['16 tokens','per frame','+ 1 CLS total']):
    txt(309,y+27+17*j,lab,8.8)
   arr(342,104,364,104,c)
   for dx in (8,4,0):rect(368+dx,80-dx,66,58,c,'#eaf5fa')
   txt(401,99,'Attention',8.5,c,True);txt(401,118,'+ MLP',8.5,c)
   arr(443,104,465,104,c);txt(492,105,'CLS +\nmean',9.2,c,True)
   txt(393,157,'12 or 24 encoder blocks',9)
  else:
   for j in range(4):rect(280+j*15,216+j*4,9,56-j*8,c,'#fae5db')
   arr(340,242,361,242,c)
   for j in range(5):
    rect(366+14*j,219,11,45,c,'#fbece5')
   rect(380,214,39,55,c,'none')
   arr(438,242,460,242,c);txt(490,242,'Max +\nmean',9.2,c,True)
   txt(394,286,'Shared frame encoder + temporal Conv1d',8.9)
  a.plot([519,539,539],[y+50,y+50,173],lw=1.2,c=c)
 arr(539,173,571,173);txt(578,62,'Fused',9,INK,True);txt(578,78,'input',9)
 txt(659,62,'256 units',9,INK,True);txt(659,78,'GELU + dropout',8.6);txt(742,130,'Score',9.6,INK,True)
 yc=col(581,102,8,20,blue);yh=col(659,103,8,23,gold,7);yo=col(740,182,1,20,teal,10)
 connect(581,yc,659,yh,blue);connect(659,yh,740,yo,gold)
 ya=col(581,267,2,19,teal);connect(581,ya,659,yh,teal)
 txt(730,217,'Sigmoid',9)
 txt(2,313,'(d)  Physiographic summaries',10.5,INK,True,'left')
 for x,lab in [(4,'4 indices'),(95,'2 rainfall'),(180,'4 terrain')]:
  rect(x,337,77,34,teal,'#e8f5ef');txt(x+38,354,lab,9,teal,True)
 arr(263,354,295,354);txt(366,354,'Annual patch means',9.4,INK,True);arr(439,354,463,354)
 txt(522,354,'Mean and SD\nover years',9.4,teal,True)
 a.plot([578,608,608,581],[354,354,307,307],lw=1.1,c=teal);arr(581,307,581,294,teal)
 txt(678,353,'20 features',10,teal,True)
 a.plot([0,765],[389,389],color=GRAY,lw=.65)
 txt(2,410,'(e)  Observation windows',10.5,INK,True,'left')
 for i,(y,years,lab,c) in enumerate([(448,[2000,2006,2012,2018,2024],'Original',blue),(493,[2000,2004,2009,2014,2018],'Historical',teal)]):
  txt(6,y,lab,9.4,c,True,'left');X=[130+(v-2000)*25 for v in years];a.plot([130,730],[y]*2,c=GRID,lw=1.2)
  a.plot(X,[y]*5,'o-',markersize=5,c=c)
  for u,d in zip(X,years):txt(u,y-14,str(d),8.8,c)
 save(f,2)
bounds=[(77,4,1162,882),(73,4,940,875),(73,7,1188,870),(72,7,927,877)]
def f3():
 f=fig(7.7,6.4)
 for j,z in enumerate(zones):
  x,y=[.0,.55][j%2],.515-(j//2)*.52
  a=f.add_axes([x,y,[.53,.45][j%2],.457])
  mapax(a,raw('M03_'+str(j)));panel(a,j,z+'   /   UTM '+('31N' if j==2 else '33N' if j==3 else '32N'),10)
 legend(f,[patch('#2364b4','GFD inundation'),patch('#faf0e8','Test',edgecolor=red,hatch='///'),patch('#bee6d8','Validation',edgecolor=teal),patch('#efefef','Training',edgecolor=GRAY)],-.066)
 save(f,3)
def f4():
 f=fig(7.8,6.23)
 d=read('F10_sensitivity').query("metric=='auc'")
 for j,z in enumerate(zones):
  sub=d[d.target==z]
  a=f.add_axes([.001,.78-.25*j,.196,.192])
  a.axis('off')
  a.text(0,.86,'('+string.ascii_lowercase[j]+') '+z,weight='bold',fontsize=10.4)
  a.text(0,.57,'%d positives'%sub.removed_positive.sum(),fontsize=9.5,color=blue,weight='semibold')
  a.text(0,.34,'{:,} negatives'.format(sub.removed_negative.sum()),fontsize=9.3)
  a.text(0,.08,'Max. share %.1f%%'%(100*sub.removed_positive.max()/sub.removed_positive.sum()),fontsize=9.5,color=red,weight='semibold')
  img=raw('M03_'+str(j));l,t,r,b=bounds[j]
  for k,row in enumerate(sub.itertuples()):
   a=f.add_axes([.21+.265*k,.80-.25*j,.241,.18])
   block=int(row.block);i=(block-1)%4;h=(block-1)//4
   x=int(l+(r-l)*i/4);y=int(t+(b-t)*h/4)
   crop=img[y:y+round((b-t)/4),x:x+round((r-l)/4)]
   mapax(a,crop)
   for fract,c in [(1,GRID),(row.removed_positive/sub.removed_positive.sum(),blue)]:a.plot([0,fract],[-.157]*2,lw=2.8,c=c,transform=a.transAxes,clip_on=False,solid_capstyle="butt")
   a.text(.5,-.107,'Block %s    %d / %d'%(block,row.removed_positive,row.removed_negative),ha='center',transform=a.transAxes,fontsize=8.8,weight='bold' if row.removed_positive==sub.removed_positive.max() else 'normal')
 save(f,4)
def f5():
 from distance_figure import draw
 save(draw(),5)
def f6():
 d=read('F05_transfer');f=fig(7.66,6.25)
 xy=[(7.25,7.5),(7.15,6.15),(5.5,12.75),(13.5,11.5)]
 for i,z in enumerate(zones):
  x,y=(i%2)*.508,.548-(i//2)*.51
  a=f.add_axes([x+.022,y,.454,.401]);geo(a,(2,3.6,15.5,14.8));a.set_xticks([4,8,12],['4°E','8°E','12°E']);a.set_yticks([5,9,13],['5°N','9°N','13°N'])
  panel(a,i,'Trained in '+z)
  for j,(u,v) in enumerate(xy):
   if i==j:continue
   a.annotate('',(u,v),xy[i],arrowprops=dict(arrowstyle='-|>',lw=1.3,color='#384f63',shrinkA=4,shrinkB=4,connectionstyle='arc3,rad=0.08'),zorder=3)
  for j,(u,v) in enumerate(xy):
   a.scatter(u,v,marker='s' if i==j else 'o',s=46 if i==j else 25,c=INK if i==j else teal,edgecolor='white',lw=.6,zorder=5)
   tx,ty=[(10.48,8.25),(5.2,4.9),(4.6,13.7),(13.2,12.99)][j]
   if i==j:a.text(tx,ty,z,fontsize=9.3,ha='center',va='center',weight='bold',zorder=6)
   else:
    b=d[(d.source==z)&(d.target==zones[j])].iloc[0]
    a.text(tx,ty+.36,zones[j],ha='center',weight='bold',fontsize=8.6,zorder=7,bbox=dict(fc='white',ec='none',alpha=.86,pad=.3))
    for k,col in enumerate(['Prithvi FT + aux.','CNN-LSTM']):
     a.text(tx+(k-.5)*2.28,ty-.35,'%.3f'%b[col],ha='center',va='center',color=[blue,red][k],fontsize=8.6,weight='bold',zorder=7,bbox=dict(fc='white',ec='none',alpha=.89,pad=.25))
 legend(f,[line(INK,'Training zone','s','None'),line(teal,'Target','o','None'),line('black','Left value  ·  Prithvi',None,'None'),line('black','Right value  ·  CNN-LSTM',None,'None')],-.06)
 save(f,6)
def f7():
 f=fig(7.8,6.45)
 for j,z in enumerate(zones):
  a=f.add_axes([[0,.55][j%2],.541-.516*(j//2),[.535,.449][j%2],.464])
  mapax(a,raw('M06_'+str(j)));panel(a,j,z+'   /   local Prithvi',10.4)
 x=raw('key');colors=['#f7f1e3','#f3c98b','#e98a4c','#c4462f','#6e1f1e']
 legend(f,[patch(c,t,edgecolor='#c7bca4',lw=.45) for c,t in zip(colors,['0–0.2','0.2–0.4','0.4–0.6','0.6–0.8','0.8–1'])]+[line('#2664c1','GFD extent',None)],-.044,sz=9.3)
 save(f,7)
def transfer(j):
 f=fig(7.8,[4.75,5.78][j]);z=zones[2+j]
 im=raw('M07_'+str(j));h=[294,386][j]
 for k,ix in enumerate([0,2,4,1,3,5]):
  row,col=divmod(k,3)
  x0=[84,478,871,1265,1659,2052][ix]
  a=f.add_axes([.02+.34*col,.607-row*.48,.302,.39 if not j else .421])
  a.imshow(im[:h,x0:x0+374],interpolation='none')
  a.set_xticks([94,277] if j==0 else [96,280],['5°E','6°E'] if j==0 else ['13°E','14°E'])
  a.set_yticks([100,194] if j==0 else [99,287],(['13°N','12.5°N'] if j==0 else ['12°N','11°N']) if col==0 else ['',''])
  a.tick_params(length=2,pad=2,labelbottom=(row==1))
  panel(a,k,['GFD event union','Local Prithvi','Kogi · Prithvi','Kogi · CNN-LSTM','Anambra · Prithvi','Anambra · CNN-LSTM'][ix],9.9,4)
 bar=f.add_axes([.394,.001,.557,.029])
 bar.imshow(raw('key')[1107:1116,899:1802],extent=(0,1,0,1),interpolation='none',aspect='auto')
 bar.set(yticks=[],xticks=np.arange(0,1.01,.2));bar.tick_params(labelsize=8.5,length=2)
 words(f,.31,.014,'Score',9.2,INK,True);words(f,.118,.014,'GFD footprint',9.2,INK,True)
 f.add_artist(pa.Rectangle((.022,.001),.028,.029,color='#0048b8',transform=f.transFigure))
 words(f,.52,1.125 if j else 1.107,z+'   /   reference and transferred susceptibility',11.2,INK,True)
 save(f,j+8)
def f8():transfer(0)
def f9():transfer(1)
def trace_style(k,colors,markers,dashed=False):
 # Preserve the observed samples and allow overlaid series to show through.
 return dict(color=colors[k],marker=markers[k],lw=.82,ms=3.4 if k!=1 else 3.9,
             markerfacecolor='white' if k in (1,2) else colors[k],
             markeredgewidth=.78,solid_capstyle='round',solid_joinstyle='round',
             ls=(0,(4,2.4)) if dashed else '-')

def fine_axis(a):
 a.spines[['top','right']].set_visible(False)
 a.spines[['left','bottom']].set_linewidth(.5)
 a.tick_params(width=.48,length=2.6,pad=3.2)
 a.grid(axis='y',color='#c7d1d7',lw=.36)

def f10():
 f,A=plt.subplots(2,3,figsize=(7.9,4.92))
 f.subplots_adjust(left=.075,right=.989,wspace=.32,hspace=.48,top=.82,bottom=.105)
 d=read('F08_budget');r=read('F08_adaptation');target=read('F08_target_only').set_index('target')
 n=[50,100,200,400];x=np.arange(4);colors=[blue,'#b87500',teal,red];mk=['o','^','s','D']
 for j,a in enumerate(A.flat):
  if j<2:
   cols=['full','head','target_only','CNN_LSTM']
   yy=[d[c if not j else 'humid_dry_'+c] if not (j==1 and k==1) else None for k,c in enumerate(cols)]
  else:
   z=zones[j-2];sub=r[r.target==z]
   yy=[[sub[m+'_'+str(t)].mean() for t in n] for m in ['full','head']]+[target.loc[z].values,None]
  for k,v in enumerate(yy):
   if v is not None:a.plot(x,v,**trace_style(k,colors,mk,k==1))
  ticks=[[.94,.95,.96],[.91,.92,.93],[.974,.976,.978,.980],[.992,.993,.994,.995],[.974,.977,.980,.983],[.84,.86,.88,.90]]
  a.margins(x=.085,y=.16)
  a.set_yticks(ticks[j])
  if j==5:a.set_ylim(.832,.905)
  a.yaxis.set_major_formatter(tick.FormatStrFormatter('%.3f' if j in [2,3,4] else '%.2f'))
  a.set_xticks(x,n);fine_axis(a);panel(a,j,(['All transfers','Humid to dry']+zones)[j])
  if j%3==0:a.set_ylabel('Test AUC')
 legend(f,[li.Line2D([],[],label=t,**trace_style(i,colors,mk,i==1)) for i,t in enumerate(['Full adaptation','Head only','Target only','CNN-LSTM'])],.93)
 words(f,.535,.008,'Labelled target patches',9.6)
 save(f,10)
def f11():
 f=fig(7.75,5.38);im=raw('Impact_maps')
 d=read('F09_LGA')
 for i,(left,top,right,bot) in enumerate([(95,111,743,823),(886,111,1396,823),(1480,246,2091,685)]):
  a=f.add_axes([[0,.329,.648][i],[.448,.448,.583][i],[.337,.294,.355][i],[.515,.515,.384][i]]);mapax(a,im[top:bot,left:right]);panel(a,i,['Kogi   (9 LGAs)','Anambra   (6 LGAs)','Borno   (6 LGAs)'][i])
  b=f.add_axes([.057+.327*i,.063,.252,.278])
  q=d[d.zone==zones[[0,1,3][i]]]
  cols=['Prithvi','GFD','CNN_LSTM']
  ranks=q[['affected']+cols].rank(pct=True)
  b.plot([0,1],[0,1],'--',color=GRAY,lw=.85)
  for k,name in enumerate(cols):
   b.scatter(ranks[name],ranks.affected,marker=['o','s','^'][k],s=[36,30,26][k],facecolors=[teal,'none','none'][k],edgecolors=[teal,blue,red][k],lw=1.12)
  b.set(xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],xlim=(-.016,1.06),ylim=(-.03,1.06))
  if i==0:b.set_ylabel('Affected rank / n')
  simple(b,'both');panel(b,3+i,'Prithvi   ρ = '+['0.80','0.93','0.60'][i],9.8)
 legend(f,[line(c,t,m,'None') for c,t,m in zip([teal,blue,red],['Prithvi','GFD','CNN-LSTM'],['o','s','^'])],-.082)
 words(f,.51,-.008,'Exposure rank / n',9.5)
 a=f.add_axes([.777,.436,.127,.105])
 pal=im[np.ix_([338,430,517],[2296,2380,2488])]
 a.imshow(pal,aspect='auto',interpolation='nearest')
 a.set_xticks([0,1,2],['L','M','H']);a.set_yticks([0,1,2],['H','M','L'])
 a.tick_params(length=0,pad=1,labelsize=7.5)
 a.set_ylabel('Impact',fontsize=8.3,labelpad=1);a.set_xlabel('Exposure',fontsize=8.3,labelpad=1)
 for v in [.5,1.5]:a.axvline(v,c='white',lw=1);a.axhline(v,c='white',lw=1)
 for spine in a.spines.values():spine.set_visible(False)
 save(f,11)
def f12():
 d=read('S2_sensors')
 f,A=plt.subplots(2,2,figsize=(7.8,5.24));f.subplots_adjust(left=.085,right=.988,wspace=.26,hspace=.45,top=.85,bottom=.11)
 for j,p in enumerate(['L7_L8','L8_HLS']):
  a=A[0,j];panel(a,j,['Landsat 8 − Landsat 7  ·  2014','HLS L30 − Landsat 8  ·  2018'][j],10)
  for k,z in enumerate(zones):
   sub=d[(d.pair==p)&(d.zone==z)]
   a.plot(np.arange(6),sub.signed,**trace_style(k,C,'os^D'))
  a.set_xticks(np.arange(6),sub.band,fontsize=8.25);fine_axis(a);a.axhline(0,c=INK,lw=.47);a.set_ylim(-.032,.048)
  a.set(ylabel='Reflectance difference')
 legend(f,[li.Line2D([],[],label=z,**trace_style(k,C,'os^D')) for k,z in enumerate(zones)],.926)
 h=read('S3_offsets')
 for j,m in enumerate(['Prithvi','CNN-LSTM']):
  a=A[1,j];sub=h[h.model==m]
  panel(a,j+2,m+'   /   optical offsets',10)
  for k,(v,c) in enumerate(zip(['original','observed','reversed'],[INK,teal,red])):
   a.errorbar(np.arange(4)+.19*(k-1),sub[v+'_mean'],yerr=sub[v+'_sd'],fmt='os^'[k],c=c,ms=3.55,lw=.64,mew=.68,capsize=1.9)
  a.set_xticks(np.arange(4),['KO→SO','KO→BO','AN→SO','AN→BO'])
  a.axhline(.5,c=GRAY,ls='--',lw=.5);a.set(ylim=(.25,1.03),ylabel='Test AUC',xlim=(-.5,3.5));fine_axis(a)
 legend(f,[li.Line2D([],[],color=c,label=t,marker=m,ls='None',ms=3.55,mew=.68) for c,t,m in zip([INK,teal,red],['Original','Observed offset','Reversed offset'],'os^')],-.04)
 save(f,12)
def rows(a,j,t,limits,ticks=None,labels=True):
 panel(a,j,t,9.9)
 for ii in [0,6]:a.axhspan(ii-.5,ii+2.5,fc='#edf3f6',ec='none',zorder=0)
 for y in [2.5,5.5,8.5]:a.axhline(y,c='#a7b6bf',lw=.54)
 a.set_ylim(11.55,-.55);a.set_xlim(*limits);a.set_yticks(np.arange(12),dl if labels else ['']*12)
 if ticks is not None:a.set_xticks(ticks)
 a.tick_params(axis='y',length=0,labelsize=8.8);simple(a,'x')
def curve(a,x,c,k,join=True,ls='-',lw=1.25):
 y=np.arange(12)
 if join:
  for i in range(0,12,3):
   a.plot(x[i:i+3],y[i:i+3],c=c,lw=lw,ls=ls)
 a.plot(x,y,marker=['o','s','^','D'][k],color=c,mfc='white' if k%2 else c,ms=4.6,ls='None',mew=1.1)
def reindex(d):
 return d.set_index(['source','target']).loc[pairs]
def f13():
 d=read('F11_radar')
 f,A=plt.subplots(2,3,figsize=(7.7,6.52));f.subplots_adjust(left=.105,right=.99,hspace=.34,wspace=.14,bottom=.068,top=.895)
 for j,a in enumerate(A.flat):
  k=j%3;metric=['auc','hard2km'][j//3]
  rows(a,j,['22M','87M','305M'][k]+['   /   full','   /   near'][j//3],(.48,1.024),[.5,.6,.7,.8,.9,1],not k)
  for q,fam in enumerate(['vit_','cnn_']):
   u=reindex(d[d.model==fam+'SBL'[k]])[metric].values
   curve(a,u,[blue,red][q],q,ls=['-','--'][q])
  if j>=3:a.set_xlabel('Transfer AUC')
 legend(f,[line(blue,'Vision transformer'),line(red,'Temporal CNN','s','--')],.957)
 save(f,13)
def f14():
 d=read('spatial/conditional_ranges');d=d[d['first']=='vit_S']
 f,A=plt.subplots(1,3,figsize=(7.88,4.37));f.subplots_adjust(left=.1,right=.995,wspace=.18,bottom=.12,top=.85)
 for j,a in enumerate(A):
  rows(a,j,['5 km cells','10 km cells','20 km cells'][j],(-.103,.215),[-.1,0,.1,.2],j==0);a.axvline(0,color=INK,lw=.75)
  for k,(m,col) in enumerate(zip(['auc','hard2km'],[blue,red])):
   u=reindex(d[(d.metric==m)&(d.tile_km==[5,10,20][j])])
   y=np.arange(12)+(k-.5)*.32
   a.hlines(y,u.p025,u.p975,color=col,lw=1.15);a.plot(u.gap,y,'os'[k],color=col,ms=4)
  a.set_xlabel('AUC difference')
 legend(f,[line(blue,'All negatives'),line(red,'Within 2 km','s')],.924)
 save(f,14)
def f15():
 d=read('factorial/transfer_by_direction')
 f,A=plt.subplots(2,3,figsize=(7.9,4.9));f.subplots_adjust(left=.08,right=.99,top=.84,bottom=.09,wspace=.22,hspace=.45)
 for j,a in enumerate(A.flat):
  k=j%3;met=['auc','hard2km'][j//3];sub=d.source.isin(zones[:2])&d.target.isin(zones[2:])
  p=d[[np.ones(len(d),bool),sub,~sub][k]].groupby('cell')[met].mean()
  panel(a,j,['All 12','Humid to dry','Other eight'][k]+['   /   full','   /   near'][j//3],9.7)
  for g,sc in enumerate(['fixed','source']):
   vals=[p['pt_'+sc+'_'+rate]-p['rnd_'+sc+'_'+rate] for rate in ['1e-5','1e-4']]
   xx=np.arange(2)+.19*(2*g-1)
   a.bar(xx,vals,width=.34,color=[blue,red][g])
   for x,v in zip(xx,vals):
    a.text(x,v+np.sign(v)*.006,'%+.3f'%v,ha='center',va='bottom' if v>=0 else 'top',fontsize=8.3,color=[blue,red][g],weight='bold')
  a.axhline(0,c=INK,lw=.7);simple(a);a.set_xticks([0,1],[r'$10^{-5}$',r'$10^{-4}$']);a.set(xlim=(-.54,1.54),ylim=(-.191,.123),yticks=[-.15,-.1,-.05,0,.05,.1])
  if k==0:a.set_ylabel('PT − random AUC')
  else:a.tick_params(labelleft=False)
 legend(f,[patch(blue,'Fixed HLS scaling'),patch(red,'Source normalization')],.935)
 words(f,.54,-.01,'Encoder learning rate',9.4)
 save(f,15)
def f16():
 d=read('F13_radar')
 f,A=plt.subplots(1,4,figsize=(7.88,4.85));f.subplots_adjust(left=.1,right=.988,wspace=.18,top=.844,bottom=.127)
 for j,a in enumerate(A):
  m=['auc','hard2km'][j%2]
  rows(a,j,['Fixed','Source'][j//2]+['  /  full','  /  near'][j%2],(.405,1.02),[.5,.7,.9],j==0)
  u=d[d.scaler==['fixed','source'][j//2]]
  cols=[reindex(u[u.init==k])[m].values for k in ['pretrained','random']]
  for y,(x1,x2) in enumerate(zip(*cols)):
   a.plot([x1,x2],[y]*2,c=GRAY,lw=1)
  for k,x in enumerate(cols):curve(a,x,[teal,purple][k],k,False)
  a.set_xlabel('Transfer AUC')
 legend(f,[line(teal,'Pretrained ViT-L','o','None'),line(purple,'Random ViT-L','s','None')],.932)
 save(f,16)
def f17():
 d=read('F10_sensitivity')
 f=fig(7.8,5.44)
 for j,z in enumerate(zones):
  y=.753-.247*j; sub=d[(d.target==z)&(d.metric=='auc')]
  a=f.add_axes([.0,y,.224,.202]);im=raw('M03_'+str(j));l,t,r,b=bounds[j];mapax(a,im[t:b,l:r])
  a.text(.5,1.055,z,fontsize=9.3,ha='center',transform=a.transAxes,weight='bold')
  for k,col in enumerate(['after','macro_after']):
   a=f.add_axes([.323+.363*k,y+.006,.296,.176])
   for g,metric in enumerate(['auc','hard2km']):
    dd=d[(d.target==z)&(d.metric==metric)].set_index('block').reindex(sub.block)
    v=dd[col].values;base=[.03761577,.03474308][k] if not g else [.02190288,.00509361][k]
    yy=np.arange(3)+.34*(g-.5)
    c=[blue,red][g]
    a.hlines(yy,base,v,color=c,lw=1.5);a.plot(v,yy,'os'[g],c=c,ms=4.4)
    a.axvline(base,lw=.82,color=c,ls='--')
    for yi,val in zip(yy,v):
     if not np.isfinite(val):a.text(.058,yi,'—',va='center',ha='right',color=c,fontsize=7.8)
   a.set(xlim=(-.012,.062),ylim=(2.51,-.52));a.set_xticks([0,.02,.04,.06]);a.tick_params(labelbottom=j==3,length=2);a.set_yticks([0,1,2],['ID '+str(int(v)) for v in sub.block]);a.axvline(0,c=INK,lw=.7);simple(a,'x')
   if j==0:panel(a,k,['ViT-S − CNN-S','Pretrained − random ViT-L'][k],10,9)
   if j==3:a.set_xlabel('AUC gap after deletion',labelpad=2)
 legend(f,[line(blue,'Full'),line(red,'Near','s'),line(GRAY,'All blocks',None,'--')],1.016)
 save(f,17)
def f18():
 d=read('follow/directions').query('rule=="selected"')
 f,A=plt.subplots(1,4,figsize=(7.88,4.65));f.subplots_adjust(left=.1,right=.988,wspace=.17,top=.84,bottom=.113)
 for j,a in enumerate(A):
  m=['auc','hard2km'][j%2];model=MM[j//2]
  v=[reindex(d[d.period==t])[model+'_'+m].values for t in per]
  rows(a,j,ml[j//2]+['   /   full','   /   near'][j%2],(.45,1.03),[.5,.7,.9],j==0)
  for k,x in enumerate(v):curve(a,x,[blue,red][k],k,ls=['-','--'][k])
  a.set_xlabel('Transfer AUC')
 legend(f,[line(blue,period[0]),line(red,period[1],'s','--')],.932)
 save(f,18)
rules=['fixed_05','source_F1','local_F1_50','local_Platt50_at_05']
def f19():
 f,A=plt.subplots(2,3,figsize=(7.8,4.95));f.subplots_adjust(left=.056,right=.997,wspace=.19,hspace=.46,top=.845,bottom=.1)
 for j,a in enumerate(A.flat):
  k=j%3;i=j//3;d=read('follow/'+per[i]+'_summary');d['recall']=1-d.fnr
  panel(a,j,['F1','Recall','False-positive rate'][k]+['  ·  2024','  ·  2018'][i],9.7)
  for l,m in enumerate(MM):
   u=d[d.model==m].set_index('rule').loc[rules][['f1','recall','fpr'][k]]
   a.bar(np.arange(4)+(l-.5)*.385,u,.36,color=[blue,red][l])
  a.set_ylim(0,[.60,1,.5][k]);a.set_xticks(range(4),['0.5','Source','Local','Platt']);simple(a)
 legend(f,[patch(blue,ml[0]),patch(red,ml[1])],.927);save(f,19)
def f20():
 f,A=plt.subplots(2,2,figsize=(7.84,5.54));f.subplots_adjust(left=.108,right=.996,wspace=.27,hspace=.45,top=.856,bottom=.098)
 for j,a in enumerate(A.flat):
  k=j%2;i=j//2
  data=read('follow/'+per[i]+'_draws');data=data[data.rule==rules[k+2]]
  comp=read('follow/'+per[i]+'_by_direction').query('rule=="fixed_05"')
  met=['f1','brier'][k]
  panel(a,j,['Local threshold · ΔF1','Platt scaling · ΔBrier'][k]+'   /   '+['2024','2018'][i])
  for l,m in enumerate(MM):
   mat=data[data.model==m].groupby(['source','target','draw'])[met].mean().unstack().loc[pairs]
   mat=mat.sub(reindex(comp[comp.model==m])[met],axis=0)
   x=np.arange(12)+(l-.5)*.35
   a.vlines(x,mat.min(axis=1),mat.max(axis=1),color=[blue,red][l],lw=1.45);a.scatter(x,mat.mean(axis=1),s=17,marker='os'[l],color=[blue,red][l],edgecolors='white',linewidth=.36,zorder=4)
  for ii in [0,6]:a.axvspan(ii-.5,ii+2.5,color='#eef3f6',zorder=0)
  for ix in [2.5,5.5,8.5]:a.axvline(ix,c=GRID,lw=.8)
  a.axhline(0,c=INK,lw=.75);simple(a);a.set_xticks(np.arange(12),[Z[s] for s,t in dirs],fontsize=8.1);a.set(xlim=(-.55,11.55),ylim=[(-.47,.50),(-.8,.15)][k])
  for g,z in enumerate(zones):a.text(1+3*g,-.235,z,ha='center',fontsize=8.9,weight='bold',transform=a.get_xaxis_transform())
 legend(f,[line(blue,'ViT-S'),line(red,'CNN-S')],.936)
 save(f,20)
if __name__=='__main__':
 for n in range(1,21):globals()['f'+str(n)]()
