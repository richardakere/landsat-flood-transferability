"""Figure 5. Compare the earlier two tests with all five disjoint distance bins."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

def draw():
    root=Path(__file__).resolve().parent
    tab=pd.read_csv(root/'F04_benchmark.csv').set_index('model')
    runs=pd.read_csv(root/'results/means.csv').set_index('model').loc[tab.index]
    ci=pd.read_csv(root/'results/intervals.csv')
    ci=ci[(ci.target=='Mean')&(ci.unit=='5km')].set_index(['model','bin'])
    assert np.allclose(runs['full'],tab.transfer,atol=.000501)
    assert np.allclose(runs['<=2'],tab.transfer_near,atol=.000501)
    bins=['0-1','1-2','2-5','5-10','>10']
    colors=['#008679','#c55025']
    blues=['#aacfe5','#77b1d3','#408bc0','#245e99','#123664']
    fig,axes=plt.subplots(1,3,figsize=(8.35,4.01),gridspec_kw={'width_ratios':[1.,1.,1.32]})
    fig.subplots_adjust(left=.16,right=.988,wspace=.14,top=.836,bottom=.123)
    y=np.arange(len(tab))
    for j,ax in enumerate(axes):
        title=['(a)  All negatives','(b)  Within 2 km','(c)  Transfer by distance'][j]
        ax.set_title(title,loc='left',pad=6,fontsize=10.6,weight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',lw=.45,color='#d8dfe2')
        ax.set_axisbelow(True)
        ax.set_yticks(y,list(tab.index) if not j else ['']*8,fontsize=9.25)
        ax.tick_params(axis='y',length=0,pad=4)
        ax.set_ylim(7.52,-.52)
        ax.set_xticks([0,.25,.5,.75,1],['0','0.25','0.50','0.75','1'])
        ax.set_xlabel('Mean AUC',labelpad=2.5,fontsize=9.3)
        if j<2:
            ax.set_xlim(0,1.215)
            for k,col in enumerate([('within','transfer'),('within_near','transfer_near')][j]):
                v=tab[col].to_numpy()
                yy=y+(k-.5)*.344
                ax.barh(yy,v,.31,color=colors[k])
                for loc,x in zip(yy,v):
                    ax.text(x+.022,loc,f'{x:.3f}',va='center',fontsize=8.1)
        else:
            ax.set_xlim(0,1.015)
            for k,b in enumerate(bins):
                vals=runs[b].values
                yy=y+(k-2)*.157
                ax.barh(yy,vals,.142,color=blues[k])
                it=ci.xs(b,level='bin').loc[tab.index]
                assert np.allclose(it.auc,vals)
                ax.hlines(yy,it.low,it.high,color='black',lw=.67)
                for end in [it.low,it.high]:
                    ax.vlines(end,yy-.044,yy+.044,lw=.65,color='black')
    for items,cx in [([('Within zone',colors[0]),('Transfer',colors[1])],.294),
                     (list(zip(['0–1','1–2','2–5','5–10','>10 km'],blues)),.748)]:
        fig.legend(handles=[Patch(fc=c,label=k) for k,c in items],loc='center',
                   bbox_to_anchor=(cx,.96),frameon=False,ncol=len(items),
                   fontsize=9.25,handlelength=1.54,handletextpad=.48,columnspacing=1.25)
    return fig


if __name__ == "__main__":
    import matplotlib as mpl
    mpl.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'pdf.fonttype':42,
                         'axes.linewidth':.62,'xtick.labelsize':8.6,'ytick.labelsize':8.6,
                         'xtick.major.size':3,'xtick.major.width':.6})
    draw().savefig('Figure_05_rebuilt.pdf',bbox_inches='tight',pad_inches=.035)
