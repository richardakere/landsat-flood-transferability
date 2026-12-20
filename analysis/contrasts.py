"""Reproduce the two follow-up comparisons from the original all_scores exports.
Run with Python 3, pandas and numpy. No checkpoints or target labels for tuning are needed.
"""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
p=root/"data"
out=root/"outputs"
out.mkdir(exist_ok=True)
cols=['source','target','seed']
measure=['auc','hard2km']
def scores(stem, groups):
    x=pd.read_csv(p/(stem+'.csv'))
    keys=groups+['source']
    assert not x.duplicated(groups+['lr']+cols).any()
    assert x.groupby(keys+['lr','seed']).source_val_auc.nunique().eq(1).all()
    val=x.drop_duplicates(keys+['lr','seed'])
    assert val.groupby(keys+['lr']).size().eq(5).all()
    v=val.groupby(keys+['lr'],as_index=False).source_val_auc.mean()
    assert v.groupby(keys).size().eq(2).all()
    best=v.sort_values(['source_val_auc','lr'],ascending=[False,True]).drop_duplicates(keys)
    xx=x.merge(best[keys+['lr']],on=keys+['lr'],validate='m:1').query('source != target').copy()
    if stem=='factorial':
        xx['model']=xx.init+'_'+xx.scaler
    assert xx.groupby('model').size().eq(60).all()
    assert xx.groupby(['model','source','target']).seed.nunique().eq(5).all()
    return {k:d.set_index(cols)[measure].sort_index() for k,d in xx.groupby('model')}
models=scores('architecture',['model']) | scores('factorial',['init','scaler'])
np.testing.assert_allclose(models['vit_L'],models['random_fixed'])
pairs={s:('vit_'+s,'cnn_'+s) for s in 'SBL'}
pairs.update({s:('pretrained_'+s,'random_'+s) for s in ('fixed','source')})
zones=['Anambra','Kogi','Sokoto','Borno']
rows=[]; directions=[]; byseed=[]
for pair,(left,right) in pairs.items():
    l,r=models[left],models[right]
    assert l.index.equals(r.index)
    x=pd.concat([l.add_prefix('left_'),r.add_prefix('right_'),(l-r).add_prefix('gap_')],axis=1).reset_index()
    y=x.groupby(['source','target']).mean(numeric_only=True).drop(columns='seed').reset_index()
    directions.append(y.assign(pair=pair,left=left,right=right))
    masks={'all':x.source!=x.target,'omit_Kogi_Anambra':~(x.source.isin(zones[:2]) & x.target.isin(zones[:2]))}
    for z in zones:
        masks['omit_target_'+z]=x.target!=z
        masks['target_'+z]=x.target==z
    for name,mask in masks.items():
        block=x[mask]
        a=block.groupby('seed').mean(numeric_only=True)
        byseed.append(a.reset_index().assign(pair=pair,subset=name))
        dy=block.groupby(['source','target']).mean(numeric_only=True)
        assert len(a)==5 and len(dy)*5==len(block)
        np.testing.assert_allclose(a.mean().values,dy.drop(columns='seed').mean().values)
        row=dict(pair=pair,left=left,right=right,subset=name,directions=len(dy),**a.mean().to_dict())
        for m in measure:
            row['wins_'+m]=int((dy['gap_'+m]>0).sum())
            row['seed_sd_'+m]=a['gap_'+m].std(ddof=1)
        rows.append(row)
for f,d in [('sensitivity',pd.DataFrame(rows)),('directions',pd.concat(directions)),('seed_means',pd.concat(byseed))]:
    d.to_csv(out/(f+'.csv'),index=False,float_format='%.12g')
