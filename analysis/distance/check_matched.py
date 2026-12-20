"""Check weighted AUC independently using direct sample weights and scikit-learn."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import sys
root,results=map(Path,sys.argv[1:3])
import rescore as r
df=pd.read_csv(results/'elevation_by_direction.csv')
assert len(df)==288
errs=[]
for t,rows in df.groupby('target'):
    h=np.load(root/'elevations'/(t+'.npy'))
    y=np.load(root/'bench_cache'/(t+'_test_y.npy'))
    d=np.load(root/'bench_cache'/(t+'_test_dist_km.npy'))
    for width,scores in rows.groupby('width_m'):
        band=np.floor(h/width)
        masks=[(d<=2)&(y==0),(d>2)&(y==0)]
        samples=[pd.Series(band[mask]).value_counts() for mask in masks]
        common=pd.concat(samples,axis=1).fillna(0).min(axis=1)
        W=[]
        for mask,sample in zip(masks,samples):
            w=y.astype(float)
            w[mask]=pd.Series(band[mask]).map(common/sample).fillna(0)
            W.append(w)
        for line in scores.itertuples():
            obs=[]
            for seed in r.SEEDS:
                with np.load(r.locate(root,line.model,line.source,t,seed)) as f:
                    pred=f['p']
                obs.append([roc_auc_score(y,pred,sample_weight=w) for w in W])
            errs.extend(abs(np.mean(obs,axis=0)-[line.near,line.far]))
print('Recalculated',len(errs)*5,'weighted AUCs. Max error after seed averaging',max(errs))
assert max(errs)<1e-10
