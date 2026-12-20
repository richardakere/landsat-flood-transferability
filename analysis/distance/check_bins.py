import numpy as np, pandas as pd
from pathlib import Path as P
from sklearn.metrics import roc_auc_score
from itertools import permutations
from collections import Counter
import sys

import rescore as a
root,d=map(P,sys.argv[1:3])
scores=pd.read_csv(d/'by_seed.csv')
assert scores.shape[0]==480
errors=[];within=[]
for target in a.Z:
 y=np.load(root/'bench_cache'/f'{target}_test_y.npy')
 z=np.load(root/'bench_cache'/f'{target}_test_dist_km.npy')
 bins=[z<=1,(z>1)&(z<=2),(z>2)&(z<=5),(z>5)&(z<=10),z>10]
 for model in a.BASE:
  for seed in a.SEEDS:
   f=a.locate(root,model,target,target,seed)
   with np.load(f,allow_pickle=False) as det:
    assert np.array_equal(y,det['y']);within.append([model,target,seed,roc_auc_score(y,det['p'])])
 for _,r in scores[scores.target==target].iterrows():
  with np.load(a.locate(root,r.model,r.source,target,r.seed),allow_pickle=False) as obj:
   p=obj['p']
   for bound,k in zip([np.ones_like(y,bool),z<=2,z>2]+bins,a.GROUPS):
    use=(y==1)|bound
    errors.append(abs(roc_auc_score(y[use],p[use])-r[k]))
assert max(errors)<1e-10
print('Independent ROC checks',len(errors),'max error',max(errors))
x=pd.DataFrame(within,columns=['model','target','seed','auc']).groupby('model').auc.mean()
prior=pd.read_csv('F04_benchmark.csv').set_index('model')
print((x-prior.within).abs().max())
assert (x-prior.within).abs().max()<.00051
q=pd.read_csv(d/'by_direction.csv')
x=q[list(a.BINS)].values
assert (np.diff(x,axis=1)>0).all(axis=1).sum()==53
assert (x[:,4]>x[:,0]).sum()==91
y=pd.read_csv(d/'by_target.csv')
assert (y['>10']>y['0-1']).sum()==32
s=pd.read_csv(d/'sensitivity.csv')
assert (s['>10']>s['0-1']).sum()==40
for i,j in [('Kogi','Anambra'),('Anambra','Kogi')]:
 q=q[~((q.source==i)&(q.target==j))]
print('Without KA',q.groupby('model')[list(a.BINS)].mean().round(3))
print('Totals',pd.read_csv(d/'sample_support.csv').groupby('group').negative.sum())
