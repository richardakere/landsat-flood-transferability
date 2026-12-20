"""Independent direct-resampling audit of Prithvi in the 0–1 km bin.

Rebuild the manuscript's 5 km cell intervals by explicitly repeating sampled
observations and comparing positive/negative scores for each fitted model.
"""
from pathlib import Path
import argparse
import rescore as r
import numpy as np
import pandas as pd

def check(root,out):
    model='Prithvi FT + aux.'
    ci=pd.read_csv(out/'intervals.csv')
    ref=ci[(ci.model==model)&(ci.bin=='0-1')&(ci.unit=='5km')].set_index('target')
    all_draws=[]
    with np.load(root/'ISPRS_Cells.npz',allow_pickle=False) as geo:
        for ti,t in enumerate(r.Z):
            y=np.load(root/'bench_cache'/f'{t}_test_y.npy')
            d=np.load(root/'bench_cache'/f'{t}_test_dist_km.npy')
            keep=(y==1)|(d<=1)
            groups={}
            for i,(b,x,z) in enumerate(geo[t]):
                if keep[i]:
                    groups.setdefault((int(b),int(x//5000),int(z//5000)),[]).append(i)
            keys=sorted(groups)
            draws=[]
            for b in sorted(set(k[0] for k in keys)):
                n=sum(k[0]==b for k in keys)
                rng=np.random.default_rng(1200000+ti*100000+500+b)
                draws.append(rng.multinomial(n,[1/n]*n,size=2000))
            w=np.column_stack(draws)
            probs=[]
            for s in r.Z:
                if s==t:continue
                for seed in r.SEEDS:
                    with np.load(r.locate(root,model,s,t,seed),allow_pickle=False) as f:
                        probs.append(f['p'])
            probs=np.asarray(probs)
            idx=np.concatenate([groups[k] for k in keys])
            reps=[len(groups[k]) for k in keys]
            scores=[]
            for row in w:
                sample=np.repeat(idx,np.repeat(row,reps))
                p=probs[:,sample[y[sample]==1],None]
                n=probs[:,None,sample[y[sample]==0]]
                scores.append(((p>n)+0.5*(p==n)).mean())
            all_draws.append(scores)
            np.testing.assert_allclose(np.quantile(scores,[.025,.975]),ref.loc[t,['low','high']].to_numpy(float),atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.quantile(np.mean(all_draws,axis=0),[.025,.975]),ref.loc['Mean',['low','high']].to_numpy(float),atol=1e-12,rtol=0)
    print('Verified the four target intervals and their macro interval with 2000 explicit spatial draws per target.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('results',type=Path)
    a=p.parse_args()
    check(a.root,a.results)
