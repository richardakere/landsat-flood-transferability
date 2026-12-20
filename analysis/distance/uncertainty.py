"""Conditional patch and optional spatial bootstrap for the five distance bins.
Run after rescore.py. The model scores, seeds, transfers and target regions are fixed.
"""
from pathlib import Path
import argparse,hashlib
import rescore as r
import numpy as np
import pandas as pd

def counts(draws,size,seed):
    return np.random.default_rng(seed).multinomial(size,np.full(size,1/size),size=draws)

def spatial(geo,pos,neg,km,draws,seed):
    keys=np.column_stack([geo[:,0],np.floor(geo[:,1:]/(km*1000))])
    ids,inv=np.unique(keys[np.r_[pos,neg]],axis=0,return_inverse=True)
    inv=inv.flatten()
    w=np.zeros((draws,len(ids)))
    for b in np.unique(ids[:,0]):
        ix=np.flatnonzero(ids[:,0]==b)
        w[:,ix]=counts(draws,len(ix),seed+int(b))
    return w[:,inv[:len(pos)]],w[:,inv[len(pos):]],len(np.unique(inv[:len(pos)])),len(np.unique(inv[len(pos):]))

def bootstrap(root,out,cells,draws=2000):
    data=r.inputs(root)
    means=pd.read_csv(out/'by_target.csv').set_index(['target','model'])
    methods=['patch']
    if cells:
        geo=np.load(cells,allow_pickle=False)
        known=pd.read_csv(Path(__file__).with_name('spatial_audit.csv')).set_index('zone')
        methods.extend([5,10,20])
    rows=[]; pools={}; records=[]
    for ti,t in enumerate(r.Z):
        y,d,masks=data[t]
        pos=np.flatnonzero(y==1)
        if cells:
            xy=geo[t]
            assert xy.shape==(len(y),3)
            rc=np.rint(xy[:,1:]/30-.5).astype('<i8')
            assert np.allclose((rc+.5)*30,xy[:,1:])
            assert hashlib.sha256(rc.tobytes()).hexdigest()==known.loc[t,'order_sha256']
            assert len(np.unique(xy[:,0]))==3
        pp=counts(draws,len(pos),74510+ti)
        scores={}
        for model in r.BASE:
            a=[]
            for s in r.Z:
                if s==t:continue
                for seed in r.SEEDS:
                    with np.load(r.locate(root,model,s,t,seed),allow_pickle=False) as f:
                        assert np.array_equal(f['y'],y)
                        a.append(f['p'])
            scores[model]=np.array(a)
        records.append([t,len(pos),int((d[pos]==0).sum()),float(max(d[pos]))])
        for bi,b in enumerate(r.BINS):
            neg=np.flatnonzero(y==0)[masks[b]]
            # Linearity allows averaging the 15 pairwise comparison matrices
            # before applying the same bootstrap weights to all predictions.
            matrices=[]
            for name,scores_t in scores.items():
                mat=np.zeros((len(pos),len(neg)))
                for v in scores_t:
                    x,z=v[pos,None],v[None,neg]
                    mat+=(x>z)+.5*(x==z)
                mat/=len(scores_t)
                assert abs(mat.mean()-means.loc[(t,name),b])<1e-12
                matrices.append(mat)
            for method in methods:
                if method=='patch':
                    wp,wn,npos,nneg=pp,counts(draws,len(neg),98300+ti*10+bi),len(pos),len(neg)
                else:
                    wp,wn,npos,nneg=spatial(xy,pos,neg,method,draws,1200000+ti*100000+bi*10000+method*100)
                denom=wp.sum(1)*wn.sum(1)
                ok=denom>0
                supported=min(npos,nneg)>=5 and ok.mean()>=.95
                for model,mat in zip(r.BASE,matrices):
                    # Resample the test patches with multiplicity, never the seeds.
                    boot=np.full(draws,np.nan)
                    boot[ok]=((wn[ok]@mat.T)*wp[ok]).sum(1)/denom[ok]
                    key=(model,b,method)
                    pools.setdefault(key,[]).append((boot,supported))
                    rows.append(report(t,model,b,method,mat.mean(),boot,supported,npos,nneg))
        print(t,'complete',flush=True)
    for (model,b,method),parts in pools.items():
        pool=np.mean([x for x,_ in parts],axis=0)
        supported=all(ok for _,ok in parts) and np.isfinite(pool).mean()>=.95
        point=means.xs(model,level='model')[b].mean()
        rows.append(report('Mean',model,b,method,point,pool,supported,None,None))
    pd.DataFrame(rows).to_csv(out/'intervals.csv',index=False)
    pd.DataFrame(records,columns=['target','positive','zero_center','max_center_distance_km']).to_csv(out/'positive_centers.csv',index=False)

def report(t,model,b,method,point,boot,show,np_,nn):
    lo,hi=np.nanquantile(boot,[.025,.975]) if show else (np.nan,np.nan)
    return dict(target=t,model=model,bin=b,unit='patch' if method=='patch' else f'{method}km',auc=point,
                low=lo,high=hi,positive_units=np_,negative_units=nn,valid=np.isfinite(boot).sum(),draws=len(boot),reported=show)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cells',type=Path,help='Optional ISPRS_Cells.npz of block, row metres, column metres')
    a=p.parse_args()
    bootstrap(a.root,a.out,a.cells)
