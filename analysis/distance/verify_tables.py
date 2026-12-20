"""Reconstruct headline comparisons from the supplied tables alone."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def verify(folder):
    def read(name):
        return pd.read_csv(folder/(name+'.csv'))
    bins=['0-1','1-2','2-5','5-10','>10']
    data=read('by_seed')
    assert len(data)==480 and not data.duplicated(['model','source','target','seed']).any()
    assert (data.source!=data.target).all()
    keys=['model','source','target']
    assert data.groupby(keys).size().eq(5).all()
    support=read('sample_support').pivot(index='target',columns='group',values='negative')
    assert list(support[bins].sum())==[265,575,1245,1647,5718]
    assert (support[bins].sum(axis=1)==support.full).all()
    w=support.loc[data.target,bins].to_numpy()
    np.testing.assert_allclose(np.sum(w*data[bins].values,axis=1)/w.sum(axis=1),data.full,atol=1e-12,rtol=0)
    by=data.groupby(keys)[bins].mean()
    assert len(by)==96
    avg=by.groupby('model').mean()
    assert (np.diff(avg.values,axis=1)>0).all()
    inc=(np.diff(by.values,axis=1)>0).all(axis=1)
    assert inc.sum()==53 and ((by['>10']-by['0-1'])>0).sum()==91
    assert (read('sensitivity')['>10']>read('sensitivity')['0-1']).all()
    scores=read('means').set_index('model')
    np.testing.assert_allclose(scores.loc[avg.index,bins],avg,rtol=0,atol=1e-12)
    assert read('positive_centers').zero_center.sum()==391
    model='Prithvi FT + aux.'
    e=read('elevation_by_target')
    adjusted=e[e.width_m==10].groupby('model').far_minus_near.mean()
    raw=scores['>2']-scores['<=2']
    assert (adjusted>0).all() and (adjusted<raw.reindex(adjusted.index)).all()
    assert (e.query('width_m==10').far_minus_near<0).sum()==6
    ci=read('intervals')
    assert len(ci)==800 and ci.valid.eq(2000).all() and ci.reported.all()
    assert not ci.duplicated(['target','model','bin','unit']).any()
    assert ((ci.low<=ci.high)&(ci.high<=1)&(ci.low>=0)).all()
    assert (ci[ci.target=='Mean'].apply(lambda row:abs(avg.loc[row.model,row.bin]-row.auc),axis=1)<1e-12).all()
    print('Prithvi mean AUC by distance',avg.loc[model].round(3).to_dict())
    print('AUC gap beyond versus within 2 km, unadjusted and balanced',round(raw[model],3),round(adjusted[model],3))
    print('Verified',len(by),'profiles with',inc.sum(),'strict increases, and',len(ci),'interval records.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=Path('results'))
    verify(p.parse_args().folder)
