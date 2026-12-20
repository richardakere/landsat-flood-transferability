import pandas as pd,numpy as np,json
from pathlib import Path
p=Path(__file__).parent/'data'/'follow'
def read(s):return pd.read_csv(p/(s+'.csv'))
def close(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=0)
v=read('all_scores'); h=read('sensitivity')
assert len(v)==640 and len(v.drop_duplicates(['model','lr','source','target','seed','period']))==640
assert set(v.seed)=={42,123,456,789,2024}
for per in ['original','historical']:
 d=v[v.period==per]
 keys=['model','source']
 checks=json.loads((p/(per+'_checked.json')).read_text())
 assert checks['prediction_sets']==120 and checks['draws']==20
 assert checks['directions']==12 and checks['launcher']==json.loads((p/'original_checked.json').read_text())['launcher']
 assert d.groupby(keys+['seed','lr']).source_val_auc.nunique().max()==1
 pick=d.groupby(keys+['lr']).source_val_auc.mean().reset_index().sort_values(['source_val_auc','lr'],ascending=[False,True]).drop_duplicates(keys)
 assert len(d[d.selected==1].merge(pick[keys+['lr']]))==160
 pairs=d[(d.source!=d.target)&(d.selected==1)]
 if per=='original':
  orig=pd.read_csv(p.parent/'F11_selected_runs.csv')
  assert len(orig.merge(pairs,on=['model','source','target','seed','lr','auc','hard2km']))==120
 for rule in ['selected',1e-4,1e-5]:
  xx=pairs if rule=='selected' else d[(d.source!=d.target)&(d.lr==rule)]
  for _,r in h[(h.period==per)&(h.rule==str(rule).replace('0.0001','1e-4').replace('1e-05','1e-5'))].iterrows():
   x=xx[xx.target!=r.omit_target]
   if r.omit_target=='KA_pair':x=x[~(x.target.isin(['Anambra','Kogi'])&x.source.isin(['Anambra','Kogi']))]
   for met in ['auc','hard2km']:
    g=x.pivot(index=['source','target','seed'],columns='model',values=met)
    delta=g.vit_S-g.cnn_S
    close([g.vit_S.mean(),g.cnn_S.mean(),delta.mean(),delta.groupby('seed').mean().std(),(delta.groupby(['source','target']).mean()>0).sum(),len(g)/5],[r['vit_S_'+met],r['cnn_S_'+met],r['gap_'+met],r['gap_'+met+'_sd'],r['gap_'+met+'_wins'],r.directions])
 c=read(per+'_calibration');draw=read(per+'_draws')
 cols=['threshold','f1','fnr','fpr','near_fpr','precision','flagged','brier','ece']
 assert len(c)==480 and len(draw)==4800
 for by,file in [(['model','rule'],'summary'),(['model','rule','source','target'],'by_direction'),(['model','rule','target'],'by_target'),(['model','rule','seed'],'by_seed')]:
  close(c.groupby(by)[cols].mean().sort_index(),read(per+'_'+file).set_index(by)[cols].sort_index())
 by=['model','rule','source','target','seed']
 assert draw.groupby(by).draw.nunique().eq(20).all()
 close(draw.groupby(by)[cols].mean().sort_index(),c[c.rule.str.startswith('local')].set_index(by)[cols].sort_index())
 a=read(per+'_by_direction')
 for m in ['vit_S','cnn_S']:
  b=a[a.model==m].pivot(index=['source','target'],columns='rule',values='f1')
  print(per,m,'local F1 wins', (b.local_F1_50>b.fixed_05).sum(),'range',(b.local_F1_50-b.fixed_05).agg(['min','max']).values)
 print(per,'verified')
print(read('timing').groupby(['period','model']).seconds.sum()/3600)

# Check the data feeding the three revised plates.
blocks = read('../F10_sensitivity').query("metric == 'auc'")
expected = {'Anambra': (182,2700), 'Sokoto': (79,1350), 'Kogi': (300,2700), 'Borno': (300,2700)}
for z, counts in expected.items():
    subset = blocks[blocks.target == z]
    assert len(subset) == subset.block.nunique() == 3
    assert (subset.removed_positive.sum(),subset.removed_negative.sum()) == counts
b = read('../F08_budget')
a = read('../F08_adaptation')
t = read('../F08_target_only')
assert b.labels.tolist() == [50,100,200,400] and len(a) == 12
assert a[['source','target']].drop_duplicates().shape[0] == 12 and not (a.source == a.target).any()
assert list(t.columns[1:]) == list(b.labels.astype(str)) and set(t.target) == set(expected)
sensors = read('../S2_sensors')
for pair in ['L7_L8','L8_HLS']:
    for zone in expected:
        band = sensors[(sensors.pair == pair) & (sensors.zone == zone)]
        assert band.band.tolist() == ['Blue','Green','Red','NIR','SWIR1','SWIR2']
        assert band.signed.between(-.032,.048).all()
for model, subset in read('../S3_offsets').groupby('model'):
    assert subset.direction.tolist() == ['Kogi → Sokoto','Kogi → Borno','Anambra → Sokoto','Anambra → Borno']
    for scenario in ['original','observed','reversed']:
        mean,sd = subset[scenario+'_mean'],subset[scenario+'_sd']
        assert (sd >= 0).all() and (mean-sd >= .25).all() and (mean+sd <= 1.03).all()
print('Verified block counts, adaptation design, optical bands and uncertainty ranges.')
