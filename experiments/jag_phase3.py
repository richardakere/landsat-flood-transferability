#!/usr/bin/env python3
"""JAG: fixed-checkpoint optical-offset sensitivity (no training, no raster writes).
Run with the original V4 benchmark modules on the server. The offsets are pooled
right-minus-left mean differences from the annual-composite sensor audit.
This is a diagnostic stress test, not spectral harmonization or a new zero-shot
benchmark. Derived indices and all other bands remain unchanged intentionally.
"""
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

BANDS = ('blue','green','red','nir','swir1','swir2')
# 2014: Landsat 8 minus Landsat 7 (9939 paired locations).
EARLY = np.array([-.01660429,.00232878,-.00700368,.02689782,.00109118,-.00340834],dtype=np.float32)
# 2018: HLS L30 minus standard Landsat 8 (7577 paired locations).
LATE = np.array([-.00299273,-.00687958,-.00809128,.00310431,.00010400,-.00328402],dtype=np.float32)
SCENARIOS = {'clean':0,'observed_direction':1,'reverse_direction':-1}
SEEDS = [42,123,456,789,2024]
SOURCES = ('Kogi','Anambra')
TARGETS = ('Sokoto','Borno')

def perturb(x, sign, years):
    a = np.array(x, dtype=np.float32, copy=True)
    if sign:
        shifts = np.stack([EARLY if y<=2012 else LATE for y in years])
        # NaNs stay NaNs; no clipping (would change clean-input policy).
        a[:,:,:6] += sign * shifts[None,:,:,None,None]
    return a

def dump(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)

def run(args,base,out):
    sys.path.insert(0,str(base))
    import torch
    import bench_common as BC
    import bench_prithvi as BP
    import bench_train as BT
    from sklearn.metrics import roc_auc_score,average_precision_score
    dev=torch.device(args.device)
    years=list(BC.YEARS)
    if years!=list(range(2000,2025)): raise RuntimeError('Unexpected V4 year order')
    scale,offset,med=BP.detect_scale(BC.load_split('Kogi','train')[0])
    if scale!=10000.0 or offset!=0.0: raise RuntimeError('Expected fractional reflectance in original cache')
    tag='prithvi_finetune_aux' if args.model=='prithvi' else 'cnnlstm'
    bs=args.batch or (16 if args.model=='prithvi' else 32)
    dest=out/tag; dest.mkdir(parents=True,exist_ok=True)
    if args.model=='prithvi':
        BP.CACHE=dest # generated compatibility module is isolated from original cache
        mod=BP.load_prithvi_module(args.code_path)
        view=BP.Optical([years.index(t) for t in (2000,2006,2012,2018,2024)],scale,offset,2)
    for src in SOURCES:
        mu,sd=BC.fit_scaler(BC.load_split(src,'train')[0])
        for seed in args.seeds:
            BC.set_seed(seed)
            od=base/'results_bench'/tag/src
            ck=torch.load(od/f'model_seed{seed}.pt',map_location='cpu')
            if args.model=='prithvi':
                enc=BP.build_encoder(mod,5,64,None,True,False); enc.load_state_dict(ck['encoder']); enc.to(dev).eval()
                head=BP.Head(2068); head.load_state_dict(ck['head']); head.to(dev).eval()
            else:
                net=BT.CNNLSTMWrap(); net.load_state_dict(ck); net.to(dev).eval()
            del ck
            for tgt in TARGETS:
                resultfile=dest/f'{src}_to_{tgt}_seed{seed}.json'
                if resultfile.exists():
                    print('already complete',resultfile.name,flush=True); continue
                x,y,d=BC.load_split(tgt,'test')
                if x.shape!=(len(y),25,16,32,32): raise RuntimeError(f'Unexpected shape {x.shape}')
                ref_path=od/f'pred_test_{src}_to_{tgt}_seed{seed}.npz'
                with np.load(ref_path) as ref:
                    if not np.array_equal(y,ref['y']): raise RuntimeError('Saved prediction labels do not align')
                    refp=np.asarray(ref['p']).reshape(-1)
                expected=float(roc_auc_score(y,refp))
                aux=BP.aux_feats(x,mu,sd) if args.model=='prithvi' else None
                pp={s:[] for s in SCENARIOS}
                with torch.no_grad():
                    for i in range(0,len(x),bs):
                        raw=x[i:i+bs]
                        for s,sign in SCENARIOS.items():
                            a=perturb(raw,sign,years)
                            if args.model=='prithvi':
                                p=torch.sigmoid(head(torch.cat([BP.embed(enc,view(a).to(dev)),torch.from_numpy(aux[i:i+bs]).to(dev)],1)))
                            else:
                                p=net(torch.from_numpy(BC.normalise(a,mu,sd)).to(dev))
                            pp[s].append(p.cpu().numpy().reshape(-1))
                        if i==0 or (i//bs+1)%50==0: print(tag,src,tgt,seed,min(i+bs,len(x)),len(x),flush=True)
                pp={s:np.concatenate(v) for s,v in pp.items()}
                clean=float(roc_auc_score(y,pp['clean']))
                maxdiff=float(np.max(np.abs(pp['clean']-refp)))
                if abs(clean-expected)>0.0005 or maxdiff>0.01:
                    raise RuntimeError(f'Clean reproduction failed: {tag} {src} {tgt} {seed}: AUC {clean} vs {expected}; max prediction difference {maxdiff}')
                hard=(y==1)|(d<=2)
                metrics={}
                for s,p in pp.items():
                    auc=float(roc_auc_score(y,p))
                    metrics[s]={'auc':auc,'delta_auc':auc-clean,'ap':float(average_precision_score(y,p)),
                                'near_floodplain_auc':float(roc_auc_score(y[hard],p[hard])) if len(np.unique(y[hard]))==2 else None,
                                'mean_abs_score_change':float(np.mean(np.abs(p-pp['clean'])))}
                result={'model':tag,'source':src,'target':tgt,'seed':seed,'n':len(y),'positive':int(y.sum()),
                        'reference_auc':expected,'clean_max_abs_score_difference':maxdiff,'metrics':metrics}
                # Only save new results, never modify original model or predictions.
                np.savez_compressed(dest/f'{src}_to_{tgt}_seed{seed}.npz',y=y,**pp)
                dump(resultfile,result)
                print(json.dumps(result),flush=True)
            if args.model=='prithvi': del enc,head
            else: del net
            torch.cuda.empty_cache()

def package(base,out):
    rows=[]; missing=[]
    for tag in ('prithvi_finetune_aux','cnnlstm'):
        for src in SOURCES:
            for tgt in TARGETS:
                for seed in SEEDS:
                    path=out/tag/f'{src}_to_{tgt}_seed{seed}.json'
                    if not path.exists(): missing.append(str(path.relative_to(out))); continue
                    r=json.loads(path.read_text())
                    for s,m in r['metrics'].items():
                        rows.append(dict(model=tag,source=src,target=tgt,seed=seed,scenario=s,n=r['n'],positive=r['positive'],reference_auc=r['reference_auc'],clean_max_abs_score_difference=r['clean_max_abs_score_difference'],**m))
    if missing: raise RuntimeError('Incomplete experiment; missing:\n'+'\n'.join(missing))
    with (out/'sensor_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dump(out/'protocol.json',{'bands':BANDS,'early_years':'2000–2012','early_offsets':EARLY.tolist(),'late_years':'2013–2024','late_offsets':LATE.tolist(),'scenarios':SCENARIOS,'sources':SOURCES,'targets':TARGETS,'seeds':SEEDS,'description':__doc__})
    path=base.parent/'JAG_Phase3_Results.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f.suffix in ('.json','.csv','.npz'): z.write(f,f.relative_to(out))
        z.write(Path(__file__).resolve(),'jag_phase3.py')
    print(path,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['run','package']); p.add_argument('--project',type=Path,default=Path('/data/workzone/akere/Project')); p.add_argument('--model',choices=['prithvi','cnnlstm'],default='prithvi'); p.add_argument('--device',default='cuda'); p.add_argument('--seeds',type=lambda s:[int(x) for x in s.split(',')],default=SEEDS); p.add_argument('--batch',type=int); p.add_argument('--code-path'); a=p.parse_args(); base=a.project.resolve(); out=base/'jag_phase3_sensor_v1'; out.mkdir(exist_ok=True)
    if a.action=='run': run(a,base,out)
    else: package(base,out)
if __name__=='__main__': main()
