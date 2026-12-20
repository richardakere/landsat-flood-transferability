#!/usr/bin/env python3
"""Read-only audit of V4 patch caches and metadata. Writes only to --out.
No training, no changes to existing cache, no downloads.
"""
import argparse, csv, json, os, hashlib, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

ZONES = ['Kogi', 'Anambra', 'Sokoto', 'Borno']
BANDS = ['blue','green','red','nir','swir1','swir2']
YEARS = list(range(2000, 2025))
HLS_MEAN = np.array([1087,1342,1433,2734,1958,1363], dtype=float)
HLS_SD = np.array([2248,2179,2178,1850,1242,1049], dtype=float)

def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2, allow_nan=False))

def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('/data/workzone/akere/Project'))
    p.add_argument('--out',type=Path,default=Path('/data/workzone/akere/JAG_V4_Audit'))
    p.add_argument('--sample-patches',type=int,default=400)
    p.add_argument('--pixels-per-patch',type=int,default=64)
    args=p.parse_args(); base=args.project.resolve(); out=args.out.resolve()
    if args.sample_patches<1 or not 1<=args.pixels_per_patch<=1024: p.error('invalid sample sizes')
    if not base.is_dir(): p.error('project directory not found')
    out.mkdir(parents=True,exist_ok=True)
    cache=base/'bench_cache'; idx=base/'patch_index_v4'
    errors=[]; manifests=[]; metadata=[]; inventory=[]; stats=[]; sample_data={}; exact={}; scales={}
    def note(msg):
        print(msg,flush=True); errors.append(msg)
    for z in ZONES:
        f=idx/f'static_centres_{z}.csv'
        if not f.is_file(): note(f'Missing manifest: {f}'); continue
        with f.open(newline='') as h: rows=list(csv.DictReader(h))
        counts=Counter((r['split'],int(r['block']),int(r['label'])) for r in rows)
        for s in ['train','val','test']:
            for b in sorted({int(r['block']) for r in rows}):
                n0=counts[s,b,0]; n1=counts[s,b,1]
                if n0+n1: manifests.append(dict(zone=z,split=s,block_as_stored=b,negative=n0,positive=n1,total=n0+n1))
        metadata.append(f)
    write_csv(out/'manifest_block_counts.csv',manifests)
    # Reproduce the benchmark's Kogi-trained scale selection, then audit each zone/year.
    f=cache/'Kogi_train.npy'
    if f.is_file():
        x=np.load(f,mmap_mode='r'); med=float(np.nanmedian(np.asarray(x[:200,:,3],dtype=np.float32)))
        if np.isfinite(med):
            scale,offset=(10000.,0.) if med<2 else ((.275,-2000.) if med>5000 else (1.,0.))
            scales['benchmark']={'nir_median':med,'scale':scale,'offset':offset,'source':'Kogi train first 200 patches, all 25 years'}
        del x
    if 'benchmark' not in scales: note('Could not reproduce benchmark scale detection; reflectance audit skipped.')
    else:
        scale=scales['benchmark']['scale']; offset=scales['benchmark']['offset']
        for zi,z in enumerate(ZONES):
            f=cache/f'{z}_train.npy'
            if not f.is_file(): note(f'Missing training cache: {f}'); continue
            x=np.load(f,mmap_mode='r')
            if x.ndim!=5 or tuple(x.shape[1:])!=(25,16,32,32) or len(x)==0:
                note(f'Unexpected cache shape {f}: {x.shape}'); continue
            # Match bench_common.fit_scaler: finite pixels, all training patches and years.
            sums=np.zeros(6); sq=np.zeros(6); ns=np.zeros(6,dtype=np.int64)
            for i in range(0,len(x),16):
                for b in range(6):
                    v=np.asarray(x[i:i+16,:,b],dtype=np.float64); v=v[np.isfinite(v)]
                    sums[b]+=v.sum(); sq[b]+=(v*v).sum(); ns[b]+=len(v)
            if (ns==0).any(): note(f'No valid pixels in at least one optical band: {z}'); continue
            mu=sums/ns; sd=np.sqrt(np.maximum(sq/ns-mu**2,1e-12)); exact[z]=(mu,sd)
            scales[z]={'raw_mean':mu.tolist(),'raw_sd':sd.tolist(),'valid_pixels':ns.tolist(),'train_shape':list(x.shape)}
            del x
            for si,s in enumerate(['train','val','test']):
                f=cache/f'{z}_{s}.npy'
                if not f.is_file(): note(f'Missing cache: {f}'); continue
                x=np.load(f,mmap_mode='r')
                if x.ndim!=5 or tuple(x.shape[1:])!=(25,16,32,32) or len(x)==0:
                    note(f'Unexpected cache shape {f}: {x.shape}'); continue
                rng=np.random.default_rng(20261125+100*zi+si)
                ids=np.sort(rng.choice(len(x),min(len(x),args.sample_patches),replace=False))
                pix=np.sort(rng.choice(1024,args.pixels_per_patch,replace=False))
                # Small reproducible sample of patches and pixel locations, same locations across years.
                sample=np.stack([np.asarray(x[i,:,:6],dtype=np.float32).reshape(25,6,1024)[:,:,pix] for i in ids])
                sample_data[z,s]=sample
                print(f'{z} {s}: sampled {len(ids)} patches; shape {sample.shape}',flush=True)
                del x
        for (z,s),a in sample_data.items():
            for yi,yr in enumerate(YEARS):
                for bi,band in enumerate(BANDS):
                    v=a[:,yi,bi,:].ravel(); finite=np.isfinite(v); raw=v[finite].astype(float)
                    if not len(raw): note(f'All missing {z} {s} {yr} {band}'); continue
                    hls=raw*scale+offset
                    transforms=[('raw_cache','none',raw),('reflectance_x10000','fixed',hls),('hls_standardized','fixed',(hls-HLS_MEAN[bi])/HLS_SD[bi])]
                    for source,(mu,sd) in exact.items(): transforms.append(('source_standardized',source,(raw-mu[bi])/sd[bi]))
                    for name,source,val in transforms:
                        q=np.quantile(val,[.01,.05,.25,.5,.75,.95,.99]); stats.append(dict(zone=z,split=s,year=yr,band=band,transform=name,scaler_source=source,n_valid=len(raw),missing_fraction=1-finite.mean(),mean=val.mean(),sd=val.std(),p01=q[0],p05=q[1],p25=q[2],median=q[3],p75=q[4],p95=q[5],p99=q[6],fraction_abs_gt3=float(np.mean(np.abs(val)>3)) if name.endswith('standardized') else ''))
        write_csv(out/'reflectance_distributions.csv',stats)
    dump(out/'scaler_audit.json',scales)
    # Inventory project scripts and all result/label/index directory names; include small evidence files only.
    for d in sorted(base.iterdir()):
        inventory.append({'path':d.name,'type':'directory' if d.is_dir() else 'file'})
    for d in sorted(base.iterdir()):
        if d.is_dir() and (d.name.startswith('results') or d.name.startswith('patch_index') or d.name.startswith('labels')):
            for root,dirs,files in os.walk(d):
                dirs.sort(); files.sort()
                for fn in files:
                    f=Path(root)/fn
                    if f.suffix.lower() in {'.json','.csv','.log','.txt','.py','.tif','.npz','.npy','.pt'}:
                        inventory.append({'path':str(f.relative_to(base)),'type':'file','bytes':f.stat().st_size})
    dump(out/'project_inventory.json',inventory)
    dump(out/'audit_notes.json',{'issues':errors,'seed_base':20261125,'sample_patches_per_split':args.sample_patches,'pixels_per_patch':args.pixels_per_patch,'notes':['Distribution estimates use sampled pixels, excluding missing values; exact source means/std use all finite training-cache pixels.','No target statistics are used to train or evaluate a model. Target distribution summaries are diagnostic only.','HLS reference mean/std are not matched HLS observations; annual composite distributions do not prove sensor harmonization.','Block IDs are recorded as stored, not converted to manuscript numbering.','No permanent-water label reconciliation or alternative split retraining is attempted by this script.']})
    evidence=set(metadata)
    if idx.is_dir(): evidence.update(f for f in idx.glob('*.json') if f.is_file())
    evidence.update(base.glob('*.py'))
    # Prior two bundles already contain benchmark, tie-break, few-shot, and IOM outputs; target newer controls too.
    for d in sorted(base.glob('results*')):
        if not d.is_dir(): continue
        if d.name in {'results_bench','results_tiebreak','results_prithvi_fewshot','results_iom_revision'}: continue
        for f in d.rglob('*'):
            if f.is_file() and f.suffix.lower() in {'.json','.csv','.log','.txt'} and f.stat().st_size<=2_000_000: evidence.add(f)
    dest=out.parent/(out.name+'_Results.zip'); budget=35_000_000; used=0; skipped=[]
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
        for f in sorted(out.glob('*')):
            if f.is_file(): zf.write(f,'audit/'+f.name)
        for f in sorted(evidence,key=lambda f:(0 if f.parent==idx or f.suffix=='.py' else 1,str(f))):
            size=f.stat().st_size
            if size>5_000_000 or used+size>budget: skipped.append(str(f.relative_to(base))); continue
            zf.write(f,'project/'+str(f.relative_to(base))); used+=size
        zf.writestr('skipped_evidence.json',json.dumps(skipped,indent=2))
    print(f'Complete: {dest} ({dest.stat().st_size/1024**2:.2f} MiB); skipped evidence files: {len(skipped)}',flush=True)

if __name__=='__main__': main()
