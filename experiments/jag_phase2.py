#!/usr/bin/env python3
"""JAG revision: alternative Anambra split and permanent-water count audit.
Run from akere or Project. Existing benchmark files are read-only.
Outputs in Project/jag_phase2_v1; use separate GPU invocations if desired.
"""
import argparse, csv, json, sys, zipfile, shutil
from pathlib import Path
import numpy as np
BASE=Path('/data/workzone/akere/Project')
OUT=BASE/'jag_phase2_v1'
ZONES=('Kogi','Anambra','Sokoto','Borno')
SPLITS=('train','val','test')
SEEDS='42,123,456,789,2024'
BLOCKS={'test':[2,4,12],'val':[3,8,9],'train':[0,1,5,6,7,10,11,13,14,15]}

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2))

def permanent():
    import rev_common as R
    result={}
    for z in ZONES:
        result[z]={}
        for split in SPLITS:
            p=BASE/'perm_water_v4'/f'{z}_{split}_relabel.npz'
            if not p.is_file(): raise FileNotFoundError(p)
            with np.load(p) as d:
                old=d['y_old'].astype(bool); new=d['y_new'].astype(bool); keep=d['keep'].astype(bool)
                ref=np.array([r['label'] for r in R.load_rows(z,split)],dtype=bool)
                if not np.array_equal(ref,old) or not (old.shape==new.shape==keep.shape): raise ValueError(f'label alignment {z}/{split}')
                result[z][split]={k:int(v) for k,v in dict(total=len(old),old_positive=old.sum(),kept_positive=(new&keep).sum(),old_positive_excluded=(old&~keep).sum(),old_negative_excluded=(~old&~keep).sum(),total_excluded=(~keep).sum(),positive_to_negative=(old&~new&keep).sum(),negative_to_positive=(~old&new&keep).sum(),kept_negative=(~new&keep).sum()).items()}
    write_json(OUT/'permanent_water_counts.json',result)
    print(json.dumps(result,indent=2),flush=True)

def prepare():
    import make_patch_metadata_v4 as M
    import train_static_transfer_v4 as T
    from scipy.ndimage import distance_transform_edt
    import rasterio
    cache=OUT/'cache'; cache.mkdir(exist_ok=True)
    # No original cache or metadata is changed. Test positive samples allocated proportionally to support per block.
    lab,profile=M.load_label(BASE/'labels_v4/Anambra_GFD_flood_label.tif')
    valid=(lab!=M.LABEL_NODATA)&M.load_terrain_valid('Anambra',lab.shape)
    flood=lab==1; vi=M.make_integral(valid); fi=M.make_integral(flood); blocks=M.make_blocks(*lab.shape)
    _,counts=M.rank_blocks(fi,vi,blocks)
    dist=distance_transform_edt(~flood)*abs(profile['transform'][0])/1000.
    rng=np.random.default_rng(42); rows=[]; summary={}
    for s in SPLITS:
        pos_pool=M.collect_binary(fi,vi,blocks,BLOCKS[s],1,32)
        pos_cap={'train':900,'val':300,'test':300}[s]; neg_cap={'train':900,'val':300,'test':2700}[s]
        if s=='test':
            # fixed random sample, not chosen by performance; verify both positive blocks represented.
            pos=M.pick(pos_pool,pos_cap,rng)
        else:
            used=set(); pos=M.pick(pos_pool,pos_cap,rng,used)
            if s=='train' and len(pos)<pos_cap:
                pos+=M.pick(M.collect_binary(fi,vi,blocks,BLOCKS[s],1,16),pos_cap-len(pos),rng,used)
        neg=M.pick(M.collect_binary(fi,vi,blocks,BLOCKS[s],0,32),neg_cap,rng)
        if s=='train':
            n=min(len(pos),len(neg)); pos=pos[:n]; neg=neg[:n]
        rr=[dict(zone='Anambra',task='static',split=s,row=r,col=c,block=b,label=y,stratum='flood' if y else 'negative') for y,pool in ((1,pos),(0,neg)) for r,c,b in pool]
        M.guard_assert(rr,blocks); rows.extend(rr)
        summary[s]={'positive':len(pos),'negative':len(neg),'positive_by_block_1based':{str(b+1):sum(x[2]==b for x in pos) for b in BLOCKS[s]},'blocks_1based':[b+1 for b in BLOCKS[s]]}
    if sum(v>0 for v in summary['test']['positive_by_block_1based'].values())<2: raise RuntimeError('Alternative test does not contain two positive blocks')
    if any(min(summary[s]['positive'],summary[s]['negative'])==0 for s in SPLITS): raise RuntimeError('Single-class split')
    M.write_csv(OUT/'Anambra_alternative_manifest.csv',rows)
    write_json(OUT/'alternative_split.json',{'protocol':'Exploratory alternative split, fixed before model evaluation; original split unchanged','block_counts_original':counts,'split':summary})
    print(json.dumps(summary,indent=2),flush=True)
    reader=T.RasterSequenceReader('Anambra')
    try:
        for s in SPLITS:
            rr=[r for r in rows if r['split']==s]; stem=cache/f'Anambra_{s}'
            done=cache/f'Anambra_{s}.complete'
            if done.exists():
                expected=np.array([r['label'] for r in rr],np.uint8)
                if not np.array_equal(np.load(str(stem)+'_y.npy'),expected): raise RuntimeError('existing cache labels differ; remove only phase2 cache and prepare again')
                continue
            arr=np.lib.format.open_memmap(str(stem)+'.npy',mode='w+',dtype=np.float16,shape=(len(rr),25,16,32,32))
            for i,r in enumerate(rr):
                x=reader.read_sequence(r['row'],r['col']); x[(~np.isfinite(x))|(x==T.NODATA)]=np.nan; arr[i]=x.astype(np.float16)
                if (i+1)%250==0: print(s,i+1,len(rr),flush=True)
            arr.flush(); del arr
            np.save(str(stem)+'_y.npy',np.array([r['label'] for r in rr],np.uint8)); np.save(str(stem)+'_dist_km.npy',np.array([dist[r['row'],r['col']] for r in rr],np.float32)); done.touch()
    finally: reader.close()

def alt_loader(BC):
    orig=BC.load_split
    def load(z,s,mmap=True):
        if z!='Anambra': return orig(z,s,mmap)
        stem=OUT/'cache'/f'{z}_{s}'
        if not (OUT/'cache'/f'{z}_{s}.complete').exists(): raise RuntimeError('run prepare first')
        return np.load(str(stem)+'.npy',mmap_mode='r' if mmap else None),np.load(str(stem)+'_y.npy').astype(np.float32),np.load(str(stem)+'_dist_km.npy')
    return load

def train(a):
    import bench_common as BC
    if a.model=='prithvi':
        import bench_prithvi as M
        M.load_split=alt_loader(BC); M.RESULTS=OUT/'results'; M.CACHE=OUT/'cache'
        sys.argv=['bench_prithvi.py','--mode','finetune','--aux','--batch','8','--sources','Anambra','--seeds',a.seeds,'--device',a.device]
        if a.code_path: sys.argv+=['--code-path',a.code_path]
        if a.ckpt_path: sys.argv+=['--ckpt-path',a.ckpt_path]
    else:
        import bench_train as M
        M.load_split=alt_loader(BC); M.RESULTS=OUT/'results'
        sys.argv=['bench_train.py','--model','cnnlstm','--sources','Anambra','--seeds',a.seeds,'--device',a.device]
    M.main()

def inbound(a):
    # Existing source models never trained on Anambra; no target labels used to fit them.
    # Omit Kogi due to geographical overlap; evaluate Sokoto and Borno only.
    import torch, bench_common as BC
    import bench_prithvi as BP
    import bench_train as BT
    from sklearn.metrics import roc_auc_score, average_precision_score
    load=alt_loader(BC); x,y,d=load('Anambra','test'); dev=torch.device(a.device)
    BP.CACHE=OUT/'cache'
    mod=BP.load_prithvi_module(a.code_path) if a.model=='prithvi' else None
    sc,off,_=BP.detect_scale(BC.load_split('Kogi','train')[0]); view=BP.Optical([BC.YEARS.index(t) for t in (2000,2006,2012,2018,2024)],sc,off,2)
    result={}
    for src in ('Sokoto','Borno'):
        mu,sd=BC.fit_scaler(BC.load_split(src,'train')[0]); result[src]={}
        aux=BP.aux_feats(x,mu,sd) if a.model=='prithvi' else None
        for seed in map(int,a.seeds.split(',')):
            tag='prithvi_finetune_aux' if a.model=='prithvi' else 'cnnlstm'
            ck=torch.load(BASE/'results_bench'/tag/src/f'model_seed{seed}.pt',map_location='cpu')
            if a.model=='prithvi':
                enc=BP.build_encoder(mod,5,64,None,True,False); enc.load_state_dict(ck['encoder']); enc.to(dev).eval()
                head=BP.Head(2068); head.load_state_dict(ck['head']); head.to(dev).eval(); pp=[]
                with torch.no_grad():
                    for i in range(0,len(x),16): pp.append(torch.sigmoid(head(torch.cat([BP.embed(enc,view(x[i:i+16]).to(dev)),torch.from_numpy(aux[i:i+16]).to(dev)],1))).cpu().numpy())
                p=np.concatenate(pp); del enc,head
            else:
                net=BT.CNNLSTMWrap().to(dev); net.load_state_dict(ck); p=BT.predict(net,x,mu,sd,BC.VIEWS['seq'],dev); del net
            hard=(y==1)|(d<=2.)
            result[src][str(seed)]={'auc':float(roc_auc_score(y,p)),'ap':float(average_precision_score(y,p)),'near_floodplain_auc':float(roc_auc_score(y[hard],p[hard])) if len(np.unique(y[hard]))==2 else None}
            write_json(OUT/f'inbound_{a.model}.json',result); print(a.model,src,seed,result[src][str(seed)],flush=True)
            del ck; torch.cuda.empty_cache()

def package():
    target=BASE.parent/'JAG_Phase2_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.log') and 'cache' not in p.relative_to(OUT).parts: z.write(p,p.relative_to(OUT))
        for pattern in ('*gee*','*README*'):
            for p in BASE.glob(pattern):
                if p.is_file() and p.stat().st_size<2_000_000: z.write(p,'provenance/'+p.name)
    print(target)

def main():
    global BASE,OUT
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['permanent','prepare','train','inbound','package']); p.add_argument('--project',type=Path,default=BASE); p.add_argument('--model',choices=['prithvi','cnnlstm'],default='prithvi'); p.add_argument('--seeds',default=SEEDS); p.add_argument('--device',default='cuda'); p.add_argument('--code-path'); p.add_argument('--ckpt-path'); a=p.parse_args()
    BASE=a.project.resolve(); OUT=BASE/'jag_phase2_v1'; OUT.mkdir(exist_ok=True); sys.path.insert(0,str(BASE))
    if a.action in ('train','inbound'): globals()[a.action](a)
    else: globals()[a.action]()
if __name__=='__main__': main()
