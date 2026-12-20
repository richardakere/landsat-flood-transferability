#!/usr/bin/env python3
"""Four-zone Prithvi factorial follow-up. Run with the original benchmark Python, from Project.
python rse_p40.py plan       # check project, caches, historical cells, GPUs and disk
python rse_p40.py summary    # summarize when all eight cells are complete
python rse_p40.py smoke      # one epoch per new cell, separate outputs
python rse_p40.py run        # smoke then 80 fits, skip only verified completed fits
python rse_p40.py status     # completed fits and missing cells
"""
import argparse, ast, csv, datetime, fcntl, hashlib, json, math, os, re
import shutil, subprocess, sys, inspect
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import mean, stdev

ROOT=Path.cwd().resolve()
SCRIPT=Path(__file__).resolve()
OUT=ROOT/'results_rse_factorial_v2'
ZONES=('Anambra','Kogi','Sokoto','Borno')
SEEDS=(42,123,456,789,2024)
YEARS='2000,2006,2012,2018,2024'
NEW={'pt_fixed_1e-4':('pretrained','fixed','1e-4'),
     'pt_source_1e-5':('pretrained','source','1e-5'),
     'pt_source_1e-4':('pretrained','source','1e-4'),
     'rnd_source_1e-5':('random','source','1e-5')}
OLD={'pt_fixed_1e-5':('pretrained','fixed','1e-5'),
     'rnd_fixed_1e-4':('random','fixed','1e-4'),
     'rnd_fixed_1e-5':('random','fixed','1e-5'),
     'rnd_source_1e-4':('random','source','1e-4')}
FILES=('bench_prithvi.py','bench_common.py','scaling_runs.py','prithvi_variants.py',
       'train_static_transfer_v4.py','rev_common.py')
TAG='prithvi_finetune_aux'
V=ROOT/'results_bench_variants'
PRIOR={'pt_fixed_1e-5':ROOT/'results_bench'/TAG,
       'rnd_fixed_1e-4':V/'scratch'/TAG,
       'rnd_fixed_1e-5':V/'scratch_lr1e-5'/TAG,
       'rnd_source_1e-4':V/'scratch_srcscale'/TAG}
EXPECTED={'pt_fixed_1e-5':.9058,'rnd_fixed_1e-4':.9111,
          'rnd_fixed_1e-5':.8742,'rnd_source_1e-4':.883}
LR_EXPR='{"params": enc.parameters(), "lr": 1e-5}'
ASSETS={}

def require(condition, message):
    if not condition: raise RuntimeError(message)
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def signature():
    return dict({f:digest(ROOT/f) for f in FILES},launcher=digest(SCRIPT))
def save(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    tmp.replace(path)
def table(path,lines):
    lines=list(lines)
    if not lines: return
    with path.with_suffix('.tmp').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=lines[0].keys())
        w.writeheader(); w.writerows(lines)
    path.with_suffix('.tmp').replace(path)
def jobs(pilot=False):
    # Start with one fit for each new combination, then vary assignments over seeds.
    for k,s in enumerate(SEEDS[:1] if pilot else SEEDS):
        for j,z in enumerate(ZONES[:1] if pilot else ZONES):
            for i,(cell,(init,scale,lr)) in enumerate(NEW.items()):
                yield dict(cell=cell,init=init,scaling=scale,encoder_lr=lr,source=z,
                           seed=s,gpu=(i+j+k)%2,epochs=1 if pilot else 30)
def loc(job):
    return OUT/('pilot' if job['epochs']==1 else 'full')/job['cell']/job['source']/str(job['seed'])
def verify_metrics(path,job):
    d=json.loads(path.read_text())
    for z in ZONES:
        v=d[z]['test']['auc']
        require(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1, f'Invalid AUC {path} {z}')
    tr=d['_train']
    require(math.isfinite(float(tr['best_val_auc'])) and 0<=float(tr['best_val_auc'])<=1, 'Invalid validation AUC')
    if 'years' in tr:
        require([int(x) for x in re.findall(r'\d{4}',str(tr['years']))]==[2000,2006,2012,2018,2024],f'Wrong years {path}')
    if 'aux' in tr: require(tr['aux'] in (True,1,'True'),f'Wrong aux {path}')
    if job:
        require(tr.get('aux') is True and tr.get('years')==list(map(int,YEARS.split(','))), 'Wrong inputs')
        require(1<=tr['best_epoch']<=job['epochs'],'Bad epoch')
        require(abs(float(d[job['source']]['val']['auc'])-tr['best_val_auc'])<1e-5,
                'Restored model fails source validation check')
    return d

def outputs(path,job,validate=False):
    seed,src=job['seed'],job['source']
    files=[path.parent/f'model_seed{seed}.pt']
    for z,sp in product(ZONES,('val','test')):
        f=path.parent/f'pred_{sp}_{src}_to_{z}_seed{seed}.npz'
        files.append(f)
        if validate:
            import numpy as np
            from sklearn.metrics import roc_auc_score
            with np.load(f) as result:
                y,p=result['y'],result['p']
                y0=np.load(ROOT/'bench_cache'/f'{z}_{sp}_y.npy')
                require(np.array_equal(y,y0) and p.shape==y.shape and np.isfinite(p).all()
                        and p.min()>=0 and p.max()<=1,f'Invalid predictions {f}')
                require(abs(roc_auc_score(y,p)-json.loads(path.read_text())[z][sp]['auc'])<1e-5,
                        f'Prediction AUC mismatch {f}')
    require(all(f.is_file() and f.stat().st_size>0 for f in files),'Missing outputs at '+str(path))
    return {f.name:f.stat().st_size for f in files}

def done(job):
    base=loc(job)
    if not (base/'complete.json').is_file(): return False
    info=json.loads((base/'complete.json').read_text())
    require(info['job']==job and info['signature']==signature(),f'Code/config changed for {base}. Inspect before reusing.')
    path=base/info['metric']
    require(digest(path)==info['sha256'],f'Metric changed: {path}')
    verify_metrics(path,job)
    require(outputs(path,job)==info['sizes'],f'Output size mismatch at {base}')
    return True
def plan():
    OUT.mkdir(exist_ok=True)
    table(OUT/'new_jobs.csv',jobs())
    print('Project',ROOT,'Python',sys.executable,flush=True)
    print('80 planned fits. GPU 0 and GPU 1 each have 40. No historical results are modified.')
    print('Disk free %.1f GiB'%(shutil.disk_usage(OUT).free/2**30))
    for file in FILES:
        require((ROOT/file).is_file(), f'Missing {file}. Run from the original Project directory.')
    bp=(ROOT/'bench_prithvi.py').read_text()
    sc=(ROOT/'scaling_runs.py').read_text()
    flags={node.value for node in ast.walk(ast.parse(bp)) if isinstance(node,ast.Constant) and isinstance(node.value,str)}
    needed={'--seeds','--mode','--aux','--sources','--batch','--random-init','--epochs','--patience','--years'}
    require(needed<=flags,f'Unknown benchmark CLI. Missing {needed-flags}')
    require('run_scratch_srcscale' in sc and 'BP.fit_scaler' in sc, 'Check source scaling interface.')
    require(bp.count(LR_EXPR)==1,'Encoder optimizer changed. Review before training.')
    print('Source fingerprints',signature())
    print('Manifest',OUT/'new_jobs.csv')

def history():
    rows=[]
    for cell,root in PRIOR.items():
        values=[]
        for z,s in product(ZONES,SEEDS):
            path=root/z/f'metrics_seed{s}.json'
            try:
                d=verify_metrics(path,None)
                values.append(mean(d[t]['test']['auc'] for t in ZONES if t!=z))
                state='ok'
            except Exception as e:
                state=str(e)
            rows.append(dict(cell=cell,source=z,seed=s,path=str(path),status=state))
        avg=mean(values) if values else float('nan')
        print('Prior',cell,len(values),'/20   mean transfer %.5f'%avg,'expected ~',EXPECTED[cell])
        if len(values)!=20 or abs(avg-EXPECTED[cell])>0.00055:
            print('WARNING: check historical metrics and run settings for',root)
    table(OUT/'prior_audit.csv',rows)
    print('Historical paths identify runs. Old metric files do not record all hyperparameters.')

def preflight(train):
    import torch, numpy as np, sklearn
    import bench_common as bc
    import bench_prithvi as bp
    import train_static_transfer_v4 as metrics
    require(callable(metrics.compute_metrics),'Missing compute_metrics')
    require(bc.BASE.resolve()==ROOT and set(bc.ZONES)==set(ZONES),'Wrong project or zones')
    require(bc.YEARS==list(range(2000,2025)),'Wrong year sequence')
    print('PyTorch',torch.__version__,'NumPy',np.__version__,'sklearn',sklearn.__version__)
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print('CUDA devices',devices)
    require(len(devices)>=2,'Need two CUDA GPUs in the original training environment')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        require(len(visible.split(','))>=2,'Both GPUs must be visible')
    print('Estimated space for 84 new checkpoints including pilots: ~95 GiB. Allow 105 GiB free.')
    print('Checking cached splits, without rebuilding them...')
    fingerprint={}
    units=[]
    for z in ZONES:
        for sp in bc.SPLITS:
            x,y,d=bc.load_split(z,sp)
            require(x.shape==(len(y),25,16,32,32) and d.shape==y.shape==(len(x),),f'Invalid cache shape {z} {sp}')
            require(set(np.unique(y))=={0,1},f'Check class support: {z} {sp}')
            require(np.isfinite(d).all() and (d>=0).all(),f'Invalid distances {z} {sp}')
            fn=bc.cache_path(z,sp)
            fingerprint[fn.name]=[fn.stat().st_size,fn.stat().st_mtime_ns,digest(bc.cache_path(z,sp,'_y')),digest(bc.cache_path(z,sp,'_dist_km'))]
            print(z,sp,len(y),'positives',int(y.sum()),flush=True)
            if sp=='train':
                scale,offset,med=bp.detect_scale(x)
                print('    training NIR median',med,'conversion',scale,offset)
                require(math.isfinite(med),'Invalid training NIR')
                units.append((scale,offset))
    require(len(set(units))==1,'Benchmark assumes identical optical units across zones. Check training medians.')
    history()
    if not train: return
    for key,name in [('code','prithvi_mae.py'),('weights','Prithvi_EO_V2_300M.pt')]:
        local=os.environ.get('RSE_'+key.upper())
        if not local:
            from huggingface_hub import hf_hub_download
            try: local=hf_hub_download(bp.REPO,name,local_files_only=True)
            except Exception: local=hf_hub_download(bp.REPO,name)
        f=Path(local).expanduser().resolve()
        require(f.is_file(),f'Missing {name}: {f}')
        ASSETS[key]=str(f)
        h=hashlib.sha256()
        with f.open('rb') as fp:
            for chunk in iter(lambda:fp.read(2**22),b''): h.update(chunk)
        fingerprint[key]=h.hexdigest()
        print(key,f,h.hexdigest(),flush=True)
    identity=dict(scripts=signature(),inputs=fingerprint,torch=str(torch.__version__),
                  numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version.split()[0])
    info=OUT/'input_signature.json'
    if info.exists():
        require(json.loads(info.read_text())==identity,'Inputs, environment or scripts changed since the first run. Check input_signature.json.')
    else: save(info,identity)

def worker(job,folder):
    import torch
    import numpy as np
    import bench_prithvi as bp
    import bench_common as bc
    import scaling_runs as sr
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Worker needs one visible GPU')
    require(Path(bp.__file__).resolve()==ROOT/'bench_prithvi.py' and sr.BP is bp,'Wrong benchmark import')
    print('GPU',os.environ.get('CUDA_VISIBLE_DEVICES'),torch.cuda.get_device_name(0),torch.__version__)
    meta=json.loads((folder/'job.json').read_text())
    require(meta['signature']==signature(),'Scripts changed after scheduling')
    assets=meta['assets']
    bp.CACHE=folder/'private_model_code'
    bp.CACHE.mkdir()
    # bc.load_split continues to read the original V4 memmaps. Only the generated
    # compatibility module uses this private directory.
    require(bc.CACHE.resolve()==ROOT/'bench_cache','Unexpected data cache')
    main_text=inspect.getsource(bp.main)
    require(main_text.count(LR_EXPR)==1,'Optimizer declaration changed')
    # Change only the encoder rate in this worker. Retain the real AdamW class.
    text=main_text.replace(LR_EXPR,LR_EXPR.replace('1e-5',job['encoder_lr']))
    exec(compile(text,str(folder/'effective_main.py'),'exec'),bp.__dict__)
    (folder/'effective_main.py').write_text(text)
    train=bp.main
    real_adam=torch.optim.AdamW
    real_optical=bp.Optical
    real_fit=bp.fit_scaler
    real_build=bp.build_encoder
    evidence={}
    def build(mod,n_frames,img,ckpt=None,random_init=False,small=False):
        require(random_init==(job['init']=='random') and not small and n_frames==5 and img==64,
                'Wrong initialization or input shape')
        require(ckpt==assets['weights'],'Unexpected checkpoint')
        enc=real_build(mod,n_frames,img,ckpt,random_init,small)
        count=sum(p.numel() for p in enc.parameters())
        require(200000000<count<400000000,'Unexpected model size')
        evidence.update(random_init=random_init,encoder_parameters=count)
        print('Encoder',count,'random initialization',random_init,flush=True)
        return enc
    bp.build_encoder=build
    argv=['bench_prithvi.py','--mode','finetune','--aux','--batch','8','--sources',job['source'],
          '--seeds',str(job['seed']),'--epochs',str(job['epochs']),'--patience','5','--years',YEARS,
          '--upsample','2','--device','cuda','--code-path',assets['code'],'--ckpt-path',assets['weights']]
    if job['init']=='random': argv.append('--random-init')
    def execute():
        require('argv' not in evidence,'Duplicate main invocation')
        source=job['scaling']=='source'
        # Keep exactly the original optical and scaler hooks, discard the scratch
        # wrapper's hard-coded optimizer, output folder and CLI.
        torch.optim.AdamW=real_adam
        require((bp.fit_scaler is not real_fit)==source and (bp.Optical is not real_optical)==source,
                'Scaling hook mismatch')
        scaler=bp.fit_scaler
        def fit(x):
            require(Path(x.filename).resolve()==bc.cache_path(job['source'],'train').resolve(),'Wrong scaler data')
            m,sd=scaler(x)
            require(np.isfinite(m).all() and np.isfinite(sd).all() and (sd>0).all(),'Invalid source scaler')
            evidence.update(source_mean=m.tolist(),source_sd=sd.tolist())
            return m,sd
        bp.fit_scaler=fit
        bp.RESULTS=folder/'results'
        bp.RESULTS.mkdir()
        sys.argv=argv.copy()
        evidence.update(argv=argv,scaling=job['scaling'],encoder_lr=float(job['encoder_lr']),head_lr=1e-3)
        print('Verified settings',evidence,flush=True)
        train()
    if job['scaling']=='source':
        sr.OUT=folder
        bp.main=execute
        sr.run_scratch_srcscale([])
    else:
        execute()
    require('encoder_parameters' in evidence and 'source_mean' in evidence,'Incomplete provenance')
    metric=bp.RESULTS/TAG/job['source']/f"metrics_seed{job['seed']}.json"
    verify_metrics(metric,job)
    outputs(metric,job,validate=True)
    evidence['metric']=str(metric.relative_to(folder))
    save(folder/'verified.json',evidence)

def launch(job):
    if done(job): return
    require(shutil.disk_usage(OUT).free>3*2**30,'Low disk space. Resume after freeing space.')
    base=loc(job)
    base.mkdir(parents=True,exist_ok=True)
    run=base/datetime.datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
    run.mkdir()
    gpu=job['gpu']
    selected=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')[gpu].strip()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=selected,PYTHONUNBUFFERED='1')
    env.setdefault('OMP_NUM_THREADS','4')
    env.setdefault('MKL_NUM_THREADS','4')
    stamp=signature()
    require(stamp==json.loads((OUT/'input_signature.json').read_text())['scripts'],'Code changed during queue')
    save(OUT/f'gpu{gpu}.json',dict(job=job,log=str(run/'run.log')))
    save(run/'job.json',{'job':job,'signature':stamp,'assets':ASSETS})
    print('START',job,run/'run.log',flush=True)
    with (run/'run.log').open('w') as f:
        result=subprocess.run([sys.executable,'-u',str(SCRIPT),'worker',str(run)],env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode or not (run/'verified.json').is_file():
        print((run/'run.log').read_text(errors='replace')[-2000:],flush=True)
        raise RuntimeError(f'Failed. See {run}/run.log')
    require(signature()==stamp,'Scripts changed during run')
    path=run/json.loads((run/'verified.json').read_text())['metric']
    verify_metrics(path,job)
    save(base/'complete.json',{'metric':str(path.relative_to(base)),'job':job,'signature':stamp,'sha256':digest(path),'sizes':outputs(path,job)})
    print('DONE',job['cell'],job['source'],job['seed'],flush=True)
def run_stage(pilot):
    import threading
    stop=threading.Event()
    def queue(gpu):
        try:
            for job in jobs(pilot):
                if stop.is_set(): break
                if job['gpu']==gpu: launch(job)
        except BaseException:
            stop.set()
            raise
    with ThreadPoolExecutor(2) as pool:
        tasks=[pool.submit(queue,gpu) for gpu in (0,1)]
        for task in tasks: task.result()
    require(all(done(j) for j in jobs(pilot)),'Incomplete stage')
    print('Verified', '4 pilot fits' if pilot else '80 full fits', flush=True)

def summarize():
    index={}
    for job in jobs():
        require(done(job),'Run all 80 full fits before summary.')
        base=loc(job)
        index[job['cell'],job['source'],job['seed']]=base/json.loads((base/'complete.json').read_text())['metric']
    for cell,base in PRIOR.items():
        for z,s in product(ZONES,SEEDS):
            index[cell,z,s]=base/z/f'metrics_seed{s}.json'
    rows=[]
    configs=dict(OLD,**NEW)
    for (cell,z,s),p in index.items():
        require(p.is_file(),f'Missing historical metrics {p}. See prior_audit.csv')
        d=verify_metrics(p,None)
        for t in ZONES:
            rows.append(dict(cell=cell,init=configs[cell][0],scaler=configs[cell][1],lr=configs[cell][2],
                             source=z,target=t,seed=s,source_val_auc=d['_train']['best_val_auc'],
                             auc=d[t]['test']['auc'],hard2km=d[t]['test'].get('auc_hardneg_2km','')))
    table(OUT/'all_scores.csv',rows)
    # Average equally across the three incoming sources for each target, then across targets.
    # SD across seed means describes optimization variability only.
    def report(name,r):
        transfer=[x for x in r if x['source']!=x['target']]
        require(len(transfer)==60 and len(r)==80,'Incomplete design')
        sm=[mean(x['auc'] for x in transfer if x['seed']==s) for s in SEEDS]
        out=dict(cell=name,within=mean(x['auc'] for x in r if x['source']==x['target']),
                 transfer=mean(sm),seed_sd=stdev(sm),below_chance=sum(x['auc']<.5 for x in transfer))
        if all(isinstance(x['hard2km'],(float,int)) and math.isfinite(x['hard2km']) for x in transfer):
            out['near_2km']=mean(x['hard2km'] for x in transfer)
        else: out['near_2km']=''
        for t in ZONES:
            out['into_'+t]=mean(x['auc'] for x in transfer if x['target']==t)
            out['without_target_'+t]=mean(x['auc'] for x in transfer if x['target']!=t)
        print(name,'within %.5f transfer %.5f without Sokoto target %.5f'%(out['within'],out['transfer'],out['without_target_Sokoto']))
        return out
    summary=[report(c,[x for x in rows if x['cell']==c]) for c in configs]
    for row in summary:
        if row['cell'] in EXPECTED:
            require(abs(row['transfer']-EXPECTED[row['cell']])<=0.00055,
                    f"Historical mean differs from the paper for {row['cell']}. Inspect prior_audit.csv before pooling.")
    table(OUT/'factorial.csv',summary)
    # Select once per source, initialization and optical scheme across all five
    # validation seeds. Exact ties use the smaller encoder rate.
    choices=[]
    selected=[]
    for init,scale in product(('pretrained','random'),('fixed','source')):
        subset=[]
        for z in ZONES:
            scores={c:mean(x['source_val_auc'] for x in rows if x['cell']==c and x['source']==z and x['target']==z)
                    for c,config in configs.items() if config[:2]==(init,scale)}
            chosen=max(scores,key=lambda c:(scores[c],-float(configs[c][2])))
            choices.append(dict(source=z,init=init,scaler=scale,selected=chosen,validation=scores[chosen],
                                alternative_validation=next(v for c,v in scores.items() if c!=chosen)))
            subset.extend(x for x in rows if x['source']==z and x['cell']==chosen)
        selected.append(report('selected_'+init+'_'+scale,subset))
    table(OUT/'source_validation_choices.csv',choices)
    table(OUT/'source_selected.csv',selected)
    # Paired comparisons on identical (source,target,seed) units. No independence assumption.
    paired=[]
    for lr,z,t,s in product(('1e-5','1e-4'),ZONES,ZONES,SEEDS):
        if z==t: continue
        a={(x['init'],x['scaler']):x['auc'] for x in rows if
           (x['lr'],x['source'],x['target'],x['seed'])==(lr,z,t,s)}
        pf,ps,rf,rs=[a[k] for k in product(('pretrained','random'),('fixed','source'))]
        paired.append(dict(lr=lr,source=z,target=t,seed=s,pretraining_fixed=pf-rf,
            pretraining_source=ps-rs,fixed_gain_pretrained=pf-ps,fixed_gain_random=rf-rs,
            interaction=(pf-ps)-(rf-rs)))
    table(OUT/'paired_contrasts.csv',paired)
    contrasts=[]
    for lr,omit in product(('1e-5','1e-4'),('none',)+ZONES):
        a=[x for x in paired if x['lr']==lr and x['target']!=omit]
        contrasts.append(dict(lr=lr,omitted_target=omit,n_directions=len(a)//5,
                              **{k:mean(x[k] for x in a) for k in list(a[0])[4:]}))
    table(OUT/'contrast_summary.csv',contrasts)
    print('Summary CSVs written to',OUT)

def status():
    for pilot in (True,False):
        q=list(jobs(pilot))
        completed=[j for j in q if done(j)]
        print('Pilot' if pilot else 'Full',len(completed),'/',len(q))
        for cell in NEW: print(' ',cell,sum(j['cell']==cell for j in completed))
    for gpu in (0,1):
        if (OUT/f'gpu{gpu}.json').exists():
            record=json.loads((OUT/f'gpu{gpu}.json').read_text())
            log=Path(record['log'])
            print('GPU',gpu,'most recent log',log)
            if log.exists(): print('\n'.join(log.read_text(errors='replace').splitlines()[-2:]))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['plan','smoke','run','status','summary','worker'])
    p.add_argument('folder',nargs='?')
    a=p.parse_args()
    if a.action=='worker':
        folder=Path(a.folder).resolve()
        require(OUT in folder.parents,'Wrong worker output folder')
        return worker(json.loads((folder/'job.json').read_text())['job'],folder)
    if a.action=='status': return status()
    if a.action=='summary': return summarize()
    require((ROOT/'bench_prithvi.py').is_file(),'cd to /data/workzone/akere/Project first')
    OUT.mkdir(exist_ok=True)
    with (OUT/'launcher.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('A launcher is active. Use status.')
        plan()
        preflight(a.action!='plan')
        if a.action=='plan': return
        pilot_remaining=sum(not done(j) for j in jobs(True))
        require(shutil.disk_usage(OUT).free>(2+1.3*pilot_remaining)*2**30,'Insufficient space for pilots')
        run_stage(True)
        if a.action=='run':
            n=sum(not done(j) for j in jobs())
            sample=next(jobs(True))
            sizes=json.loads((loc(sample)/'complete.json').read_text())['sizes']
            estimate=sum(sizes.values())*n*1.02/2**30+3
            print('Additional space recommended %.1f GiB'%estimate,flush=True)
            require(shutil.disk_usage(OUT).free/2**30>=estimate,
                    'Insufficient free space to keep the remaining checkpoints. Free space and rerun.')
            run_stage(False)
            try: summarize()
            except Exception as exc:
                print('All new fits verified. Combined summary pending:',exc,flush=True)
                print('Check prior_audit.csv and rerun summary separately.')
                raise
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    main()
