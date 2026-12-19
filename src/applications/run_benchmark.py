"""Fit and evaluate the preselected source pools."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,argparse,time,gc
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from core import *
TARGETS=json.loads((ROOT/'configs/targets.json').read_text())
def setup(name):
    kind,tar=name.split(':',1)
    dirname=f"{kind}_{tar}"
    if kind=='city':
        from adapters import city as a
    elif kind=='m5':
        from adapters import inventory as a
    else:raise ValueError(name)
    return a,ROOT/'datasets'/f'{kind}_cache',tar,dirname
def sample(t,n):
    days=np.random.default_rng(8701).permutation(np.unique(t['day']))[:n]
    return select(t,np.isin(t['day'],days))
def evaluation(name,adapter,target,pp):
    if name.split(':')[0] == 'city':
        bat,features=adapter.read_building(int(target))
        scenarios=range(288,len(features));rows=[]
        for d in scenarios:
            def policy(h,x):
                z=np.r_[x,np.eye(24,dtype='f')[h]].astype('f')
                return np.argmax(m.predict(pp,z))
            _,_,rr,cost=adapter.rollout(bat,features,d,policy)
            rows.append(dict(scenario=str(d),cluster=d,return_value=float(rr@(.95**np.arange(24))),physical=cost))
        return rows
    return adapter.evaluate(target,pp)
def run_job(name,n,seed):
    a,cache,tar,dirname=setup(name);base=ROOT/'experiments'/dirname;cfg=json.loads((base/'frozen.json').read_text());cfg_h(cfg['H']);gates=json.loads((base/'gates_revised.json').read_text())
    for label,srcs in cfg['pools'].items():
        g=gates[f'{label}_{n}']
        if not g['passed']:continue
        folder=base/f'{label}_{n}_{seed}';folder.mkdir(exist_ok=True)
        t=sample(entries(cache/f'{tar}.npz'),g['actual']);ss=[entries(cache/f'{s}.npz') for s in srcs];cut=cfg['cut'];context=[name,tar,srcs,engine_hash()]
        cs=None
        for method in ('target','raw','corrected','local'):
            out=folder/f'{method}.json'
            if out.exists():
                rr=json.loads(out.read_text());p=ROOT/'checkpoints'/rr['checkpoint']
                if p.exists() and p.with_suffix('.json').exists() and rr['engine']==engine_hash() and sha(p)==rr['sha'] and rr['input_hashes']==cfg['file_hashes']:
                    ep=ROOT/'checkpoints'/rr['evaluation']
                    if not ep.exists():
                        saved,_=getfit(p)
                        rows=evaluation(name,a,tar,saved)
                        assert rows and all(np.isfinite(row['return_value']) for row in rows)
                        dump(ep,rows)
                    continue
            schedule=None;aux=[];extra=0.
            if method=='local':
                del cs;gc.collect();schedule,aux,extra=local_schedule(t,ss,seed,cut,context);cs=None
            if method in ('corrected','local') and cs is None:
                tic=time.monotonic();cs=correctors(t,ss,seed,cut);extra+=time.monotonic()-tic
            tic=time.monotonic()
            p,(pp,_)=fit_dqn(t,[] if method=='target' else ss,method,seed,cut,context,schedule,cs if method in ('corrected','local') else None)
            evpath=ROOT/'checkpoints'/f'{p.stem}_eval_{dirname}.json'
            if evpath.exists():ev=json.loads(evpath.read_text())
            else:
                ev=evaluation(name,a,tar,pp);assert ev and all(np.isfinite(row['return_value']) for row in ev)
                dump(evpath,ev)
            dump(out,dict(name=name,pool=label,target=tar,sources=srcs,budget=n,actual=g['actual'],seed=seed,method=method,checkpoint=p.name,sha=sha(p),evaluation=evpath.name,engine=engine_hash(),aux=aux,nuisance_seconds_inclusive=extra,elapsed_seconds=time.monotonic()-tic,input_hashes=cfg['file_hashes']))
            print(name,label,n,seed,method,round(np.mean([e['return_value'] for e in ev]),4),flush=True)
        del cs;gc.collect()
