"""Shared four-method pipeline for fixed-horizon trajectory adapters."""
from pathlib import Path
import csv,hashlib,json,os,time
import numpy as np
import learner as m
import nuisance as nu
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'configs/protocol.json').read_text())
CFG=dict(width=P['width'],lr=P['learning_rate'],steps=P['sync'],blocks=P['updates']//P['sync'],batch=P['batch'],gamma=P['gamma'],min_count=5,cap=.5)
def dump(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def select(d,mask):return {k:v[mask] for k,v in d.items()}
def cfg_h(H,A=3):m.H=nu.H=H;m.A=nu.A=A
def blocks(d):return np.unique(d['block'])
def folds(t,src):
    # Use every calendar block from the target/source training union, and hold dates together.
    b=np.unique(np.concatenate([d['block'] for d in [t]+src]));out=[]
    for held in np.array_split(b,2):
        tr=np.setdiff1d(b,held)
        out.append((tr,held))
    return out
def slice_data(d,b):return select(d,np.isin(d['block'],b))
def entries(path):
    with np.load(path) as z:d=dict(z)
    if 'upc' not in d:d['upc']=np.zeros(len(d['a']),int)
    assert np.isfinite(d['x']).all() and np.isfinite(d['r']).all() and d['done'][:,-1].all() and not d['done'][:,:-1].any()
    return d
def cache_id(d):
    h=hashlib.sha256()
    for k in sorted(d):h.update(d[k].tobytes())
    return h.hexdigest()
def save_fit(path,fit):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**{f'p{i}':x for i,x in enumerate(fit['params'])},
       **{f'h{i}':np.array([z[i] for z in fit['history']]) for i in range(6)},usage=fit['usage'],weights=fit['weights'])
    tmp.replace(path)
def getfit(path,require_history=False):
    meta=json.loads(path.with_suffix('.json').read_text())
    if meta['sha']!=sha(path):raise IOError('Checkpoint hash mismatch: '+str(path))
    with np.load(path) as z:
        pp=[z[f'p{i}'] for i in range(6)]
        hh=list(zip(*[z[f'h{i}'] for i in range(6)])) if require_history else []
    return pp,hh
def engine_hash():
    return hashlib.sha256(''.join(sha(ROOT/p) for p in ('_network.py','learner.py','nuisance.py','core.py','configs/protocol.json')).encode()).hexdigest()
def fit_dqn(t,src,method,seed,cut,context,schedule=None,correctors=None,history=False):
    key=hashlib.sha256(json.dumps([engine_hash(),cache_id(t),[cache_id(d) for d in src],method,seed,cut if src else None,context if src else None],sort_keys=True).encode()).hexdigest()
    path=ROOT/'checkpoints'/f'{key}.npz'
    if path.exists() and path.with_suffix('.json').exists():return path,getfit(path,history)
    fit=m.train(t,src,method,CFG,seed,cut,schedule,correctors)
    assert fit['iteration']==P['updates']
    save_fit(path,fit)
    dump(path.with_suffix('.json'),dict(sha=sha(path),key=key,method=method,seed=seed,seconds=fit['seconds'],updates=fit['iteration'],trace=fit['trace'],context=context))
    return path,(fit['params'],fit['history'] if history else [])
def universe(t,src):return [np.unique(np.concatenate([d[k] for d in [t]+src])) for k in ('upc','block')]
def correctors(t,src,seed,cut):
    uni=universe(t,src);out=[]
    for k,s in enumerate(src):
        ffs=[]
        for tr,held in folds(t,[s]):
            ii=np.flatnonzero(np.isin(s['block'],held));q=select(s,ii)
            pair=nu.Pair(slice_data(t,tr),slice_data(s,tr),uni,seed+500+13*k+81)
            ffs.append((ii,q,pair))
        out.append(nu.ReplayCorrector(s,ffs,.95))
    return out
def local_schedule(t,src,seed,cut,context):
    import gc
    uni=universe(t,src);K=len(src);chunks={b:[] for b in range(0,CFG['blocks'],2)}
    auxiliaries=[];start=time.monotonic()
    for f,(tr,held) in enumerate(folds(t,src)):
        tt=slice_data(t,tr);ss=[slice_data(s,tr) for s in src];q=slice_data(t,held)
        p,(_,hist)=fit_dqn(tt,[],'target',seed+1000+f,cut,context,history=True);auxiliaries.append(p.name)
        banks=[nu.Bank(d,uni,seed,0) for d in [tt]+ss];cs=[]
        for k,s in enumerate(ss):
            cs.append([nu.Pair(slice_data(tt,itr),slice_data(s,itr),uni,seed+2009+f*100+13*k+81) for itr,_ in folds(tt,[s])])
        reg=m.region(q,cut);idx=(np.arange(len(reg))[:,None],np.arange(m.H),q['a'])
        masks=[(m.counts(tt,cut)>=5)&(m.counts(s,cut)>=5) for s in ss]
        for b in chunks:
            pp=hist[b];y=q['r']+.95*m.continuation(pp,q)
            pred=[nu.predict(bank.fit(d['r']+.95*m.continuation(pp,d))[0],q)[idx] for bank,d in zip(banks,[tt]+ss)]
            ds=[];available=[]
            for k,cp in enumerate(cs):
                delta=0.
                for pair in cp:
                    dr,dc,_=pair.evaluate(pp,q);delta=delta+.5*(dr+.95*dc)[idx]
                support=masks[k];good=support[np.arange(m.H),q['a'],reg]
                ds.append(np.where(good,pred[k+1]+delta-pred[0],0.));available.append(support.any(axis=(0,1)))
            chunks[b].append((y-pred[0],np.stack(ds,axis=-1),reg,np.array(available).T))
        del cs,cp,pair,banks;gc.collect()
    schedule=np.zeros((CFG['blocks'],2,K))
    for b,rows in chunks.items():
        r,X,reg=[np.concatenate([row[j] for row in rows]) for j in range(3)]
        avail=np.logical_and.reduce([row[3] for row in rows])
        for region in (0,1):
            take=reg==region;local=take.any(1).sum()>=30
            if not local:take=np.ones_like(take,bool)
            u,_=m.solve(r[take],X[take],avail[region] if local else avail.all(0),CFG['cap'])
            schedule[b:b+2,region]=u
    return schedule,auxiliaries,time.monotonic()-start
