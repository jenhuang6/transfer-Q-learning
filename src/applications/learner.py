"""Observed-state adapter of the v8 DQN and capped-simplex stacking objective.

No simulator, policy-value estimator, oracle, tuning or model-selection code.
The finite-state nuisance tables are replaced by action/stage linear regressions.
"""
import time
import numpy as np
from scipy.optimize import minimize
from _network import _QNetwork

A=3
H=24
REGION_FEATURE=1
PURGED=False

def subset(d,ids): return {k:v[ids] for k,v in d.items()}
def region(d,cut): return (d['x'][:,:,REGION_FEATURE]>cut).astype(int)
def inputs(d):
    n,H,p=d['x'].shape
    return np.concatenate([d['x'],np.broadcast_to(np.eye(H),(n,H,H))],axis=2).reshape(n*H,p+H).astype(np.float32)
def predict(params,x):
    z=np.maximum(x@params[0]+params[1],0);z=np.maximum(z@params[2]+params[3],0)
    return z@params[4]+params[5]
def continuation(params,d):
    n,H,p=d['x'].shape;out=np.zeros((n,H))
    out[:,:-1]=predict(params,inputs(d)).reshape(n,H,A)[:,1:].max(-1)
    return out
def counts(d,cut):
    out=np.zeros((H,A,2),int);b=region(d,cut)
    for h in range(H): out[h]=np.bincount(d['a'][:,h]*2+b[:,h],minlength=2*A).reshape(A,2)
    return out

def solve(residual,design,available,cap=.5):
    if not available.any(): return np.zeros(len(available)),dict(success=True,fallback=False)
    gram=design.T@design/len(design);cross=design.T@residual/len(design)
    objective=lambda u:float(u@gram@u-2*cross@u)
    res=minimize(objective,np.zeros(len(available)),jac=lambda u:2*(gram@u-cross),method='SLSQP',
                 bounds=[(0,cap if a else 0) for a in available],
                 constraints=[dict(type='ineq',fun=lambda u:cap-u.sum(),jac=lambda u:-np.ones(len(available)))],
                 options=dict(maxiter=250,ftol=1.e-11))
    u=np.maximum(res.x,0);u*=min(1,cap/max(u.sum(),1.e-30))
    good=res.success and np.isfinite(u).all() and objective(u)<=1.e-9
    return u if good else np.zeros(len(available)),dict(success=bool(res.success),fallback=not good)

def train(target,sources,method,cfg,seed,cut,schedule=None,correctors=None,checkpoint=None,resume=None):
    start=time.perf_counter();net=_QNetwork(target['x'].shape[-1]+H,cfg['width'],A,cfg['lr'],np.random.default_rng(seed))
    rng=np.random.default_rng(seed+100003);logs=[target]+sources;xx=[inputs(d) for d in logs]
    regions=[region(d,cut).ravel() for d in logs];actions=[d['a'].ravel() for d in logs]
    eligible=[np.ones(target['a'].size,bool)]
    for src,c in zip(sources,correctors or [None]*len(sources)):
        ok=(counts(target,cut)>=cfg['min_count'])&(counts(src,cut)>=cfg['min_count'])
        eligible.append(ok[np.arange(H)[None,:],src['a'],region(src,cut)].ravel())
    pools=[[np.flatnonzero((regions[d]==b)&eligible[d]) for d in range(len(logs))] for b in range(2)]
    nu=np.bincount(regions[0],minlength=2)/len(regions[0]);history=[];weights=[];usage=[];trace=[];elapsed=0.
    if resume is not None:
        net.params=[p.copy() for p in resume['params']];net.m=[p.copy() for p in resume['adam_m']];net.v=[p.copy() for p in resume['adam_v']]
        net.iteration=resume['iteration'];rng.bit_generator.state=resume['rng_state']
        history=list(resume['history']);weights=list(resume['weights']);usage=list(resume['usage']);trace=list(resume['trace']);elapsed=resume['seconds']
    for block in range(len(history),cfg['blocks']):
        params=[p.copy() for p in net.params];history.append(params)
        labels=[(d['r']+cfg['gamma']*continuation(params,d)).ravel().astype(np.float32) for d in logs]
        if method in ('corrected','local'):
            for k,c in enumerate(correctors):
                delta=c.compute(params);labels[k+1]+=delta[np.arange(len(c.s['a']))[:,None],np.arange(H),c.s['a']].ravel()
        u=np.zeros((2,len(sources)))
        if method in ('raw','corrected'):u[:]=.5/len(sources)
        elif method=='local':u[:]=schedule[block]
        for b in range(2):
            for k in range(len(sources)):
                if len(pools[b][k+1])==0:u[b,k]=0
        prob=nu[:,None]*np.column_stack([1-u.sum(axis=1),u]);assert abs(prob.sum()-1)<1.e-12
        cdf=np.cumsum(prob.ravel());cdf[-1]=1.;count=np.zeros_like(prob,int)
        draw_stats=np.zeros((len(logs),2,5))  # count, absolute reward/discounted continuation/total, signed total
        # Targets, pool probabilities and eligibility are frozen within each block.
        # Preserve the original RNG order (group uniforms followed by row uniforms per update).
        steps,batch=cfg['steps'],cfg['batch']
        random=rng.random((steps,2,batch))
        groups=np.searchsorted(cdf,random[:,0].ravel(),side='right')
        draw=random[:,1].ravel()
        x=np.empty((steps*batch,xx[0].shape[1]),np.float32)
        a=np.empty(steps*batch,int);y=np.empty(steps*batch,np.float32)
        for g in np.unique(groups):
            b,d=divmod(int(g),len(logs));take=groups==g;pool=pools[b][d]
            ii=pool[np.minimum((draw[take]*len(pool)).astype(int),len(pool)-1)]
            x[take]=xx[d][ii];a[take]=actions[d][ii];y[take]=labels[d][ii];count[b,d]=len(ii)
            draw_stats[d,b,0]=len(ii)
            if d and correctors:
                rr,cc=correctors[d-1].sample_parts
                rv,cv=rr[ii],cc[ii]
                draw_stats[d,b,1:]=[abs(rv).sum(),abs(cv).sum(),abs(rv+cv).sum(),(rv+cv).sum()]
        unit=np.ones(batch,np.float32)
        for j in range(0,len(x),batch):
            net.update(x[j:j+batch],a[j:j+batch],y[j:j+batch],unit,batch)
        q=net.forward(xx[0])[-1];err=q[np.arange(len(q)),actions[0]]-labels[0]
        if not np.isfinite(q).all(): raise FloatingPointError('nonfinite Q')
        trace.append(dict(block=block,draw_stats=draw_stats.tolist(),target_training_mse=float(np.mean(err**2)),source_fraction=float(count[:,1:].sum()/count.sum()),
                          correction=[c.diag for c in correctors] if method in ('corrected','local') else []))
        weights.append(u);usage.append(count)
        if checkpoint is not None and (block+1)*cfg['steps'] in cfg.get('checkpoint_updates',[2000,4000,8000]):
            checkpoint((block+1)*cfg['steps'],dict(params=[p.copy() for p in net.params],history=history,
                       weights=np.array(weights),usage=np.array(usage),nu=nu,trace=trace,seconds=elapsed+time.perf_counter()-start,
                       adam_m=[m.copy() for m in net.m],adam_v=[v.copy() for v in net.v],iteration=net.iteration,rng_state=rng.bit_generator.state))
    return dict(params=[p.copy() for p in net.params],history=history,weights=np.array(weights),usage=np.array(usage),nu=nu,
                trace=trace,seconds=elapsed+time.perf_counter()-start,adam_m=[m.copy() for m in net.m],adam_v=[v.copy() for v in net.v],iteration=net.iteration,rng_state=rng.bit_generator.state)

