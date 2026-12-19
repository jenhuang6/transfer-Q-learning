"""CPU DQN: one normalized mixture objective, one scheduled frozen target."""
import time
import numpy as np
try:
    from ._network import _QNetwork
except ImportError:
    from _network import _QNetwork

DEFAULTS=dict(width=32,lr=.001,blocks=20,steps=200,batch=64,cap=.5,boot=64,
              correction_mode='shrunk_stage',refresh_blocks=2,kd_beta=0.)

def grid_inputs(features,H):
    x=np.empty((H,len(features),H+2),dtype=np.float32)
    x[:,:,:2]=features;x[:,:,2:]=np.eye(H,dtype=np.float32)[:,None,:]
    return x.reshape(-1,H+2)

def arrays(log,H,N):
    h=np.broadcast_to(np.arange(H),log['s'].shape)
    rows=(h*N+log['s']).ravel(); actions=log['a'].ravel()
    return rows,actions

def bellman_labels(log,V,gamma):
    H=log['s'].shape[1];nxt=np.maximum(log['next'],0)
    cont=V[np.arange(1,H+1)[None,:],nxt]
    return (log['r']+gamma*np.where(log['done'],0,cont)).ravel()

def replay_probabilities(nu,u):
    if np.any(u< -1e-10) or np.any(u.sum(1)>1+1e-10): raise ValueError('invalid u')
    return nu[:,None]*np.column_stack((1-u.sum(1),u))

def train(target,sources,features,gamma,method,options,seed,correctors=None,
          weight_schedule=None,teacher=None):
    start=time.perf_counter();opts={**DEFAULTS,**options}
    H=target['s'].shape[1];N=len(features);K=3
    B,blocks,steps=int(opts['batch']),int(opts['blocks']),int(opts['steps'])
    x=grid_inputs(features,H)
    init_rng,replay_rng=np.random.default_rng(seed),np.random.default_rng(seed+100003)
    net=_QNetwork(H+2,opts['width'],K,opts['lr'],init_rng)
    logs=[target]+list(sources);row_actions=[arrays(t,H,N) for t in logs]
    regions=[(features[t['s'],0]>0).astype(int).ravel() for t in logs]
    eligible=[np.ones(target['s'].size,dtype=bool)]
    eligible += [c.weights.ravel()>0 for c in (correctors or [])]
    if len(eligible)!=len(logs):
        if sources: raise ValueError('source correctors required')
    buffers=[[np.flatnonzero((reg==b)&mask) for reg,mask in zip(regions,eligible)] for b in range(2)]
    nu=np.bincount(regions[0],minlength=2)/len(regions[0])
    ones=np.ones(B,dtype=np.float32);trace=[];Vs=[];qs=[];us=[];usage=[]
    last_grids=[];label_hist=[]
    for block in range(blocks):
        q=net.forward(x)[-1].reshape(H,N,K);V=np.zeros((H+1,N));V[:-1]=q.max(-1)
        Vs.append(V.copy());qs.append(q.copy())
        labels=[bellman_labels(target,V,gamma).astype(np.float32)]
        last_grids=[]
        for c in correctors or []:
            mode='raw' if method=='raw' else opts['correction_mode']
            y,_=c.labels(V,mode);labels.append(y.ravel().astype(np.float32))
            g=c.last_grid
            last_grids.append({k:np.asarray(g[k]).copy() for k in
                ['dr','dc','effective_dr','effective_dc','kappa_r','kappa_c','var_r','var_c','cov_rc','support_grid']})
        u=np.zeros((2,len(sources)))
        if sources and method!='target':
            if method in ('raw','corrected'): u[:]=.5/len(sources)
            else: u[:]=weight_schedule[block]
        for b in range(2):
            for k in range(len(sources)):
                if not len(buffers[b][k+1]):u[b,k]=0
        probs=replay_probabilities(nu,u);flatp=probs.ravel();cdf=np.cumsum(flatp);cdf[-1]=1
        counts=np.zeros_like(probs,dtype=int)
        for update in range(steps):
            groups=np.searchsorted(cdf,replay_rng.random(B),side='right')
            draws=replay_rng.random(B)
            xr=np.empty(B,dtype=int);aa=np.empty(B,dtype=int);yy=np.empty(B,dtype=np.float32)
            for g in np.unique(groups):
                b,d=divmod(int(g),len(logs));mask=groups==g
                pool=buffers[b][d]
                ii=pool[np.minimum((draws[mask]*len(pool)).astype(int),len(pool)-1)]
                xr[mask]=row_actions[d][0][ii];aa[mask]=row_actions[d][1][ii];yy[mask]=labels[d][ii]
                counts[b,d]+=mask.sum()
            if opts['kd_beta']:
                if teacher is None: raise ValueError('positive KD beta requires frozen teacher payload')
                try:
                    from .distillation import joint_update
                except ImportError:
                    from distillation import joint_update
                ti=replay_rng.integers(len(row_actions[0][0]),size=B)
                tx=row_actions[0][0][ti]
                joint_update(net,x[xr],aa,yy,x[tx],teacher['policy'].reshape(-1,3)[tx],
                             teacher['active'].reshape(-1)[tx],opts['kd_beta'],teacher.get('temperature',1.))
            else:net.update(x[xr],aa,yy,ones,B)
        after=net.forward(x)[-1].reshape(H,N,K)
        ty=labels[0];rr,aa=row_actions[0]
        trace.append(dict(block=block,updates=(block+1)*steps,
              target_training_mse=float(np.mean((after.reshape(-1,K)[rr,aa]-ty)**2)),
              q_change_rms=float(np.sqrt(np.mean((after-q)**2))),
              q_change_by_stage=np.sqrt(np.mean((after-q)**2,axis=(1,2))).tolist(),
              source_fraction=float(counts[:,1:].sum()/counts.sum()),
              correction_absmax=max((float(np.max(np.abs(g['effective_dr']+gamma*g['effective_dc']))) for g in last_grids),default=0.)))
        us.append(u.copy());usage.append(counts.copy())
        label_hist.append([float(np.min(y)) for y in labels]+[float(np.max(y)) for y in labels])
    if not np.isfinite(after).all(): raise FloatingPointError('nonfinite final Q')
    return dict(q=after,params=[p.copy() for p in net.params],values=np.asarray(Vs),
         frozen_q=np.asarray(qs),weights=np.asarray(us),usage=np.asarray(usage),nu=nu,
         trace=trace,last_grids=last_grids,label_extremes=np.asarray(label_hist),
         seconds=time.perf_counter()-start,updates=blocks*steps)

def reference_paths(target,features,gamma,options,seed,fold):
    """Heldout-fold-blind histories. No gates or source data are inputs."""
    output=[];seconds=0
    for f in range(2):
        trainlog={k:np.asarray(v)[fold!=f] for k,v in target.items()}
        fit=train(trainlog,[],features,gamma,'target',options,seed+1000+f)
        output.append(fit['values']);seconds+=fit['seconds']
    return np.stack(output),seconds
