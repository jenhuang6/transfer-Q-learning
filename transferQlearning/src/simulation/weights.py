"""Observed-data-only cross-fitted constrained stacking for source borrowing.

The independent reference value paths MUST be fitted exclusively on the
opposite target trajectory fold, without feedback from these weights.  Their
independence is a caller contract, recorded in the run manifest.  The main DQN's
own value path is deliberately not accepted here.  Stacking prediction risk is
a proxy for useful replay weights, not a policy-value or safety guarantee.
"""

import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t

try:
    from .correction import Correction
except ImportError:
    from correction import Correction


def subset_log(log, ids):
    """Subset whole trajectories; retain scalar metadata unchanged."""
    ids = np.asarray(ids, dtype=int)
    n = len(log['s'])
    return {key: np.asarray(value)[ids] if np.asarray(value).ndim and len(value) == n
            else value for key, value in log.items()}


def make_target_folds(n, seed):
    if n < 4:
        raise ValueError('at least four target trajectories are needed')
    result = np.empty(n, dtype=int)
    for f, ids in enumerate(np.array_split(np.random.default_rng(seed).permutation(n), 2)):
        result[ids] = f
    return result


class BellmanMeans:
    """Smoothed finite-grid means, with joint trajectory bootstrap if requested.

    One pseudo-observation in each (h,s,a) cell has that stage/action's mean
    response. A completely missing action falls back to the stage's mean, and
    can NEVER establish decision reliability or source support. Responses are
    (reward, nonterminal next-state indicators); multiplying by a new fixed V
    is an exact update of the Bellman mean without resampling trajectories.
    """

    def __init__(self, log, n_states=10, boot=0, seed=0):
        state, action, reward, nxt = [np.asarray(log[k]) for k in ('s', 'a', 'r', 'next')]
        self.n, self.H = state.shape
        self.S, self.A = n_states, 3
        if self.n == 0:
            raise ValueError('empty nuisance fitting fold')
        terminal = np.asarray(log.get('done', np.zeros_like(state, dtype=bool))).astype(bool).copy()
        terminal[:, -1] = True
        self.counts, self.sums = self._sufficient(state, action, reward, nxt, terminal,
                                                np.ones((1, self.n)))
        self.counts, self.sums = self.counts[0], self.sums[0]
        self.maps = self._smooth(self.counts, self.sums)
        self.bootstrap_maps = None
        if boot:
            multiplicity = np.random.default_rng(seed).multinomial(
                self.n, np.full(self.n, 1./self.n), size=int(boot))
            counts, sums = self._sufficient(state, action, reward, nxt, terminal, multiplicity)
            self.bootstrap_maps = self._smooth(counts, sums)

    def _sufficient(self, state, action, reward, nxt, terminal, weights):
        B = len(weights)
        counts = np.zeros((B, self.H, self.S, self.A))
        sums = np.zeros((B, self.H, self.S, self.A, self.S+1))
        for h in range(self.H):
            cell = state[:, h]*self.A+action[:, h]
            live = (~terminal[:, h]) & (nxt[:, h] >= 0) & (nxt[:, h] < self.S)
            pair = cell[live]*self.S+nxt[live, h]
            for b, w in enumerate(weights):
                counts[b, h] = np.bincount(cell, weights=w, minlength=self.S*self.A).reshape(self.S, self.A)
                sums[b, h, :, :, 0] = np.bincount(cell, weights=w*reward[:, h], minlength=self.S*self.A).reshape(self.S, self.A)
                sums[b, h, :, :, 1:] = np.bincount(pair, weights=w[live], minlength=self.S*self.A*self.S).reshape(self.S, self.A, self.S)
        return counts, sums

    @staticmethod
    def _smooth(counts, sums):
        # Arbitrary leading bootstrap dimension, then h,s,a,response.
        action_n = counts.sum(axis=-2)
        stage_n = action_n.sum(axis=-1)
        stage_sum = sums.sum(axis=(-3, -2))
        stage_mean = np.divide(stage_sum, stage_n[..., None], out=np.zeros_like(stage_sum), where=stage_n[..., None] > 0)
        action_mean = np.broadcast_to(stage_mean[..., None, :], sums.sum(axis=-3).shape).copy()
        np.divide(sums.sum(axis=-3), action_n[..., None], out=action_mean, where=action_n[..., None] > 0)
        return (sums+action_mean[..., None, :, :])/(counts[..., None]+1.)

    def predict(self, value, gamma, bootstrap=False):
        maps = self.bootstrap_maps if bootstrap else self.maps
        if maps is None:
            raise ValueError('bootstrap predictions were not requested at construction')
        value = np.asarray(value, dtype=float)
        if value.shape != (self.H+1, self.S) or not np.isfinite(value).all():
            raise ValueError('incorrect reference value dimensions')
        return maps[..., 0]+gamma*np.einsum('...hsaj,hj->...hsa', maps[..., 1:], value[1:])


def observed_labels(log, value, gamma):
    nxt = np.asarray(log['next'], dtype=int)
    live = (nxt >= 0) & (nxt < value.shape[1])
    if 'done' in log:
        live &= ~np.asarray(log['done'], dtype=bool)
    live[:, -1] = False
    continuation = value[np.arange(nxt.shape[1])[None, :]+1, np.clip(nxt, 0, value.shape[1]-1)]
    return np.asarray(log['r'], dtype=float)+gamma*np.where(live, continuation, 0.)


def solve_weights(residual,design,cap=.5,available=None,lambda_alpha=0.,fixed_alpha=None,
                  lambda_D=0.,decision=None):
    """Same capped-simplex MSE; optional linear intensity cost, or fixed-alpha control.

    Only u is optimized. alpha=sum(u) is derived. The primary cap is an
    INEQUALITY. Equality is used exclusively in explicitly labeled controls.
    The soft-decision extension is never called when lambda_D=0.
    """
    residual,design=np.asarray(residual,float),np.asarray(design,float)
    if design.ndim!=2 or residual.shape!=(len(design),):raise ValueError('Bad regression dimensions')
    N=design.shape[1];available=np.ones(N,bool) if available is None else np.asarray(available,bool)
    if available.shape!=(N,) or not 0<=cap<=1 or min(lambda_alpha,lambda_D)<0 or not np.isfinite(design).all() or not np.isfinite(residual).all():raise ValueError('Invalid optimization inputs')
    if fixed_alpha is not None and not 0<=fixed_alpha<=cap:raise ValueError('Fixed intensity must fit within cap')
    if not len(residual) or not available.any() or cap==0 or fixed_alpha==0:
        return np.zeros(N),dict(success=True,fallback_zero=False,iterations=0,objective=float(np.mean(residual**2)) if len(residual) else 0.,design_rank=0,
            fixed_infeasible=bool(fixed_alpha and not available.any()))
    gram=design.T@design/len(design);cross=design.T@residual/len(design)
    def objective(u):
        loss=float(u@gram@u-2*cross@u+lambda_alpha*u.sum())
        if lambda_D:
            if decision is None:raise ValueError('Positive lambda_D needs cross-fitted decision payload')
            from soft_decision import loss_gradient
            loss+=lambda_D*loss_gradient(u,decision)[0]
        return loss
    def gradient(u):
        grad=2*(gram@u-cross)+lambda_alpha
        if lambda_D:
            from soft_decision import loss_gradient
            grad=grad+lambda_D*loss_gradient(u,decision)[1]
        return grad
    x0=np.zeros(N)
    if fixed_alpha is None:cons=[dict(type='ineq',fun=lambda u:cap-u.sum(),jac=lambda u:-np.ones(N))]
    else:
        x0[available]=fixed_alpha/available.sum()
        cons=[dict(type='eq',fun=lambda u:u.sum()-fixed_alpha,jac=lambda u:np.ones(N))]
    result=minimize(objective,x0,jac=gradient,method='SLSQP',bounds=[(0.,cap if ok else 0.) for ok in available],
                    constraints=cons,options=dict(maxiter=250,ftol=1.e-11,disp=False))
    u=np.maximum(result.x,0.)
    if fixed_alpha is None and u.sum()>cap:u*=cap/u.sum()
    valid=np.isfinite(u).all() and np.all(u[~available]==0.) and u.sum()<=cap+1.e-8 and objective(u)<=objective(x0)+1.e-9
    if fixed_alpha is not None:valid=valid and abs(u.sum()-fixed_alpha)<1.e-8
    fallback=not(result.success and valid)
    if fallback:
        if fixed_alpha is not None:raise RuntimeError('Fixed-intensity solver failed: '+result.message)
        u=np.zeros(N)
    u[u<1.e-10]=0.
    return u,dict(success=bool(result.success),fallback_zero=bool(fallback),iterations=int(result.nit),
        objective=float(np.mean((residual-design@u)**2)+lambda_alpha*u.sum()+(lambda_D*__import__('soft_decision').loss_gradient(u,decision)[0] if lambda_D else 0.)),
        design_rank=int(np.linalg.matrix_rank(design)),fixed_infeasible=False,message=str(result.message))


def variants(options=None):
    opts=options or {};la=float(opts.get('lambda_alpha',.05))
    return dict(global_=dict(cap=.5,lambda_alpha=0),local=dict(cap=.5,lambda_alpha=0),
        adaptive=dict(cap=.5,lambda_alpha=la),cap_025=dict(cap=.25,lambda_alpha=0),cap_075=dict(cap=.75,lambda_alpha=0),
        lambda_001=dict(cap=.5,lambda_alpha=.01),lambda_020=dict(cap=.5,lambda_alpha=.2),
        fixed_000=dict(cap=.75,lambda_alpha=0,fixed_alpha=0),fixed_025=dict(cap=.75,lambda_alpha=0,fixed_alpha=.25),
        fixed_050=dict(cap=.75,lambda_alpha=0,fixed_alpha=.5),fixed_075=dict(cap=.75,lambda_alpha=0,fixed_alpha=.75))


def build_weight_schedule(sources,target,features,gamma,reference_values,target_fold,options=None,seed=0):
    """Frozen trajectory-held-out (-i) predictors shared by every weight-only arm.

    The target reference path for trajectory i excludes its entire outer fold.
    Corrections use inner folds within that training portion. R_hat is a
    cross-fitted empirical prediction risk, not an independent policy return.
    """
    started=time.perf_counter();opts=dict(cap=.5,refresh_blocks=2,boot=64,local_min_trajectories=30,min_count=5,correction_mode='shrunk_stage',lambda_alpha=.05,lambda_D=0.)
    opts.update(options or {})
    assert opts['lambda_D']==0,'Decision-aware extension is disabled throughout this pilot'
    if 'min_local_trajectories' in opts:opts['local_min_trajectories']=int(opts['min_local_trajectories'])
    features=np.asarray(features,float);fold=np.asarray(target_fold,int);values=np.asarray(reference_values,float)
    n,H=np.asarray(target['s']).shape;N,S=len(sources),len(features)
    if N<1 or fold.shape!=(n,) or set(np.unique(fold))!={0,1}:raise ValueError('Need sources and two trajectory folds')
    if values.ndim!=4 or values.shape[0]!=2 or values.shape[2:]!=(H+1,S) or not np.all(values[:,:,-1]==0):raise ValueError('Bad reference path')
    blocks=values.shape[1];region_index=(features[:,0]>0).astype(int)
    state=np.asarray(target['s'],int);action=np.asarray(target['a'],int);region_rows=region_index[state]
    region_n=[int(np.any(region_rows==b,axis=1).sum()) for b in (0,1)]
    heldouts=[];means=[];correctors=[]
    for f in (0,1):
        ids=np.flatnonzero(fold!=f);heldouts.append(np.flatnonzero(fold==f))
        fit=subset_log(target,ids)
        means.append(BellmanMeans(fit,S,int(opts['boot']),seed+731+f))
        correctors.append([Correction(src,fit,features,gamma,seed+1009+f*100+13*k,min_count=int(opts['min_count']),boot=int(opts['boot'])) for k,src in enumerate(sources)])
    source_means=[BellmanMeans(src,S) for src in sources]
    support=np.stack([[np.min(c.support_grid,axis=0)>0 for c in row] for row in correctors])
    available=np.array([[all(support[f,k,:,region_index==b,:].any() for f in (0,1)) for k in range(N)] for b in (0,1)])
    specs={'local':variants(opts)['local']}  # v8 executes Original Local only; estimator unchanged
    schedules={name:np.zeros((blocks,2,N)) for name in specs};records=[];predictor_records=[]
    frozen_r=[];frozen_d=[];frozen_bt=[];frozen_source=[];refresh=max(1,int(opts['refresh_blocks']));hi=np.arange(H)
    for block in range(0,blocks,refresh):
        prediction=np.empty((n,H));label=np.empty((n,H));design=np.empty((n,H,N));bt=[];adjusted=[]
        for f in (0,1):
            value=values[f,block];tg=means[f].predict(value,gamma);bt.append(tg);grids=[]
            for k,sm in enumerate(source_means):
                grid=correctors[f][k].grids(value,opts['correction_mode'])
                estimate=sm.predict(value,gamma)+(grid['effective_dr']+gamma*grid['effective_dc']).mean(0)
                grids.append(np.where(support[f,k],estimate,tg))
                predictor_records.append(dict(block=block,fold=f,source=k,support_fraction=float(support[f,k].mean()),
                    kappa_r=float(grid['kappa_r'].mean()),kappa_c=float(grid['kappa_c'][:,:-1].mean()),
                    terminal_continuation_absmax=float(np.max(abs(grid['effective_dc'][:,-1])))))
            sg=np.stack(grids,-1);adjusted.append(sg);ids=heldouts[f];idx=(hi,state[ids],action[ids])
            prediction[ids]=tg[idx];label[ids]=observed_labels(subset_log(target,ids),value,gamma);design[ids]=sg[idx]-prediction[ids,:,None]
        residual=label-prediction;flat_r=residual.ravel();flat_d=design.reshape(-1,N)
        bt,adjusted=np.stack(bt),np.stack(adjusted)
        frozen_r.append(residual.copy());frozen_d.append(design.copy());frozen_bt.append(bt.copy());frozen_source.append(adjusted.copy())
        global_cache={}
        for b in (0,1):
            take=region_rows==b;r,d=residual[take],design[take];local_fit=region_n[b]>=int(opts['local_min_trajectories'])
            for name,spec in specs.items():
                use_global=name=='global' or not local_fit
                if use_global:
                    key=tuple(sorted(spec.items()))
                    if key not in global_cache:global_cache[key]=solve_weights(flat_r,flat_d,available=available.all(0),**spec)
                    u,meta=global_cache[key]
                else:u,meta=solve_weights(r,d,available=available[b],**spec)
                schedules[name][block:min(block+refresh,blocks),b]=u
                fixed=spec.get('fixed_alpha');alpha=float(u.sum())
                records.append(dict(block=block,method=name,region=b,cap=spec['cap'],lambda_alpha=spec['lambda_alpha'],lambda_D=0.,fixed_alpha=fixed,
                    local_fit=bool(local_fit),global_fit=bool(use_global),n_rows=int(take.sum()),n_distinct_trajectories=region_n[b],
                    alpha=alpha,weights=u.tolist(),source_available=available[b].tolist(),
                    zero_borrowing=bool(alpha<=1.e-10),cap_saturated=bool(abs(alpha-spec['cap'])<=1.e-7),
                    fixed_level_reached=bool(fixed is not None and abs(alpha-fixed)<=1.e-7),
                    target_oof_mse=float(np.mean(r*r)),stacked_oof_mse=float(np.mean((r-d@u)**2)),**meta))
    return dict(weights=schedules,records=records,predictor_records=predictor_records,seconds=time.perf_counter()-started,
        availability=available,options=opts,target_fold=fold.copy(),
        frozen_predictors=dict(residual=np.stack(frozen_r),design=np.stack(frozen_d),region_rows=region_rows,
            target_grid=np.stack(frozen_bt),source_grid=np.stack(frozen_source),support=support,availability=available),
        last_oof=dict(target_prediction=prediction,observed_label=label,full_bt=bt,full_source_adjusted=adjusted,
            reference_values=values[:,block].copy(),source_minus_target_prediction=design),
        independence=dict(unit='whole target trajectory',notation='(-i) excludes the outer fold containing trajectory i',outer_folds=2,
            correction='two inner folds within opposite outer target fold',reference_paths='target-only opposite-fold; no gate feedback',
            reused_over_updates=True,risk='trajectory-cross-fitted fitting risk, not independent policy evaluation'))


