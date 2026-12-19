"""Four-method v8 execution. All oracle calls occur after fitting."""
from common import *
from data import dataset
from learner import train,reference_paths
from weights import build_weight_schedule,make_target_folds
from correction import Correction
from randomization import root_seed,correction_seed
from environment import FEATURES,make_mdp,evaluate,optimal,greedy_policy
import argparse,time,sys,platform,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed

def evaluation(q):
    mdp=make_mdp();pi=greedy_policy(q);e=evaluate(mdp,pi);qs=optimal(mdp)
    loss=np.einsum('hs,hsa,hsa->h',e['occupancy'],pi,qs.max(-1)[...,None]-qs)
    optimum=evaluate(mdp,greedy_policy(qs))['total'];regret=optimum-e['total']
    np.testing.assert_allclose(.95**np.arange(10)@loss,regret,atol=1e-12)
    return dict(greedy_return=e['total'],greedy_regret=regret,optimal_return=optimum,
        decision_loss=loss,occupancy=e['occupancy'],policy=pi)

def valid_model(payload):
    key=digest(payload);mp=ROOT/'cache/models'/f'{key}.npz';jp=mp.with_suffix('.json')
    if not jp.exists():return None,mp
    r=read(jp);assert r['payload']==payload and r['model']==relative(mp) and sha(mp)==r['model_sha256']
    assert r['updates']==4000 and r['target_trajectories']==payload['n_target']
    return {**r,'reused_this_invocation':True},mp

def save_model(fit,mp,payload,method,seconds_extra=None):
    assert fit['updates']==4000 and np.isfinite(fit['q']).all()
    for g in fit['last_grids']:
        assert np.all(g['effective_dc'][:,-1]==0)
        if method=='raw':assert not np.any(g['effective_dr']) and not np.any(g['effective_dc'])
    save(mp,**{k:fit[k] for k in ['q','values','frozen_q','weights','usage','nu','label_extremes']},
        **{f'param{i}':p for i,p in enumerate(fit['params'])})
    r=dict(method=method,model=relative(mp),model_sha256=sha(mp),payload=payload,**evaluation(fit['q']),
        updates=fit['updates'],target_trajectories=payload['n_target'],seconds_student=fit['seconds'],
        actual_source_fraction=float(fit['usage'][:,:,1:].sum()/fit['usage'].sum()),
        actual_domain_counts=fit['usage'].sum((0,1)),trace=fit['trace'],
        source_buffers_loaded=0 if method=='target' else 4,source_correction_fits=0 if method=='target' else 4,
        oracle_training_inputs=False,terminal_continuation_correction_zero=True,
        raw_correction_zero=method=='raw',reused_this_invocation=False,seconds_extra=seconds_extra or {})
    write(mp.with_suffix('.json'),r);return clean(r)

def target_model(c,t,tp,code):
    # Source-free entry: target is the only replay or fitting data argument.
    opts={k:c['options'][k] for k in ['width','lr','blocks','steps','batch','kd_beta']}
    payload=dict(method='target',target=tp,target_sha256=sha(ROOT/tp),n_target=c['n_target'],
        options=opts,seed=root_seed(c['seed'],'student'),code=code)
    r,mp=valid_model(payload)
    if r is not None:return r
    fit=train(t,[],FEATURES,.95,'target',opts,payload['seed'])
    assert not fit['last_grids'] and fit['usage'].shape==(20,2,1)
    return save_model(fit,mp,payload,'target')

def references(c,t,tp,fold,code):
    opts=c['options'];payload=dict(target=tp,target_sha256=sha(ROOT/tp),fold_sha256=array_sha(fold),
        options={k:opts[k] for k in ['width','lr','blocks','steps','batch']},seed=root_seed(c['seed'],'student'),code=code)
    path=ROOT/'cache/references'/f'{digest(payload)}.npz';jp=path.with_suffix('.json')
    if jp.exists():
        meta=read(jp);assert meta['payload']==payload and sha(path)==meta['sha256'];return arrays(path)['values'],path,meta
    values,seconds=reference_paths(t,FEATURES,.95,opts,payload['seed'],fold)
    save(path,values=values,fold=fold)
    meta=dict(payload=payload,sha256=sha(path),seconds=seconds,source_data_used=False,gate_feedback=False,
        fit_ids=[t['id'][fold!=f] for f in [0,1]],heldout_ids=[t['id'][fold==f] for f in [0,1]],
        reference_updates_each=4000)
    write(jp,meta);return values,path,clean(meta)

def gates(c,t,tp,sources,sp,refs,rpath,fold,code):
    payload=dict(target=tp,target_sha256=sha(ROOT/tp),sources={p:sha(ROOT/p) for p in sp},
        references=relative(rpath),reference_sha256=sha(rpath),options=c['options'],seed=root_seed(c['seed'],'gate'),code=code)
    path=ROOT/'cache/gates'/f'{digest(payload)}.npz';jp=path.with_suffix('.json')
    if jp.exists():
        meta=read(jp);assert meta['payload']==payload and sha(path)==meta['sha256'];return arrays(path)['local'],path,meta
    gate=build_weight_schedule(sources,t,FEATURES,.95,refs,fold,c['options'],payload['seed'])
    assert set(gate['weights'])=={'local'} and all(r['lambda_alpha']==r['lambda_D']==0 for r in gate['records'])
    save(path,local=gate['weights']['local'],fold=fold,availability=gate['availability'],
        support=gate['frozen_predictors']['support'],**gate['last_oof'])
    meta=dict(payload=payload,sha256=sha(path),seconds=gate['seconds'],records=gate['records'],
        predictor_records=gate['predictor_records'],independence=gate['independence'],source_roles_used=False,
        methods_computed=['local'],solver_fallbacks=sum(r['fallback_zero'] for r in gate['records']))
    write(jp,meta);return gate['weights']['local'],path,clean(meta)

def run_cell(c,code):
    path=ROOT/'results/formal/cells'/f'{c["id"]}.json'
    if path.exists():
        doc=read(path);assert doc['cell']==c and doc['code']==code
        for r in doc['outputs'].values():assert sha(ROOT/r['model'])==r['model_sha256']
        return dict(id=c['id'],reused=True)
    start=time.perf_counter();t,tp=dataset(c['n_target'],c['seed'])
    outputs={'target':target_model(c,t,tp,code)}
    # Source buffers are accessed only after source-free Target-only completes/reuses.
    sources=[];sp=[]
    for source in c['sources']:
        s,p=dataset(1000,c['seed'],source,c['setting'],c['rotation']);sources.append(s);sp.append(p)
    fold=make_target_folds(len(t['s']),root_seed(c['seed'],'folds'))
    refs,rpath,rmeta=references(c,t,tp,fold,code)
    schedule,gpath,gmeta=gates(c,t,tp,sources,sp,refs,rpath,fold,code)
    correctors=None;prep=0.
    for method in ['raw','corrected','local']:
        payload=dict(method=method,target=tp,target_sha256=sha(ROOT/tp),n_target=c['n_target'],
            sources={p:sha(ROOT/p) for p in sp},options=c['options'],seed=root_seed(c['seed'],'student'),code=code)
        if method=='local':payload.update(schedule_sha256=array_sha(schedule),gate_sha256=sha(gpath))
        r,mp=valid_model(payload)
        if r is not None:outputs[method]=r;continue
        if correctors is None:
            tick=time.perf_counter()
            correctors=[Correction(s,t,FEATURES,.95,correction_seed(c['seed'],k),boot=c['options']['boot']) for k,s in enumerate(sources)]
            for corr in correctors:corr._ensure_bootstrap()
            prep=time.perf_counter()-tick
        fit=train(t,sources,FEATURES,.95,method,c['options'],root_seed(c['seed'],'student'),
            correctors=correctors,weight_schedule=schedule if method=='local' else None)
        if method=='local':np.testing.assert_array_equal(fit['weights'],schedule)
        outputs[method]=save_model(fit,mp,payload,method,dict(reference=rmeta['seconds'] if method=='local' else 0,
            gate=gmeta['seconds'] if method=='local' else 0,shared_correction_prep=prep))
    for m,r in outputs.items():
        z=arrays(ROOT/r['model']);np.testing.assert_array_equal(z['frozen_q'][0],arrays(ROOT/outputs['target']['model'])['frozen_q'][0])
        for ref in ['target','raw','corrected']:
            error=.95**np.arange(10)@(np.asarray(r['decision_loss'])-outputs[ref]['decision_loss'])+r['greedy_return']-outputs[ref]['greedy_return']
            assert abs(error)<1e-12
    write(path,dict(cell=c,code=code,target_data=tp,source_data=sp,inputs={p:sha(ROOT/p) for p in [tp]+sp},
        reference=relative(rpath),gate=relative(gpath),outputs=outputs,seconds=time.perf_counter()-start))
    return dict(id=c['id'],reused=False)

def worker(cc,code):
    done=[];seed=cc[0]['seed'];status=ROOT/'results/formal/seeds'/f'{seed}.json'
    for c in cc:
        try:done.append(run_cell(c,code))
        except Exception as exc:
            failure=dict(id=c['id'],seed=seed,error=repr(exc),traceback=traceback.format_exc(),code=code,
                retry='not automatic; only a documented implementation/runtime correction permits retry')
            write(ROOT/'results/formal/failures'/f'{c["id"]}.json',failure);raise
        write(status,dict(seed=seed,completed=len(done),total=len(cc),last=c['id'],complete=len(done)==len(cc)))
    return done

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','formal'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    frozen();assert read(ROOT/'audit/PREFLIGHT.json')['passed'];code=signature()
    if a.phase=='smoke':
        c=next(c for c in cells() if c['seed']==SEEDS[0] and c['n_target']==50 and c['setting']=='composition_25')
        print(run_cell(c,code),flush=True);return
    assert read(ROOT/'audit/SMOKE.json')['passed']
    manifest=ROOT/'results/formal/RUN_MANIFEST.json'
    if manifest.exists():assert read(manifest)['code']==code
    else:write(manifest,dict(code=code,config_sha256=sha(ROOT/'configs/formal.json'),python=sys.version,platform=platform.platform(),
        numpy=np.__version__,workers=a.workers,expected_cells=240,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.perf_counter();done=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(worker,[c for c in cells() if c['seed']==s],code) for s in SEEDS]
        for future in as_completed(fs):
            done+=future.result();status=dict(completed=len(done),total=240,seconds=time.perf_counter()-start)
            write(ROOT/'results/formal/STATUS.json',status);print(status,flush=True)
    write(ROOT/'results/formal/COMPLETED.json',dict(cells=len(done),full_grid=len(done)==240,seconds=time.perf_counter()-start,
        reused_cells_this_invocation=sum(r['reused'] for r in done)))
if __name__=='__main__':main()
