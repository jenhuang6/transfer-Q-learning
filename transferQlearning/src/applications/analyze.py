"""Summaries for completed or interrupted application datasets. Unit of external replication is target."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student
from core import ROOT,P,sha,dump
from run_benchmark import TARGETS
from summarize import read,diagnose,stats,cluster_weights,METHODS,PAIRS,MODELS,numeric_delta
RES=ROOT/'results'
def targets(kind):
    return TARGETS[kind]
def save(rows,p):
    if not rows:return
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(p)
def calculate(kind):
    out=RES/kind;out.mkdir(exist_ok=True)
    result_keys=['per_run_returns','absolute_returns','paired_improvements','negative_transfer','source_allocations','correction_activity','computational_cost','unique_fit_cost','experiment_status','weak_support']
    tab={k:[] for k in result_keys}
    status=tab['experiment_status']
    unique,aux=Counter(),Counter()
    for tar in targets(kind):
        folder=ROOT/'experiments'/f'{kind}_{tar}'
        if not (folder/'frozen.json').exists():continue
        cfg=read(folder/'frozen.json');gp=folder/'gates_revised.json';gates=read(gp) if gp.exists() else {}
        support=folder/'support.csv.gz'
        supported=pd.read_csv(support,dtype={'source':str}) if support.exists() else pd.DataFrame()
        weights_cache={}
        for pool,sources in cfg['pools'].items():
            for n in cfg['budgets']:
                key=f'{pool}_{n}';gate=gates.get(key,{})
                msg=dict(benchmark=kind,target=tar,pool=pool,budget=n,feasibility=gate.get('status','Pending'),
                         execution='pending',complete_seeds=0,detail='')
                status.append(msg)
                if not gate.get('passed',False):
                    msg.update(execution='skipped' if gate else 'pending',detail=str(gate.get('hard_failures','gate pending')));continue
                sgrid=supported[(supported.source.isin(sources))&(supported.target_train_units==n)] if len(supported) else pd.DataFrame()
                main=sgrid[(sgrid.fold_type=='main')&(sgrid.full_replay_count_mask==1)].copy() if len(sgrid) else pd.DataFrame()
                weak={}
                if len(main):
                    main['weak_rows']=main.application_rows*(1-main.joint_support)
                    cnt=main.groupby(['source','region'])[['weak_rows','application_rows']].sum()
                    weak={(s,b):r.weak_rows/r.application_rows if r.application_rows else 0 for (s,b),r in cnt.iterrows()}
                ref=None;returns={m:[] for m in METHODS};validseeds=[];denom=None
                scphysical={m:[] for m in METHODS}
                for seed in P['seeds']:
                    seedpath=folder/f'{pool}_{n}_{seed}'
                    if not all((seedpath/(m+'.json')).is_file() for m in METHODS):continue
                    validseeds.append(seed);counts={}
                    for method in METHODS:
                        rr=read(seedpath/(method+'.json'));assert rr['seed']==seed and rr['sources']==sources and rr['input_hashes']==cfg['file_hashes']
                        ev=read(MODELS/rr['evaluation'])
                        ids=tuple(r['scenario'] for r in ev)
                        if ref is None:ref=ids
                        assert ids==ref and len(set(ids))==len(ids)
                        y=np.array([r['return_value'] for r in ev]);ph=np.array([r['physical'] for r in ev]);assert np.isfinite(y).all() and np.isfinite(ph).all()
                        if ids not in weights_cache:weights_cache[ids]=cluster_weights(ev,kind)
                        w=weights_cache[ids]
                        returns[method].append(y);scphysical[method].append(ph)
                        base=dict(benchmark=kind,target=tar,pool=pool,budget=n,seed=seed,method=METHODS[method])
                        tab['per_run_returns'].append(dict(**base,discounted_return=y.mean(),undiscounted_physical_outcome=ph.mean(),scenarios=len(y),checkpoint=rr['checkpoint'],
                                       sha256=rr['sha'],evaluation=rr['evaluation'],scenario_sha256=sha(MODELS/rr['evaluation'])))
                        nalloc=len(tab['source_allocations'])
                        counts[method]=diagnose(dict(rr,name=kind),tab['computational_cost'],tab['source_allocations'],tab['correction_activity'])
                        unique[rr['checkpoint']]+=1;aux.update(rr['aux'])
                        score=cfg['source_scores'];ordering=sorted(sources,key=score.get)
                        source_mass=weak_mass=0
                        for item in tab['source_allocations'][nalloc:]:
                            sid=item['source'];item['training_discrepancy']=score[sid];item['within_pool_rank']=ordering.index(sid)+1
                            item['weak_fraction_in_eligible_replay_group']=weak.get((sid,item['region']),0)
                            mass=item['source_draws'];source_mass+=mass;weak_mass+=mass*item['weak_fraction_in_eligible_replay_group']
                        tab['weak_support'].append(dict(**base,weighted_target_coverage=gate.get('actual_outer_target_weighted_coverage'),
                                worst_target_fold_coverage=gate.get('worst_actual_target_weighted_coverage'),
                                unweighted_cell_coverage=gate['unweighted_all_cells'],max_leverage=sgrid.query_max_leverage.max() if len(sgrid) else np.nan,
                                max_weak_unmasked_target_mass=gate.get('max_actual_unmasked_weak_target_fraction'),
                                expected_weak_fraction_of_source_replay=weak_mass/source_mass if source_mass else np.nan))
                    assert np.array_equal(counts['raw'],counts['corrected'])
                msg['complete_seeds']=len(validseeds)
                if validseeds!=P['seeds']:
                    msg['execution']='partial' if validseeds else 'pending'; continue
                msg['execution']='complete';arrays={k:np.stack(v) for k,v in returns.items()}
                denom=np.abs(arrays['target']).mean()
                for m,a in arrays.items():
                    common=dict(benchmark=kind,target=tar,pool=pool,budget=n,method=METHODS[m])
                    tab['absolute_returns'].append(dict(**common,**stats(a,w),physical_undiscounted_mean=np.mean(scphysical[m]),scenarios=len(ref)))
                    if m!='target':
                        delta=numeric_delta(a,arrays['target']);dm=delta.mean(1);sc=delta@w.T
                        downside=np.maximum(-dm,0);freq=(sc<0).mean(0);sev=np.maximum(-sc,0).mean(0)
                        tab['negative_transfer'].append(dict(**common,negative_seeds=int((dm<0).sum()),n_seeds=len(dm),frequency=(dm<0).mean(),
                                     mean_downside=downside.mean(),downside_seed_mcse=downside.std(ddof=1)/np.sqrt(len(dm)),
                                     scenario_freq_low=np.quantile(freq,.025),scenario_freq_high=np.quantile(freq,.975),
                                     scenario_downside_low=np.quantile(sev,.025),scenario_downside_high=np.quantile(sev,.975)))
                for m,base in PAIRS:
                    delta=numeric_delta(arrays[m],arrays[base]);st=stats(delta,w)
                    seed_eff=dict(zip([f'seed_{s}' for s in validseeds],delta.mean(axis=1)))
                    tab['paired_improvements'].append(dict(benchmark=kind,target=tar,pool=pool,budget=n,method=METHODS[m],reference=METHODS[base],**st,**seed_eff,
                        identical_scenario_return_fraction=float(np.mean(delta==0)),identical_panel_seeds=int(np.sum(np.all(delta==0,axis=1))),
                        dimensionless_mean=st['mean']/denom if denom>1e-8 else np.nan))
    for role,ctr in [('primary',unique),('crossfit_reference',aux)]:
        for file,uses in ctr.items():
            meta=read((MODELS/file).with_suffix('.json'));assert meta['updates']==30000 and sha(MODELS/file)==meta['sha']
            tab['unique_fit_cost'].append(dict(benchmark=kind,role=role,checkpoint=file,uses=uses,seed=meta['seed'],dqn_seconds=meta['seconds'],updates=meta['updates']))
    for k,rows in tab.items():save(rows,out/(k+'.csv'))
    print("Application tables:", out)

if __name__ == "__main__":
    calculate(sys.argv[1])
