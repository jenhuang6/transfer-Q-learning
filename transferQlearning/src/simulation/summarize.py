"""Four predeclared metric groups, paired by the 15 independent seeds."""
from common import *
from environment import source_role
import csv
from collections import defaultdict
from scipy.stats import t,norm
OUT=ROOT/'results/formal/summary'
CONTRASTS=[('local','target'),('local','raw'),('local','corrected'),('corrected','raw')]

def csvout(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(x,frequency=False):
    x=np.asarray(x,float);n=len(x);mean=x.mean();se=x.std(ddof=1)/np.sqrt(n)
    lo,hi=mean-t.ppf(.975,n-1)*se,mean+t.ppf(.975,n-1)*se;kind='pointwise t'
    if frequency:
        assert set(np.unique(x))<=set([0.,1.]);z=norm.ppf(.975);den=1+z*z/n
        center=(mean+z*z/(2*n))/den;half=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/den
        lo,hi=center-half,center+half;kind='Wilson'
    return dict(n_seeds=n,mean=float(mean),mcse=float(se),lower95=float(lo),upper95=float(hi),interval=kind)
def summarize(rows,keys,metrics,frequency=()):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rr in sorted(groups.items()):
        assert len(rr)==len({r['seed'] for r in rr})==15
        for metric in metrics:out.append(dict(zip(keys,key),metric=metric,**stats([r[metric] for r in rr],metric in frequency)))
    return out
def get(rows,**filters):
    rr=[r for r in rows if all(r[k]==v for k,v in filters.items())];assert len(rr)==1,filters;return rr[0]

def collect():
    per=[];pairs=[];stage=[];stagepairs=[];borrowing=[];regions=[];source_rows=[];paths=[];inputs={};expected_ids=set()
    for c in cells():
        path=ROOT/'results/formal/cells'/f'{c["id"]}.json';d=read(path);inputs[relative(path)]=sha(path);o=d['outputs']
        assert set(o)==set(METHODS);meta={k:c[k] for k in ['id','seed','setting','n_target','rotation']}
        target=o['target']['greedy_return'];expected_ids.add(c['id'])
        compatible=np.array([source_role(c['setting'],s,c['rotation'])['kind'] in ['exact','offset'] for s in c['sources']])
        for m,r in o.items():
            delta=r['greedy_return']-target
            per.append(dict(**meta,method=m,greedy_return=r['greedy_return'],greedy_regret=r['greedy_regret'],
                delta_target=delta,negative_transfer=int(delta<-1e-12),downside=max(-delta,0.),
                actual_source_fraction=r['actual_source_fraction'],seconds_student=r['seconds_student'],
                model=r['model'],model_sha256=r['model_sha256'],target_data=d['target_data'],target_sha256=d['inputs'][d['target_data']]))
            for h,loss in enumerate(r['decision_loss']):stage.append(dict(**meta,method=m,stage=h+1,decision_loss=loss))
        for m,ref in CONTRASTS:
            a,b=o[m],o[ref]
            pairs.append(dict(**meta,method=m,reference=ref,return_difference=a['greedy_return']-b['greedy_return'],
                negative_transfer_difference=int(a['greedy_return']<target-1e-12)-int(b['greedy_return']<target-1e-12),
                downside_difference=max(target-a['greedy_return'],0)-max(target-b['greedy_return'],0)))
            for h in range(10):stagepairs.append(dict(**meta,method=m,reference=ref,stage=h+1,
                decision_loss_difference=a['decision_loss'][h]-b['decision_loss'][h]))
        z=arrays(ROOT/o['local']['model']);u=z['weights'];nu=z['nu'];usage=z['usage'];alpha=u.sum(-1)
        comp=u[:,:,compatible].sum(-1);bad=u[:,:,~compatible].sum(-1)
        borrowing.append(dict(**meta,mean_alpha=float(alpha.mean(0)@nu),compatible_share=float(comp.mean(0)@nu),
            incompatible_share=float(bad.mean(0)@nu),actual_source_fraction=o['local']['actual_source_fraction'],
            zero_region_block_fraction=float(np.mean(alpha<=1e-10)),cap_region_block_fraction=float(np.mean(abs(alpha-.5)<=1e-7))))
        for b in range(2):
            counts=usage[:,b].sum(0);den=counts.sum()
            regions.append(dict(**meta,region=2*b-1,nu=float(nu[b]),mean_alpha=float(alpha[:,b].mean()),
                compatible_share=float(comp[:,b].mean()),incompatible_share=float(bad[:,b].mean()),
                actual_source_fraction=float(counts[1:].sum()/den),actual_compatible_share=float(counts[1:][compatible].sum()/den),
                actual_incompatible_share=float(counts[1:][~compatible].sum()/den)))
            for k,s in enumerate(c['sources']):
                role=source_role(c['setting'],s,c['rotation']);mean=float(u[:,b,k].mean())
                rel=np.divide(u[:,b,k],alpha[:,b],out=np.zeros(20),where=alpha[:,b]>1e-10)
                source_rows.append(dict(**meta,region=2*b-1,physical_source=s,canonical_role=role['role'],kind=role['kind'],
                    compatible=int(compatible[k]),mean_u=mean,mean_relative_allocation=float(rel.mean()),
                    zero_alpha_blocks=int(np.sum(alpha[:,b]<=1e-10)),actual_replay_share=float(counts[k+1]/den)))
                for block in range(20):
                    paths.append(dict(**meta,block=block,update_start=200*block,region=2*b-1,physical_source=s,canonical_role=role['role'],
                        kind=role['kind'],compatible=int(compatible[k]),nu=float(nu[b]),u=float(u[block,b,k]),alpha=float(alpha[block,b]),
                        relative_allocation=float(rel[block]),zero_alpha=int(alpha[block,b]<=1e-10),
                        expected_replay_probability=float(nu[b]*u[block,b,k]),actual_source_draws=int(usage[block,b,k+1]),
                        all_region_draws=int(usage[block,b].sum())))
    assert len(expected_ids)==240 and len(per)==960
    return per,pairs,stage,stagepairs,borrowing,regions,source_rows,paths,inputs

def main():
    frozen();assert read(ROOT/'results/formal/COMPLETED.json')['full_grid']
    per,pairs,stage,sp,borrow,region,sources,paths,inputs=collect()
    ss=summarize(per,['setting','n_target','method'],['greedy_return','greedy_regret','delta_target','negative_transfer','downside','actual_source_fraction'],['negative_transfer'])
    ps=summarize(pairs,['setting','n_target','method','reference'],['return_difference','negative_transfer_difference','downside_difference'])
    sts=summarize(stage,['setting','n_target','method','stage'],['decision_loss'])
    sps=summarize(sp,['setting','n_target','method','reference','stage'],['decision_loss_difference'])
    bs=summarize(borrow,['setting','n_target'],['mean_alpha','compatible_share','incompatible_share','actual_source_fraction','zero_region_block_fraction','cap_region_block_fraction'])
    rs=summarize(region,['setting','n_target','region'],['nu','mean_alpha','compatible_share','incompatible_share','actual_source_fraction','actual_compatible_share','actual_incompatible_share'])
    sr=summarize(sources,['setting','n_target','region','canonical_role','kind'],['mean_u','mean_relative_allocation','actual_replay_share'])
    for name,rows in [('per_seed.csv',per),('summary.csv',ss),('paired_per_seed.csv',pairs),('paired_summary.csv',ps),
        ('stage_decision_per_seed.csv',stage),('stage_decision_summary.csv',sts),('stage_paired_per_seed.csv',sp),('stage_paired_summary.csv',sps),
        ('borrowing_per_seed.csv',borrow),('borrowing_summary.csv',bs),('regional_borrowing_per_seed.csv',region),('regional_borrowing_summary.csv',rs),
        ('source_allocation_per_seed.csv',sources),('source_allocation_summary.csv',sr),('borrowing_paths.csv',paths)]:csvout(name,rows)
    print("Simulation tables:", OUT)
if __name__ == "__main__":
    main()
