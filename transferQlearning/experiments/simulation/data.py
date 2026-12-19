"""The unchanged v6 generator, with paired nested target datasets cached once."""
from common import *
from environment import make_mdp,generate_log

def dataset(n,seed,source='target',setting='composition_0',rotation=0):
    is_target=source=='target';rngseed=100000+seed if is_target else 1000000+seed*10+int(source[1:])
    domain='target' if is_target else f'{setting}:{source}'
    spec=dict(n=n,replicate=seed,rng_seed=rngseed,source=source,domain=domain,
        setting='target' if is_target else setting,rotation=0 if is_target else rotation,
        generator={k:sha(ROOT/k) for k in ['environment.py','mdp_utils.py']})
    p=ROOT/'cache/data'/f'{digest(spec)}.npz';meta=p.with_suffix('.json')
    if meta.exists():
        d=read(meta);assert d['specification']==spec and sha(p)==d['sha256'];return arrays(p),relative(p)
    mdp=make_mdp(source=source,setting=setting,rotation=rotation)
    log=generate_log(mdp,n,rngseed,domain)
    save(p,**log);write(meta,dict(specification=spec,sha256=sha(p),trajectory_ids_sha256=array_sha(log['id'])))
    return log,relative(p)

def cell_inputs(c):
    t,tp=dataset(c['n_target'],c['seed']);src=[];sp=[]
    for name in c['sources']:
        s,p=dataset(1000,c['seed'],name,c['setting'],c['rotation']);src.append(s);sp.append(p)
    return t,tp,src,sp
