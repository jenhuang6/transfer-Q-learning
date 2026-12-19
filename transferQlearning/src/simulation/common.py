"""Isolated v8 paths and atomic, content-addressed CPU experiment artifacts."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
V6=ROOT.parent/'new_design_v6'
CORE=['_network.py','_correction_v3.py','correction.py','learner.py','environment.py','mdp_utils.py','randomization.py']
TRAINING=CORE+['weights.py','weights_v6_reference.py','common.py','data.py','run.py']
METHODS=['target','raw','corrected','local']
SETTINGS=['composition_0','composition_25','composition_50','composition_100']
BUDGETS=[50,200,500,1000]
SEEDS=list(range(38000,38015))
OPTIONS=dict(width=32,lr=.001,blocks=20,steps=200,batch=64,cap=.5,boot=64,
    correction_mode='shrunk_stage',refresh_blocks=2,kd_beta=0.,min_local_trajectories=30,lambda_alpha=0.,lambda_D=0.)
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(clean(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n');tmp.replace(p)
def save(p,**x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp,**x);tmp.replace(p)
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def signature():return {n:sha(ROOT/n) for n in TRAINING}
def cells():return read(ROOT/'configs/formal.json')['cells']
def frozen():
    f=read(ROOT/'configs/FROZEN.json');assert signature()==f['training_code']
    for p,h in f['config_hashes'].items():assert sha(ROOT/p)==h,p
    return f
def relative(p):return str(Path(p).relative_to(ROOT))
