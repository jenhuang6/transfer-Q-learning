"""Unified v6 target/source MDP. Population objects are generation/evaluation only."""
import numpy as np
from mdp_utils import (STATES,FEATURES,GAMMA,generate_log,subset,greedy_policy,
    softened_policy,evaluate,optimal,correction_truth)

SOURCES=('s1','s2','s3','s4')
SETTINGS=tuple('composition_'+str(n) for n in (0,25,50,75,100))+('complementary',)
PRIMARY=('composition_0','composition_50','composition_100','complementary')


def source_role(setting,source,rotation=0):
    role=(SOURCES.index(source)-int(rotation))%4
    if setting=='complementary':return dict(role=role,kind='regional',bad_z=1 if role<2 else -1)
    count=int(setting.split('_')[1])//25
    return dict(role=role,kind=('exact' if role%2==0 else 'offset') if role<count else 'incompatible')


def domain_parameters(source='target',setting='composition_0',rotation=0):
    z=STATES[:,0];chi=np.zeros(10);beta=np.full(10,.7);xi=0.
    role=None if source=='target' else source_role(setting,source,rotation)
    if role:
        if role['kind']=='offset':xi=1.
        if role['kind']=='incompatible':chi[:]=.4;beta[:]=-.3
        elif role['kind']=='regional':
            take=z==role['bad_z'];chi[take]=.4;beta[take]=-.3
    return chi,beta,xi,role


def make_mdp(H=10,source='target',setting='composition_0',rotation=0):
    if H!=10:raise ValueError('v6 fixes H=10')
    if source not in ('target',)+SOURCES or setting not in SETTINGS:raise ValueError('Unknown domain')
    z,u=STATES.T;a=np.arange(3)[None,:]
    chi,beta,xi,role=domain_parameters(source,setting,rotation)
    reward=.3*z[:,None]-.5*(a-(1+.5*z[:,None]+.25*u[:,None]))**2-chi[:,None]*a**2+xi
    positive=1/(1+np.exp(-(.6*z[:,None]+.2*u[:,None]+beta[:,None]*(a-1))))
    pz=np.where(z[None,None,:]==1,positive[:,:,None],1-positive[:,:,None])
    mean=.6*u[:,None]+.3*(a-1)
    pu=np.exp(-.5*(u[None,None,:]-mean[:,:,None])**2)
    pu/=pu[:,:,:5].sum(-1,keepdims=True)
    kernel=pz*pu
    np.testing.assert_allclose(kernel.sum(-1),1.,atol=1.e-14)
    return dict(H=10,N=10,K=3,gamma=GAMMA,states=STATES.copy(),features=FEATURES.copy(),
        r=np.broadcast_to(reward,(10,10,3)).copy(),p=np.broadcast_to(kernel,(10,10,3,10)).copy(),
        initial=np.full(10,.1),source=source,setting=setting,rotation=int(rotation),role_spec=role,
        name='v6_target_H10' if source=='target' else f'v6_{setting}_{source}_rotation{rotation}_H10')


def population_replay_pool(target,sources,alpha=.5):
    """Conditional MDP of the population stratified replay, with full support.

    Each domain is uniform over logged (trajectory,stage) rows within region.
    Conditional on h,s,a the common target region sampling factor cancels;
    domain weights are proportional to w_d*d_h^d(s)/sum_h Pr_d(region).
    This is not an unweighted arithmetic mixture of kernels at every state.
    """
    domains=[target]+sources;probs=np.r_[1-alpha,np.full(len(sources),alpha/len(sources))]
    behavior=np.full((10,10,3),1/3)
    occupancies=[evaluate(m,behavior)['occupancy'] for m in domains]
    region=(FEATURES[:,0]>0).astype(int);factors=[]
    for w,d in zip(probs,occupancies):
        mass=np.array([d[:,region==b].sum() for b in (0,1)])
        factors.append(w*d/mass[region][None,:])
    factor=np.stack(factors);factor/=factor.sum(0,keepdims=True)
    pooled=dict(target)
    pooled['r']=np.einsum('dhs,dhsa->hsa',factor,np.stack([m['r'] for m in domains]))
    pooled['p']=np.einsum('dhs,dhsaj->hsaj',factor,np.stack([m['p'] for m in domains]))
    return pooled
