"""Original stage/action OLS and EB moment. Covariance contraction avoids B-by-query arrays."""
import numpy as np
import learner as m
H,A=24,3

def basis(d):
    return np.concatenate([np.ones((*d['a'].shape,1)),d['x']],axis=2)

class Bank:
    def __init__(self,d,universe,seed,boot):
        self.d=d; self.X=basis(d); self.op={};self.rank={};self.n={}
        u,b=universe
        rng=np.random.default_rng(seed)
        uw=(rng.poisson(1,(boot,len(u))) if len(u)>1 else np.ones((boot,1)));bw=rng.poisson(1,(boot,len(b)))
        w=uw[:,np.searchsorted(u,d['upc'])]*bw[:,np.searchsorted(b,d['block'])]
        weights=np.vstack((np.ones(len(d['a'])),w))
        for h in range(H):
            for a in range(A):
                i=np.flatnonzero(d['a'][:,h]==a);x=self.X[i,h];root=np.sqrt(weights[:,i])
                self.rank[h,a]=np.linalg.matrix_rank(x,tol=1e-5) if len(i) else 0
                self.n[h,a]=len(i)
                op=np.linalg.pinv(x[None]*root[:,:,None],rcond=1e-5)*root[:,None,:]
                self.op[h,a]=(i,np.ascontiguousarray(op.reshape((boot+1)*x.shape[1],len(i))))
        self.boot=boot
    def fit(self,y):
        beta=np.zeros((self.boot+1,H,A,self.X.shape[-1]))
        for (h,a),(i,op) in self.op.items():
            beta[:,h,a]=(op@y[i,h]).reshape(self.boot+1,-1)
        return beta

def predict(beta,d):
    return np.einsum('nhi,hai->nha',basis(d),beta,optimize=True)

class Pair:
    def __init__(self,t,s,universe,seed,boot=64):
        self.t=Bank(t,universe,seed,boot);self.s=Bank(s,universe,seed,boot)
        self.gram=np.einsum('nhi,nhj->hij',self.t.X,self.t.X)/len(t['a'])
        self.valid=np.array([[min(self.t.n[h,a],self.s.n[h,a])>=max(5,self.t.rank[h,a]+1) for a in range(A)] for h in range(H)])
        self.reward=self.t.fit(t['r'])-self.s.fit(s['r']);self.rcache={}
    def component(self,beta,query,terminal):
        base=beta[0];center=beta[1:]-beta[1:].mean(0)
        cov=np.einsum('bhai,bhaj->haij',center,center)/(len(center)-1)
        signal=np.einsum('hai,hij,haj->ha',base,self.gram,base)
        variance=np.einsum('haij,hij->ha',cov,self.gram)
        valid=self.valid.copy()
        if terminal:valid[-1]=False
        moment=(signal-variance)[valid].mean() if valid.any() else 0.
        tau=max(float(moment),0.)
        x=basis(query)
        v=np.maximum(np.einsum('nhi,haij,nhj->nha',x,cov,x,optimize=True),0)
        k=np.divide(tau,tau+v,out=np.zeros_like(v),where=(tau+v)>0)*valid
        val=k*np.einsum('nhi,hai->nha',x,base)
        if terminal:assert not val[:,-1].any()
        return val,dict(tau=tau,kappa=float(k[:,valid].mean()) if valid.any() else 0.,signal=float(signal[valid].mean()),fit_variance=float(variance[valid].mean()),query_variance=float(v[:,valid].mean()),extreme=float(abs(val).max()))
    def evaluate(self,params,q):
        # Each Pair is used with stable, named query objects throughout its lifetime.
        key=id(q)
        if key not in self.rcache:self.rcache[key]=(q,self.component(self.reward,q,False))
        dr,mr=self.rcache[key][1]
        bc=self.t.fit(m.continuation(params,self.t.d))-self.s.fit(m.continuation(params,self.s.d))
        bc[:,-1]=0.
        dc,mc=self.component(bc,q,True)
        return dr,dc,dict(reward=mr,continuation=mc)

class ReplayCorrector:
    def __init__(self,source,folds,gamma):
        self.s=source;self.folds=folds;self.gamma=gamma
    def compute(self,params):
        rr=np.zeros((*self.s['a'].shape,A));cc=np.zeros_like(rr);self.diag=[]
        for indices,q,pair in self.folds:
            r,c,diag=pair.evaluate(params,q);rr[indices]=r;cc[indices]=self.gamma*c
            self.diag.append(diag)
        self.sample_parts=[np.take_along_axis(x,self.s['a'][:,:,None],2).ravel() for x in (rr,cc)]
        return rr+cc
