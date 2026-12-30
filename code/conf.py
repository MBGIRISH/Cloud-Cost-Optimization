import numpy as np
A=.2
def oq(s,a):  # finite-sample upper quantile; inf when n is too small
    n=len(s); k=int(np.ceil((n+1)*(1-a))); return np.inf if k>n else np.sort(s,0)[k-1]
def cqr(lo,hi,y,tlo,thi,asym=True,a=A):
    """columns = lead days; calibrated separately per column"""
    L=np.empty_like(tlo);U=np.empty_like(thi)
    for j in range(y.shape[1]):
        if asym: ql,qh=oq(lo[:,j]-y[:,j],a/2),oq(y[:,j]-hi[:,j],a/2)
        else: ql=qh=oq(np.maximum(lo[:,j]-y[:,j],y[:,j]-hi[:,j]),a)
        L[:,j]=tlo[:,j]-ql;U[:,j]=thi[:,j]+qh
    return np.maximum(L,0),np.maximum(U,np.maximum(L,0))
def met(y,L,U,a=A):
    w=U-L; return dict(cov=float(((y>=L)&(y<=U)).mean()),below=float((y<L).mean()),above=float((y>U).mean()),width=float(w.mean()),winkler=float((w+2/a*np.maximum(L-y,0)+2/a*np.maximum(y-U,0)).mean()))
def qfun(q,u):
    """piecewise-linear quantile function through (.1,.5,.9), linear tails, floored at 0"""
    a,b,c=q[...,0],q[...,1],q[...,2]
    r=np.where(u<.5,b+(u-.5)/.4*(b-a),b+(u-.5)/.4*(c-b)); return np.maximum(r,0)
def copula(qc,yc,qt,rng,ns=300,indep=False):
    """Gaussian copula over the 24 h of each day; correlation from calibration PITs"""
    from scipy.stats import norm
    D=qc.shape[1]//24
    a,b,c=qc[...,0],qc[...,1],qc[...,2]; e=1e-9
    u=np.where(yc<b,.5+.4*(yc-b)/(b-a+e),.5+.4*(yc-b)/(c-b+e)); u=np.clip(u,.02,.98)
    z=norm.ppf(u).reshape(-1,D,24).reshape(-1,24); R=np.eye(24) if indep else np.corrcoef(z.T)*.999+.001*np.eye(24)
    C=np.linalg.cholesky(R); lo=np.empty((len(qt),D));hi=lo.copy()
    for j in range(D):
        U=norm.cdf(rng.normal(size=(ns,24))@C.T); q=qt[:,24*j:24*j+24]
        s=qfun(q[None],U[:,None,:]).sum(2); lo[:,j],hi[:,j]=np.quantile(s,[.1,.9],axis=0)
    return lo,hi
