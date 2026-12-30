"""Refit the 168 h LightGBM of bb.py for one seed and save its forecasts (input of forward.py)."""
import sys,json,time,numpy as np,torch,lightgbm as lgb,warnings; warnings.filterwarnings('ignore')
from models import *; from conf import *; from gen import cost_fn
torch.set_num_threads(1); S=int(sys.argv[1]); PR=sys.argv[2] if len(sys.argv)>2 else 'base'; H=168; t0=time.time()
Z=np.load('../bb/bb.npz'); cpu,mem,io,core=Z['cpu'],Z['mem'],Z['io'],Z['cores']; N=len(cpu)
cost=cost_fn(np.minimum(cpu,100),core[:,None]) if PR=='base' else (core[:,None]*np.minimum(cpu,100)/100*.04048+Z['memgb'][:,None]*mem/100*.004445+1e-6)  # 'use': pay only for what is used
WD=0  # trace starts Mon 12 Aug 2013 13:40 UTC
OFF=13+1  # first bin starts 13:40 -> hour-of-day label 14
def wins(v,orig,L):
    v,o=[z.ravel() for z in np.meshgrid(v,orig,indexing='ij')]; I=o[:,None]+np.arange(-L,0); J=o[:,None]+np.arange(H)
    C=cost[v[:,None],I]; m=C[:,-72:].mean(1,keepdims=True); D=io[v[:,None],I]; md=D[:,-72:].mean(1,keepdims=True)+1e-3
    x=np.concatenate([np.stack([cpu[v[:,None],I]/100,mem[v[:,None],I]/100,np.log1p(D/md),C/m],-1),calfeat(I+OFF)],-1); y=cost[v[:,None],J]/m
    u=np.stack([cpu[v[:,None],J]/100,mem[v[:,None],J]/100,np.log1p(io[v[:,None],J]/md)],-1)
    return dict(x=x.astype(np.float32),f=calfeat(J+OFF),c=y.astype(np.float32),d=y.reshape(-1,7,24).mean(2).astype(np.float32),u=u.astype(np.float32)),dict(v=v,o=o,m=m[:,0])
T=lambda b:{k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in b.items()}
rng=np.random.default_rng(S); p=rng.permutation(N); tv,vv=p[int(.12*N):],p[:int(.12*N)]
def sets(L): return wins(tv,np.arange(max(72,L),217,8),L)[0],wins(vv,np.arange(max(72,L),217,24),L)[0],*wins(np.arange(N),[384],L),*wins(np.arange(N),[552],L)
def gx(b,js):
    x=b['x'];n=len(x);L=x.shape[1]; s=np.concatenate([x[:,-72:,:4].mean(1),x[:,-72:,:4].std(1),x[:,-72:,:4].max(1),x[:,-24:,:4].mean(1),x[:,-1,:4]]+([x[:,:,:4].mean(1),x[:,:,3].std(1)[:,None]] if L>72 else []),1); out=[]
    for j in js:
        hh=np.stack([x[:,L-24*(k+1)+j%24,:4] for k in range(3)],1).reshape(n,-1); e=[x[:,j,:4]] if L==168 else []
        out.append(np.concatenate([s,hh,*e,b['f'][:,j],np.full((n,1),j)],1))
    return np.stack(out,1)
def gd(b,js):
    x=b['x'];n=len(x);L=x.shape[1]; dy=x[:,:,:4].reshape(n,L//24,24,4).mean(2); s=np.concatenate([x[:,-72:,:4].mean(1),x[:,-72:,:4].std(1),x[:,-72:,3].max(1)[:,None],dy.reshape(n,-1),x[:,:,3].std(1)[:,None]],1)
    return np.stack([np.concatenate([s]+([dy[:,j]] if L==168 else [])+[b['f'][:,24*j:24*j+24].mean(1),np.full((n,1),j)],1) for j in js],1)
par=dict(n_estimators=200,learning_rate=.05,num_leaves=31,min_child_samples=40,n_jobs=1,verbose=-1,subsample=.5,subsample_freq=1,random_state=S); P={}
def flat(a): return a.reshape(-1,a.shape[-1])
rng.choice(H,14,replace=False)
for L,nm in((168,'Direct LightGBM (168 h)'),):
    tr,va,ca,cm,te,tm=sets(L); tr={k:np.concatenate([tr[k],va[k]]) for k in tr}; js=rng.choice(H,14,replace=False); X=flat(gx(tr,js)); Xd=flat(gd(tr,range(7))); o=[[],[]]
    mh=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(X,tr['c'][:,js].ravel()) for a in(.1,.5,.9)]; md=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(Xd,tr['d'].ravel()) for a in(.1,.5,.9)]
    q=[(np.sort(np.stack([m.predict(flat(gx(b,range(H)))) for m in mh],-1),-1).reshape(N,H,3),np.sort(np.stack([m.predict(flat(gd(b,range(7)))) for m in md],-1),-1).reshape(N,7,3)) for b in(ca,te)]
    u=[lgb.LGBMRegressor(**par).fit(X,tr['u'][:,js,k].ravel()) for k in(0,1)]; uu=[np.stack([m.predict(flat(gx(b,range(H)))) for m in u],-1).reshape(N,H,2) for b in(ca,te)]
    P[nm]=dict(c=[q[0][0],q[1][0]],d=[q[0][1],q[1][1]],u=uu); print(nm,time.time()-t0,flush=True)

x=P['Direct LightGBM (168 h)']; vol=lambda b:b['x'][:,-72:,3].std(1)
np.savez(f'../out/pred{S}.npz',c0=x['c'][0],c1=x['c'][1],d0=x['d'][0],d1=x['d'][1],u=x['u'][1][...,0],u0=x['u'][0][...,0],yc=ca['d'],yt=te['d'],hc=ca['c'],ht=te['c'],m=tm['m'],vc=vol(ca),vt=vol(te)); print('ok',S,time.time()-t0)
