"""Checks added in the final audit; separate implementation of calibration and risk control.
1. margin set on the calibration week, applied to the next week; 2. bootstrap over servers; 3. idle test on random halves of the busy servers."""
import numpy as np, json, math
Z=np.load('../bb/bb.npz'); core=Z['cores']; cpu=Z['cpu']; D5=Z['cpu5']/100*core[:,None]; N=len(core); cat=np.array([1,2,4,8,16,32]); O={}
grid=np.round(np.exp(np.arange(np.log(.3),np.log(60),.05)),4); rng=np.random.default_rng(123)
sz=lambda pk,la:cat[np.minimum(np.searchsorted(cat,np.minimum(pk*la,32)-1e-9),5)]
loss=lambda s,o:(D5[:,o*12:(o+168)*12]>.9*s[:,None]).mean(1)
def kth(s,a): s=sorted(s); k=math.ceil((len(s)+1)*(1-a)); return s[k-1] if k<=len(s) else math.inf
def cal(l,h,y,tl,th):
    L,U=tl.copy(),th.copy()
    for j in range(y.shape[1]): L[:,j]=np.maximum(tl[:,j]-kth(l[:,j]-y[:,j],.1),0); U[:,j]=th[:,j]+kth(y[:,j]-h[:,j],.1)
    return L,np.maximum(U,L)
fw={.01:[],.02:[]}; ok={'sum':[],'cal_sum':[],'cal_daily':[]}; ex={'sum':[],'daily':[]}; mx=[]
for S in range(5):
    p=np.load(f'../out/pred{S}.npz'); f=lambda a:a.reshape(N,7,24,3).mean(2); s0,s1,yc,yt=f(p['c0']),f(p['c1']),p['yc'],p['yt']
    for k,(L,U) in {'sum':(s1[...,0],s1[...,2]),'cal_sum':cal(s0[...,0],s0[...,2],yc,s1[...,0],s1[...,2]),'cal_daily':cal(p['d0'][...,0],p['d0'][...,2],yc,p['d1'][...,0],p['d1'][...,2])}.items(): ok[k].append(((yt>=L)&(yt<=U)).mean(1))
    for r in range(100):
        q=rng.permutation(N); i,j=q[:N//2],q[N//2:]
        for k,q1 in(('sum',s1),('daily',p['d1'])): L,U=cal(q1[i][...,0],q1[i][...,2],yt[i],q1[j][...,0],q1[j][...,2]); ex[k].append(100*((yt[j]>=L)&(yt[j]<=U)).mean())
    a,b=[np.clip(p[u].max(1),0,None)*core for u in('u0','u')]; full=np.full(N,32); L0=np.stack([loss(sz(a,l),384) for l in grid]+[loss(full,384)]); L1=np.stack([loss(sz(b,l),552) for l in grid]+[loss(full,552)])
    assert (np.diff(L0,axis=0)<=1e-12).all() and (np.diff(L1,axis=0)<=1e-12).all(); mx.append([float(max(L0[-2].max(),L1[-2].max())),int((L0[-2]>.01).sum()),float(max(L0[-1].max(),L1[-1].max()))])
    for e in fw: t=int(np.argmax((L0.sum(1)+1)/(N+1)<=e)); assert t<len(grid); s=sz(b,grid[t]); v=L1[t]; fw[e].append((100*(1-s.sum()/core.sum()),100*v.mean(),100*(v>.01).mean(),grid[t]))
O['forward']={str(e):dict(mean=np.mean(v,0).tolist(),worst_violation=float(np.max(np.array(v)[:,1]))) for e,v in fw.items()}; O['loss_at_largest_margin']=mx  # [max loss at the last finite margin, servers above 1%, max loss when every server gets 32 vCPUs]
O['coverage']={k:dict(mean=float(100*np.mean(v)),ci=[float(x) for x in np.percentile([100*np.mean(v,0)[rng.integers(0,N,N)].mean() for _ in range(2000)],[2.5,97.5])]) for k,v in ok.items()}; O['exchangeable']={k:float(np.mean(v)) for k,v in ex.items()}
need=D5[:,552*12:].max(1); orc=cat[np.minimum(np.searchsorted(cat,need/.9-1e-9),5)]; O['oracle']=dict(larger=int((orc>core).sum()),smaller=int((orc<core).sum()))
s=np.quantile(cpu[:,216:552],.99,axis=1); b=cpu[:,552:720].max(1)>20; b0=cpu[:,384:552].max(1)>20; fa=[]
for _ in range(1000): q=rng.permutation(np.where(b)[0]); i,j=q[:len(q)//2],q[len(q)//2:]; fa.append(((1+(s[i][None]<=s[j][:,None]).sum(1))/(len(i)+1)<=.05).mean())
O['idle']=dict(reference=int(b0.sum()),busy=int(b.sum()),both=int((b&b0).sum()),halves=float(100*np.mean(fa)))
O['cpu_over_100']=float(100*(Z['cpu5']>100).mean()); O['surcharge_hours']=float(100*(cpu>80).mean())
json.dump(O,open('../out/forward.json','w'),indent=1); print(json.dumps(O,indent=1))
