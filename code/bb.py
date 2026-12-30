"""Bitbrains fastStorage: one run per seed. Hours 0-383 train, 384-551 calibrate, 552-719 test."""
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
for L,nm in((72,'Direct LightGBM (72 h)'),(168,'Direct LightGBM (168 h)')):
    tr,va,ca,cm,te,tm=sets(L); tr={k:np.concatenate([tr[k],va[k]]) for k in tr}; js=rng.choice(H,14,replace=False); X=flat(gx(tr,js)); Xd=flat(gd(tr,range(7))); o=[[],[]]
    mh=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(X,tr['c'][:,js].ravel()) for a in(.1,.5,.9)]; md=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(Xd,tr['d'].ravel()) for a in(.1,.5,.9)]
    q=[(np.sort(np.stack([m.predict(flat(gx(b,range(H)))) for m in mh],-1),-1).reshape(N,H,3),np.sort(np.stack([m.predict(flat(gd(b,range(7)))) for m in md],-1),-1).reshape(N,7,3)) for b in(ca,te)]
    u=[lgb.LGBMRegressor(**par).fit(X,tr['u'][:,js,k].ravel()) for k in(0,1)]; uu=[np.stack([m.predict(flat(gx(b,range(H)))) for m in u],-1).reshape(N,H,2) for b in(ca,te)]
    P[nm]=dict(c=[q[0][0],q[1][0]],d=[q[0][1],q[1][1]],u=uu); print(nm,time.time()-t0,flush=True)
tr,va,ca,cm,te,tm=sets(72)
for nm,k in {'LSTM, original':dict(dec='dense',att=False),'LSTM + calendar + attention':dict()}.items():
    torch.manual_seed(S); net,e=fit(Net(9,H,**k),T(tr),T(va),seed=S); a,b=pred(net,T(ca)),pred(net,T(te)); P[nm]=dict(c=[a[0],b[0]],d=[a[1],b[1]],u=[a[2][...,:2],b[2][...,:2]]); print(nm,e,time.time()-t0,flush=True)
yc,yt=ca['d'],te['d']; R=dict(seed=S,N=N); pt={}
past=te['x'][:,:,3]; pt['Last-day repeat']=np.tile(past[:,-24:].mean(1)[:,None],(1,7)); pt['Three-day profile']=np.tile(past.mean(1)[:,None],(1,7)); pt['Last-week repeat']=cost[:,384:552].reshape(N,7,24).mean(2)/tm['m'][:,None]
for n in P: pt[n]=P[n]['d'][1][...,1]; pt[n+' |sumP50']=P[n]['c'][1][...,1].reshape(N,7,24).mean(2)
M=tm['m'][:,None]; R['pt']={n:dict(mae=float(np.abs(z-yt).mean()),wape=float(100*np.abs((z-yt)*M).sum()/(yt*M).sum()),bias=float((z-yt).mean())) for n,z in pt.items()}; R['pervm']={n:np.abs(z-yt).mean(1).tolist() for n,z in pt.items() if '|' not in n}
# volatility group known at forecast time: SD of the last 72 h of normalized cost
def vol(b): return b['x'][:,-72:,3].std(1)
cut=np.quantile(vol(ca),[1/3,2/3]); gc,gt=np.digitize(vol(ca),cut),np.digitize(vol(te),cut)
def grp(lo,hi,y,tl,th,gc,gt):
    L=np.empty_like(tl);U=np.empty_like(th)
    for g in range(3): L[gt==g],U[gt==g]=cqr(lo[gc==g],hi[gc==g],y[gc==g],tl[gt==g],th[gt==g])
    return L,U
R['iv']={};R['cross']={};dow=(((552+OFF)//24+np.arange(7))%7)>=5
def rep(y,LU,g): ok=(y>=LU[0])&(y<=LU[1]); return {**met(y,*LU),'g':[float(ok[g==k].mean()) for k in range(3)],'day':ok.mean(0).tolist(),'week':float(((y.mean(1)>=LU[0].mean(1))&(y.mean(1)<=LU[1].mean(1))).mean())}
for n in P:
    if n=='LSTM, original': continue
    c0,c1=P[n]['c'];d0,d1=P[n]['d']; s0,s1=[z.reshape(N,7,24,3).mean(2) for z in(c0,c1)]; I={}
    I['Sum of hourly P10/P90']=(s1[...,0],s1[...,2]); l,h=copula(c0,ca['c'],c1,rng); I['Gaussian-copula paths']=(l/24,h/24); I['Direct daily quantile head']=(d1[...,0],d1[...,2])
    I['CQR on summed quantiles']=cqr(s0[...,0],s0[...,2],yc,s1[...,0],s1[...,2]); I['CQR on daily head']=cqr(d0[...,0],d0[...,2],yc,d1[...,0],d1[...,2]); I['CQR on daily head, by group']=grp(d0[...,0],d0[...,2],yc,d1[...,0],d1[...,2],gc,gt)
    hl,hu=cqr(c0[...,0],c0[...,2],ca['c'],c1[...,0],c1[...,2]); I['Hourly CQR, then summed']=(hl.reshape(N,7,24).mean(2),hu.reshape(N,7,24).mean(2)); hcal=float(((te['c']>=hl)&(te['c']<=hu)).mean())
    R['iv'][n]={k:rep(yt,v,gt) for k,v in I.items()}; R['iv'][n]['hourlycal']=hcal; R['iv'][n]['hourly']=float(((te['c']>=c1[...,0])&(te['c']<=c1[...,2])).mean())
    wk=lambda a:a.mean(1,keepdims=True); R['iv'][n]['weekcqr']=met(wk(yt),*cqr(wk(s0[...,0]),wk(s0[...,2]),wk(yc),wk(s1[...,0]),wk(s1[...,2])))
    # exchangeable design: calibrate on half of the machines, test on the other half, same week, 100 random splits
    a={'CQR on daily head':[], 'CQR on daily head, by group':[]}
    for r in range(100):
        q=rng.permutation(N);i,j=q[:N//2],q[N//2:]
        a['CQR on daily head'].append(rep(yt[j],cqr(d1[i][...,0],d1[i][...,2],yt[i],d1[j][...,0],d1[j][...,2]),gt[j])); a['CQR on daily head, by group'].append(rep(yt[j],grp(d1[i][...,0],d1[i][...,2],yt[i],d1[j][...,0],d1[j][...,2],gt[i],gt[j]),gt[j]))
    R['cross'][n]={k:dict(cov=float(np.mean([z['cov'] for z in v])),sd=float(np.std([z['cov'] for z in v])),g=np.mean([z['g'] for z in v],0).tolist()) for k,v in a.items()}
if S==0 and PR=='base': np.savez('../out/bbex.npz',yt=yt,m=tm['m'],vol=vol(te),s=P['Direct LightGBM (168 h)']['c'][1].reshape(N,7,24,3).mean(2))
# ---- vCPU right-sizing on 5-minute demand
cat=np.array([1,2,4,8,16,32]); D5=Z['cpu5']/100*core[:,None]; need=D5[:,552*12:]; pk72=D5[:,480*12:552*12].max(1); p995=np.quantile(D5[:,216*12:552*12],.995,axis=1); fp=np.clip(P['Direct LightGBM (72 h)']['u'][1][...,0].max(1),0,None)*core; fp2=np.clip(P['Direct LightGBM (168 h)']['u'][1][...,0].max(1),0,None)*core
size=lambda pk,la:cat[np.minimum(np.searchsorted(cat,np.minimum(pk*la,32)-1e-9),5)]; viol=lambda s:(need>.9*s[:,None]).mean(1)
def ev_(s,j=slice(None)): v=viol(s)[j]; return [float(100*(1-s[j].sum()/core[j].sum())),float(100*v.mean()),float(100*(v>.01).mean())]
Q={'Keep current size':ev_(core),'Past 72 h peak + 20%':ev_(size(pk72,1.2)),'14-day P99.5 + 20% (AWS-style)':ev_(size(p995,1.2)),'Forecast peak, no margin':ev_(size(fp2,1.)),'Oracle':ev_(cat[np.minimum(np.searchsorted(cat,need.max(1)/.9-1e-9),5)])}
lam=np.round(np.exp(np.arange(np.log(.3),np.log(60),.05)),4); Vs={k:np.stack([viol(size(pk,l)) for l in lam]) for k,pk in(('Past 72 h peak',pk72),('14-day P99.5',p995),('Forecast peak',fp2))}; Ss={k:np.stack([size(pk,l) for l in lam]) for k,pk in(('Past 72 h peak',pk72),('14-day P99.5',p995),('Forecast peak',fp2))}
for eps in(.01,.02):
    for k in Vs:
        o=[]
        for r in range(200):
            q=rng.permutation(N);i,j=q[:N//2],q[N//2:]; ok=(Vs[k][:,i].sum(1)+1)/(len(i)+1)<=eps
            if not ok.any(): continue
            t=int(np.argmax(ok)); v=Vs[k][t,j]; o.append([100*(1-Ss[k][t,j].sum()/core[j].sum()),100*v.mean(),100*(v>.01).mean(),lam[t]])
        Q[f'{k} + CRC {eps}']=(np.mean(o,0).tolist()+[len(o)]) if o else None
R['size']=Q
# ---- idle rule against what happened next: "in use" = some hour above 20% CPU in the following week
def idle(o0):
    c3,m3,c14=cpu[:,o0-72:o0],mem[:,o0-72:o0],cpu[:,o0-336:o0]; return dict(orig=((c3<20)&(m3<30)).any(1),all72=((c3<20)&(m3<30)).all(1),aws=Z['cpu5'][:,(o0-336)*12:o0*12].max(1)<5,s=np.quantile(c14,.99,axis=1),busy=cpu[:,o0:o0+168].max(1)>20)
A0,A1=idle(384),idle(552); ref=A0['s'][A0['busy']]; pv=(1+(ref[None]<=A1['s'][:,None]).sum(1))/(len(ref)+1); b=A1['busy']; F={'orig':A1['orig'],'all72':A1['all72'],'aws':A1['aws'],'conf':pv<=.05}
R['idle']=dict(busy=int(b.sum()),n=N,**{k:dict(flag=float(100*f.mean()),fa=float(100*f[b].mean()),wake=float(100*b[f].mean()) if f.any() else None,hit=float(100*f[~b].mean())) for k,f in F.items()})
R['time']=time.time()-t0; json.dump(R,open(f'../out/bb_{PR}{S}.json','w')); print('done',R['time'])
