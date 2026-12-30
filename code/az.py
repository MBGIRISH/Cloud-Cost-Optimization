"""Real trace: Azure Functions Invocation Trace 2021 (14 days). Series = function; cost = GB-s and per-call price, 1 GB assumed."""
import sys,json,numpy as np,pandas as pd,torch,lightgbm as lgb,warnings,os; warnings.filterwarnings('ignore')
from models import *; from conf import *
from scipy.stats import wilcoxon
torch.set_num_threads(1); L,H=72,72; f='../az_func.pkl'
if not os.path.exists(f):
    d=pd.read_csv('../azf/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt'); d['h']=((d.end_timestamp-d.duration)//3600).clip(lower=0).astype(int); d['s']=d.app+'|'+d.func
    g=d.groupby(['s','h']).duration.agg(['sum','size']).reset_index(); pd.to_pickle({k:g.pivot(index='s',columns='h',values=k).reindex(columns=range(336)).fillna(0) for k in('sum','size')},f)
D=pd.read_pickle(f); sec=D['sum'].values; n=D['size'].values; app=np.array([s.split('|')[0] for s in D['sum'].index]); cost=sec*1.0*1.6e-5+n*2e-7
def wins(ids,orig):
    v,o=[z.ravel() for z in np.meshgrid(ids,orig,indexing='ij')]; I=o[:,None]+np.arange(-L,0); k=(n[v[:,None],I]>0).sum(1)>=6; v,o,I=v[k],o[k],I[k]
    J=o[:,None]+np.arange(H); C=cost[v[:,None],I]; m=C.mean(1,keepdims=True); N=n[v[:,None],I]; mn=N.mean(1,keepdims=True); S=sec[v[:,None],I]/np.maximum(N,1); ms=S.mean(1,keepdims=True)+1e-9
    x=np.concatenate([np.stack([np.log1p(N/mn),np.log1p(S/ms),(N>0)*1.,np.log1p(C/m)],-1),calfeat(I)],-1); y=cost[v[:,None],J]/m
    return dict(x=x.astype(np.float32),f=calfeat(J),c=np.log1p(y).astype(np.float32),d=np.log1p(y.reshape(-1,3,24).mean(2)).astype(np.float32),u=np.zeros((len(v),H,3),np.float32)),dict(v=v,o=o,m=m[:,0],y=y,yd=y.reshape(-1,3,24).mean(2))
T=lambda b:{k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in b.items()}
def gx(b,js):
    x=b['x'];n_=len(x);s=np.concatenate([x[:,:,:4].mean(1),x[:,:,:4].std(1),x[:,-24:,:4].mean(1),x[:,-1,:4]],1)
    return np.stack([np.concatenate([s,np.stack([x[:,24*k+j%24,:4] for k in range(3)],1).reshape(n_,-1),b['f'][:,j],np.full((n_,1),j)],1) for j in js],1)
def gd(b,js):
    x=b['x'];n_=len(x);s=np.concatenate([x[:,:,:4].mean(1),x[:,:,:4].std(1)]+[x[:,24*k:24*k+24,:4].mean(1) for k in range(3)],1); return np.stack([np.concatenate([s,b['f'][:,24*j+12,2:],np.full((n_,1),j)],1) for j in js],1)
def run(s,mode):
    rng=np.random.default_rng(s); U_=np.arange(len(app)) if mode!='app' else np.unique(app); A_=rng.permutation(U_); k=len(A_)
    ids=(lambda a:np.where(np.isin(app,a))[0]) if mode=='app' else (lambda a:np.sort(a))
    if mode=='time':   # every function; calibration outcomes are strictly earlier than test outcomes
        a,b=np.split(A_,[int(.88*k)]); tr,trm=wins(ids(a),np.arange(72,97,2)); va,_=wins(ids(b),np.arange(72,97,8)); ca,cm=wins(ids(A_),[168]); te,tm=wins(ids(A_),[240,264])
    else:
        at,av,ac,ae=np.split(A_,[int(.40*k),int(.48*k),int(.74*k)])
        tr,trm=wins(ids(at),np.arange(72,169,3)); va,_=wins(ids(av),np.arange(72,169,12)); ca,cm=wins(ids(ac),[240,264]); te,tm=wins(ids(ae),[240,264])
    if len(va['x'])<20 or len(ca['x'])<20 or len(te['x'])<10: return None
    R=dict(n=[len(tr['x']),len(ca['x']),len(te['x']),len(np.unique(cm['v'])),len(np.unique(tm['v']))]); inv=np.expm1; P={}
    for nm,k_ in {'LSTM, original':dict(dec='dense',att=False),'LSTM + calendar + attention':dict()}.items():
        torch.manual_seed(s); net,_=fit(Net(9,H,**k_),T(tr),T(va),seed=s,wu=0.,ep=30,stepcap=25); P[nm]=[[inv(z) for z in pred(net,T(b))[:2]] for b in(ca,te)]
    js=np.arange(0,H,3); X=gx(tr,js); X=X.reshape(-1,X.shape[-1]); Xd=gd(tr,range(3)); Xd=Xd.reshape(-1,Xd.shape[-1]); par=dict(n_estimators=150,learning_rate=.05,num_leaves=15,min_child_samples=50,n_jobs=1,verbose=-1,random_state=s,subsample=.5,subsample_freq=1)
    mh=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(X,tr['c'][:,js].ravel()) for a in(.1,.5,.9)]; md=[lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(Xd,tr['d'].ravel()) for a in(.1,.5,.9)]
    def lp(b): Z=gx(b,range(H));W=gd(b,range(3)); return [np.sort(np.stack([inv(m.predict(Z.reshape(-1,Z.shape[-1]))) for m in mh],-1).reshape(len(Z),H,3),-1),np.sort(np.stack([inv(m.predict(W.reshape(-1,W.shape[-1]))) for m in md],-1).reshape(len(Z),3,3),-1)]
    P['Direct LightGBM (quantile)']=[lp(ca),lp(te)]
    yt=tm['yd'];yc=cm['yd']; pt={}
    past=inv(te['x'][:,:,3]); pt['Last-day repeat']=np.tile(past[:,-24:].mean(1)[:,None],(1,3)); pt['3-day profile']=np.tile(past.mean(1)[:,None],(1,3))
    for q in P: pt[q+' (sum of hourly P50)']=P[q][1][0][...,1].reshape(-1,3,24).mean(2); pt[q+' (daily head P50)']=P[q][1][1][...,1]
    w=1.
    R['pt']={q:dict(mae=float(np.abs(z-yt).mean()),med=float(np.median(np.abs(z-yt))),bias=float((z-yt).mean())) for q,z in pt.items()}
    R['iv']={}
    for q in P:
        (hc,dc),(ht,dt)=P[q]; sc,st=hc.reshape(-1,3,24,3).mean(2),ht.reshape(-1,3,24,3).mean(2); I={}
        I['Sum of hourly P10/P90']=(st[...,0],st[...,2]); l,h=copula(hc,cm['y'],ht,rng); I['Gaussian-copula paths']=(l/24,h/24); I['Direct daily quantile head']=(dt[...,0],dt[...,2])
        g=np.log1p; e=np.expm1
        for nm,a,b in(('CQR on summed quantiles',sc,st),('CQR on daily head',dc,dt)): l,h=cqr(g(a[...,0]),g(a[...,2]),g(yc),g(b[...,0]),g(b[...,2]),True); I[nm]=(e(l),e(h))
        hcov=dict(cov=float(((tm['y']>=ht[...,0]-1e-9)&(tm['y']<=ht[...,2]+1e-9)).mean()))
        def lm(y,l,h): 
            r=met(y,l,h); r['wl']=met(g(y),g(l),g(h))['winkler']; r['logw']=float((g(h)-g(l)).mean()); r['appcov']=float(np.mean([((y>=l)&(y<=h))[app[tm['v']]==a].mean() for a in np.unique(app[tm['v']])])); return r
        R['iv'][q]={k_:lm(yt,*x) for k_,x in I.items()}; R['iv'][q]['hourly']=hcov
    return R
out=[];mode=sys.argv[3]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=run(s,mode); print(s,None if r is None else (r['n'],{k:round(v['cov'],3) for k,v in r['iv']['LSTM + calendar + attention'].items()},{k:round(v['cov'],3) for k,v in r['iv']['Direct LightGBM (quantile)'].items()}),flush=True)
    if r: r['s']=s; out.append(r); json.dump(out,open(f'../out/az_{mode}.json','w'))
