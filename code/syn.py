import sys,json,time,numpy as np,torch,lightgbm as lgb,pickle,warnings; warnings.filterwarnings('ignore')
from gen import *; from models import *; from conf import *
from sklearn.linear_model import Ridge
torch.set_num_threads(1); S=int(sys.argv[1]); L,H=72,168; t0=time.time()
F=fleet(1000+S,320); tr,ca,te=np.arange(120),np.arange(120,220),np.arange(220,320)
def wins(v,orig,F=F):
    v,o=[z.ravel() for z in np.meshgrid(v,orig,indexing='ij')]
    I=o[:,None]+np.arange(-L,0); J=o[:,None]+np.arange(H)
    U=F['util'][v[:,None],I]; C=F['cost'][v[:,None],I]; m=C.mean(1,keepdims=True)
    x=np.concatenate([U/100,(C/m)[...,None],calfeat(I)],-1)
    yc=F['cost'][v[:,None],J]; yu=F['util'][v[:,None],J]
    return dict(x=x.astype(np.float32),f=calfeat(J),c=(yc/m).astype(np.float32),d=(yc/m).reshape(-1,7,24).mean(2).astype(np.float32),u=(yu/100).astype(np.float32)),dict(v=v,o=o,m=m[:,0],yc=yc,yd=yc.reshape(-1,7,24).sum(2),yu=yu)
T=lambda b:{k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in b.items()}
trb,trm=wins(tr,np.arange(72,45*24-H+1,8)); vab,_=wins(tr,np.arange(45*24,52*24-H+24,24)[:1]+np.arange(0,24,6))
ev=np.arange(52*24+72-72,83*24+1,24)  # targets start after day 52 (training targets end at day 45, validation at day 53)
ev=np.arange(54*24,83*24+1,24)
cab,cam=wins(ca,ev); teb,tem=wins(te,ev); print('win',len(trb['x']),len(cab['x']),flush=True)
P={}; R={'seed':S}
def hourly(name,c,u=None,d=None):   # normalised in, dollars out
    P[name]=dict(c=c,u=u,d=d)
def split(q,k): n=len(cam['v']); return q[:n] if k=='ca' else q[n:]
allx={k:np.concatenate([cab[k],teb[k]]) for k in cab}; allm=np.concatenate([cam['m'],tem['m']])
y3=allx['x'][:,-72:]; X4=np.concatenate([y3[...,3:4],y3[...,:3]],-1)
ld=np.tile(X4[:,-24:],(1,7,1)); hourly('Last-day repeat',ld[...,0],ld[...,1:])
pf=np.tile(X4.reshape(-1,3,24,4).mean(1),(1,7,1)); hourly('3-day profile',pf[...,0],pf[...,1:])
v=np.concatenate([cam['v'],tem['v']]);o=np.concatenate([cam['o'],tem['o']]);I=o[:,None]+np.arange(-168,0)
hourly('Last-week repeat*',F['cost'][v[:,None],I]/allm[:,None],F['util'][v[:,None],I]/100)
rg=Ridge(alpha=1.).fit(trb['x'].reshape(len(trb['x']),-1),np.concatenate([trb['c'],trb['u'].reshape(len(trb['x']),-1)],1)); z=rg.predict(allx['x'].reshape(len(allx['x']),-1)); hourly('Direct ridge',z[:,:H],z[:,H:].reshape(-1,H,3))
# direct LightGBM quantile
def gx(b,js):
    x=b['x']; n=len(x); s=np.concatenate([x[:,:,:4].mean(1),x[:,:,:4].std(1),x[:,:,:4].max(1),x[:,-24:,:4].mean(1),x[:,-1,:4]],1); out=[]
    for j in js:
        hh=np.stack([x[:,24*k+j%24,:4] for k in range(3)],1).reshape(n,-1); out.append(np.concatenate([s,hh,b['f'][:,j],np.full((n,1),j)],1))
    return np.stack(out,1)
rng=np.random.default_rng(S); js=rng.choice(H,14,replace=False); Xg=gx(trb,js).reshape(-1,20+12+6); 
Xe=gx(allx,range(H)).reshape(-1,38); par=dict(n_estimators=200,learning_rate=.05,num_leaves=31,n_jobs=1,verbose=-1,subsample=.5,subsample_freq=1,random_state=S)
q=np.stack([lgb.LGBMRegressor(objective='quantile',alpha=a,**par).fit(Xg,trb['c'][:,js].ravel()).predict(Xe) for a in (.1,.5,.9)],-1).reshape(-1,H,3); q=np.sort(q,-1)
u=np.stack([lgb.LGBMRegressor(**par).fit(Xg,trb['u'][:,js,k].ravel()).predict(Xe) for k in range(3)],-1).reshape(-1,H,3); hourly('Direct LightGBM (quantile)',q,u); print('lgb',time.time()-t0,flush=True); del Xe
# recursive LightGBM (24 lags of 4 signals + target-hour calendar), as in the original project
Z=trb['x'][:,:,:4]; ii=np.arange(24,72,4); XR=np.concatenate([np.concatenate([Z[:,i-24:i].reshape(len(Z),-1),trb['x'][:,i,4:]],1) for i in ii]); ms=[lgb.LGBMRegressor(**{**par,'n_estimators':150}).fit(XR,np.concatenate([Z[:,i,k] for i in ii])) for k in range(4)]
hist=allx['x'][:,-24:,:4].copy(); out=[]
for j in range(H):
    xx=np.concatenate([hist.reshape(len(hist),-1),allx['f'][:,j]],1); p=np.stack([m.predict(xx) for m in ms],1); out.append(p); hist=np.concatenate([hist[:,1:],p[:,None]],1)
z=np.stack(out,1); hourly('Recursive LightGBM',z[...,3],z[...,:3]); print('rec',time.time()-t0,flush=True)
tT,vT,aT=T(trb),T(vab),T(allx)
cfg={'DLinear (quantile)':dict(enc='dlinear'),'TCN':dict(enc='tcn',dec='dense',att=False),'GRU':dict(enc='gru',dec='dense',att=False),'LSTM, original':dict(dec='dense',att=False),
 'LSTM + calendar queries':dict(att=False),'LSTM + calendar + attention':dict()}
nets={}
for nme,k in cfg.items():
    torch.manual_seed(S); net,e=fit(Net(9,H,**k),tT,vT,seed=S); c,d,u=pred(net,aT); hourly(nme,c,u,d); nets[nme]=net; print(nme,e,time.time()-t0,flush=True)
def zero(b,cols): b=dict(b); b['x']=b['x'].clone(); b['x'][...,cols]=0; return b
torch.manual_seed(S); net,_=fit(Net(9,H),tT,vT,seed=S,wu=0.); c,d,u=pred(net,aT); hourly('abl: cost-only (single task)',c,None,d)
zz=lambda b:{**zero(b,[4,5,6,7,8]),'f':b['f']*0}; torch.manual_seed(S); net,_=fit(Net(9,H),zz(tT),zz(vT),seed=S); c,d,u=pred(net,zz(aT)); hourly('abl: no calendar',c,u,d)
torch.manual_seed(S); net,_=fit(Net(9,H),tT,vT,seed=S,wd=0.); c,_,u=pred(net,aT); hourly('abl: no daily head',c,u,None); print('abl',time.time()-t0,flush=True)
# ---- point accuracy
y=allx['c']; res={}; pervm={}
tm=tem['m'][:,None]; yd=tem['yd']; tv=tem['v']
for n,p in P.items():
    c=p['c'][...,1] if p['c'].ndim==3 else p['c']; c=split(c,'te')*tm; fd=c.reshape(-1,7,24).sum(2); e=fd-yd; dn=yd/tm/24; en=e/tm/24
    r=dict(mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),mape=100*np.abs(e/yd).mean(),wmape=100*np.abs(e).sum()/yd.sum(),r2=1-(e**2).sum()/((yd-yd.mean())**2).sum(),r2n=1-(en**2).sum()/((dn-dn.mean())**2).sum(),day=[100*np.abs(e/yd)[:,j].mean() for j in range(7)])
    if p['u'] is not None:
        uu=split(p['u'],'te').reshape(-1,7,24,3).mean(2)*100; yu=tem['yu'].reshape(-1,7,24,3).mean(2)
        for k,g in enumerate(['cpu','mem','disk']): r[g+'_mae']=np.abs(uu-yu)[...,k].mean(); r[g+'_r2']=1-((uu-yu)[...,k]**2).sum()/((yu[...,k]-yu[...,k].mean())**2).sum()
    if p['c'].ndim==3:
        qh=split(p['c'],'te'); ee=teb['c'][...,None]-qh; t=np.array([.1,.5,.9]); r['pin_h']=np.maximum(t*ee,(t-1)*ee).mean(); r['cov_h']=((teb['c']>=qh[...,0])&(teb['c']<=qh[...,2])).mean(); r['below_h']=(teb['c']<qh[...,0]).mean(); r['above_h']=(teb['c']>qh[...,2]).mean()
        s=np.zeros((*qh.shape[:1],7,3)); s=(split(p['d'],'te') if p['d'] is not None else qh.reshape(-1,7,24,3).mean(2)); ee=(dn[...,None]-s); r['pin_d']=np.maximum(t*ee,(t-1)*ee).mean()
    res[n]={k:(float(v) if np.ndim(v)==0 else [float(q) for q in v]) for k,v in r.items()}; pervm[n]=np.array([np.abs(en)[tv==i].mean() for i in te]).tolist()
R['point']=res;R['pervm']=pervm
# ---- daily intervals (normalised units: multiples of trailing mean daily cost)
yc_=cab['d'];yt=teb['d']; IV={}
def daily(p): return p['c'].reshape(-1,7,24,3).mean(2)
B=P['LSTM + calendar + attention']; sm=daily(B); dh=B['d']; rng=np.random.default_rng(S)
def add(n,LU): IV[n]=LU
add('Sum of hourly P10/P90 (original)',(split(sm,'te')[...,0],split(sm,'te')[...,2]))
for n,ind in(('Independent-hours sampling',True),('Gaussian-copula paths',False)):
    l,h=copula(split(B['c'],'ca'),cab['c'],split(B['c'],'te'),rng,indep=ind); add(n,(l/24,h/24))
add('Direct daily quantile head',(split(dh,'te')[...,0],split(dh,'te')[...,2]))
md=split(sm,'ca')[...,1],split(sm,'te')[...,1]; add('Split conformal on daily P50',cqr(md[0],md[0],yc_,md[1],md[1],False))
add('CQR on summed quantiles',cqr(split(sm,'ca')[...,0],split(sm,'ca')[...,2],yc_,split(sm,'te')[...,0],split(sm,'te')[...,2],False))
add('CQR on daily head (symmetric)',cqr(split(dh,'ca')[...,0],split(dh,'ca')[...,2],yc_,split(dh,'te')[...,0],split(dh,'te')[...,2],False))
add('CQR on daily head (two-sided)',cqr(split(dh,'ca')[...,0],split(dh,'ca')[...,2],yc_,split(dh,'te')[...,0],split(dh,'te')[...,2],True))
O=P['LSTM, original']; so=daily(O); add('Original LSTM, summed',(split(so,'te')[...,0],split(so,'te')[...,2]))
g=P['Direct LightGBM (quantile)']; sg=daily(g); add('LightGBM, summed',(split(sg,'te')[...,0],split(sg,'te')[...,2])); add('LightGBM, CQR on sum',cqr(split(sg,'ca')[...,0],split(sg,'ca')[...,2],yc_,split(sg,'te')[...,0],split(sg,'te')[...,2],True))
kd=F['kind'][tv]; dow=((tem['o'][:,None]//24+np.arange(7))%7)>=5
R['iv']={n:{**met(yt,*lu),'byday':[met(yt[:,[j]],lu[0][:,[j]],lu[1][:,[j]])['cov'] for j in range(7)],'bykind':{k:met(yt[kd==k],lu[0][kd==k],lu[1][kd==k])['cov'] for k in np.unique(kd)},'weekend':float(((yt>=lu[0])&(yt<=lu[1]))[dow].mean()),'weekday':float(((yt>=lu[0])&(yt<=lu[1]))[~dow].mean()),'joint':float(((yt>=lu[0])&(yt<=lu[1])).all(1).mean()),'vmcov':[float(((yt>=lu[0])&(yt<=lu[1]))[tv==i].mean()) for i in te]} for n,lu in IV.items()}
# one random window per VM: the setting in which the finite-sample guarantee applies exactly
cv=[]
nv=len(ev)
for r in range(200):
    ic=np.arange(100)*nv+rng.integers(0,nv,100); it=np.arange(100)*nv+rng.integers(0,nv,100)
    l,h=cqr(split(dh,'ca')[ic][...,0],split(dh,'ca')[ic][...,2],yc_[ic],split(dh,'te')[it][...,0],split(dh,'te')[it][...,2],True); cv.append(met(yt[it],l,h)['cov'])
R['onewin']=float(np.mean(cv))
# weekly total and simultaneous 7-day band
wk=lambda a:a.mean(1,keepdims=True); W={}
W['Sum of 168 hourly quantiles']=met(wk(yt),wk(split(sm,'te')[...,0]),wk(split(sm,'te')[...,2]))
W['CQR on weekly sum']=met(wk(yt),*cqr(wk(split(sm,'ca')[...,0]),wk(split(sm,'ca')[...,2]),wk(yc_),wk(split(sm,'te')[...,0]),wk(split(sm,'te')[...,2]),True)); R['week']=W
hw=(split(dh,'ca')[...,2]-split(dh,'ca')[...,0])+1e-3; sc=np.maximum(split(dh,'ca')[...,0]-yc_,yc_-split(dh,'ca')[...,2])/hw; k=oq(sc.max(1),A); hT=(split(dh,'te')[...,2]-split(dh,'te')[...,0])+1e-3; l,h=split(dh,'te')[...,0]-k*hT,split(dh,'te')[...,2]+k*hT; R['simul']=dict(joint=float(((yt>=l)&(yt<=h)).all(1).mean()),width=float((h-l).mean()))
# calibration curve for summed hourly vs true: PIT-free reliability at daily level
R['ex']=None
# ---- drift: price rise of 25% from day 68 on test fleet, lead day 1, fleet-level ACI
D={}; Fd=dict(F); c2=F['cost'].copy(); c2[:,68*24:]*=1.0
cpu=F['util'][...,0].copy(); r2=np.random.default_rng(S+7); sh=np.exp(r2.normal(0,.30,(320,22))); cpu[:,68*24:]=np.clip(cpu[:,68*24:]*np.repeat(sh,24,1),.3,100)
U2=F['util'].copy();U2[...,0]=cpu; Fd['util']=U2; Fd['cost']=cost_fn(cpu,F['size'][:,None]).astype(np.float32)
db,dm=wins(te,ev,Fd); _,dd,_=pred(nets['LSTM + calendar + attention'],T(db)); days=ev//24
lo,hi=split(dh,'ca')[:,0,0],split(dh,'ca')[:,0,2]; s1,s2=lo-yc_[:,0],yc_[:,0]-hi
for nm,gam in(('static',0.),('ACI',.05)):
    a1=a2=.1; cc=[];ww=[]
    for i,dy in enumerate(days):
        m=dm['o']==ev[i]; f=lambda s,a: np.quantile(s,min(max(1-a,0),1)); l=dd[m][:,0,0]-f(s1,a1); h=dd[m][:,0,2]+f(s2,a2); yy=db['d'][m][:,0]; cc.append(float(((yy>=l)&(yy<=h)).mean())); ww.append(float((h-l).mean())); a1=np.clip(a1+gam*4*(.1-(yy<l).mean()),.001,.5); a2=np.clip(a2+gam*4*(.1-(yy>h).mean()),.001,.5)
    D[nm]=dict(cov=cc,width=ww)
D['days']=days.tolist(); R['drift']=D
# ---- permutation importance (daily median pinball)
net=nets['LSTM + calendar + attention']; tT2=T(teb); base=np.abs(pred(net,tT2)[1][...,1]-yt).mean(); G={'CPU history':[0],'Memory history':[1],'Disk history':[2],'Cost history':[3]}; imp={}
for n,co in G.items():
    pr=torch.from_numpy(rng.permutation(len(yt))); b=dict(tT2); b['x']=tT2['x'].clone(); b['x'][...,co]=tT2['x'][pr][...,co]; imp[n]=float(100*(np.abs(pred(net,b)[1][...,1]-yt).mean()/base-1))
b=dict(tT2); sft=lambda a:a[torch.from_numpy(rng.permutation(len(yt)))]; pr=torch.from_numpy(rng.permutation(len(yt))); b['x']=tT2['x'].clone(); b['x'][...,4:]=tT2['x'][pr][...,4:]; b['f']=tT2['f'][pr]; imp['Calendar (past and future)']=float(100*(np.abs(pred(net,b)[1][...,1]-yt).mean()/base-1)); R['imp']=imp
# ---- right-sizing with conformal risk control
cat=np.array([1,2,4,8,16,32]); wk4=np.isin(allm*0+np.concatenate([cam['o'],tem['o']]),ev[::7]); sv=F['size'][v]; n=len(cam['v'])
UT=B['u']; act=np.concatenate([cam['yu'],tem['yu']])[...,:2]/100; pastpk=allx['x'][:,:,:2].max(1).max(1); fp=np.maximum(UT[...,:2],0).max(1).max(1)
need=act.max(2)*sv[:,None]  # vCPU-equivalent demand per hour (4 GiB per vCPU shape)
def size(pk,lam): return cat[np.minimum(np.searchsorted(cat,np.minimum(pk*lam*sv,32)-1e-9),5)]
viol=lambda s:(need>.9*s[:,None]).mean(1)
lam=np.arange(.5,6.01,.05); isc=np.zeros(len(v),bool);isc[:n]=True
def ev_(s): m=wk4&~isc; return dict(save=float(100*(1-s[m].sum()/sv[m].sum())),viol=float(100*viol(s)[m].mean()),anyv=float(100*(viol(s)[m]>.01).mean()))
def crc(pk,eps):
    for la in lam:
        q=viol(size(pk,la)); m=wk4&isc; rk=np.array([q[m&(v==i)].mean() for i in ca]); 
        if (rk.sum()+1)/(len(ca)+1)<=eps: return la
    return lam[-1]
Z={'Keep current size':ev_(sv),'Past 72 h peak + 20%':ev_(size(pastpk,1.2)),'Forecast peak, no margin':ev_(size(fp,1.))}
for eps in(.02,.03,.05):
    for nm,pk in(('Past peak',pastpk),('Forecast peak',fp)): la=crc(pk,eps); Z[f'{nm} + CRC, eps={eps}']={**ev_(size(pk,la)),'lam':float(la)}
orc=cat[np.minimum(np.searchsorted(cat,need.max(1)/.9-1e-9),5)]; Z['Oracle']=ev_(orc); R['size']=Z
Z=[];
for la in np.arange(.8,3.01,.1): Z.append([float(la),*[ev_(size(pk,la))[k] for pk in(pastpk,fp) for k in('save','viol')]])
R['front']=Z
# ---- idle detection at day 60: is the VM abandoned?
def look(v,D): return F['util'][v][:,60*24-D*24:60*24]
lab=F['kind']=='abandoned'; act_cal=ca[~lab[ca]]
def idrep(fl): t=lab[te]; return dict(tpr=float(fl[t].mean()),fpr=float(fl[~t].mean()),flag=float(fl.mean()))
u3,u14=look(te,3),look(te,14); ID={}
ID['Any hour CPU<20%, mem<30% (original)']=idrep(((u3[...,0]<20)&(u3[...,1]<30)).any(1)); ID['All 72 h under 20%/30%']=idrep(((u3[...,0]<20)&(u3[...,1]<30)).all(1)); ID['Peak CPU<5%, 14 d (AWS-style, CPU only)']=idrep(u14[...,0].max(1)<5)
for D_ in(3,14):
    sc=lambda x: np.quantile(look(x,D_)[...,0],.99,axis=1); s0,s1=sc(act_cal),sc(te); p=(1+(s0[None]<=s1[:,None]).sum(1))/(len(s0)+1); ID[f'Conformal p-value<=0.05, {D_} d']=idrep(p<=.05)
R['idle']=ID
R['time']=time.time()-t0
json.dump(R,open(f'../out/syn{S}.json','w'))
if S==0:
    i=[j for j in range(len(tv)) if F['kind'][tv[j]] in('web',) and tem['o'][j]==ev[4]][:1]+[j for j in range(len(tv)) if F['kind'][tv[j]]=='batch' and tem['o'][j]==ev[4]][:1]
    q=split(B['c'],'te'); ivp=IV['CQR on daily head (two-sided)'];ivs=IV['Sum of hourly P10/P90 (original)']
    pickle.dump(dict(m=tem['m'][i],past=[F['cost'][tv[j],tem['o'][j]-72:tem['o'][j]] for j in i],y=tem['yc'][i],q=q[i],yd=yt[i],med=split(dh,'te')[i][...,1],cp=[z[i] for z in ivp],cs=[z[i] for z in ivs],med_s=split(sm,'te')[i][...,1]),open('../out/ex.pkl','wb'))
print('done',R['time'])
