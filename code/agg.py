"""Aggregate all result files; write macros/tables for LaTeX and the figures."""
import json,glob,numpy as np,pickle,itertools
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7})
B,O,G,N='#1f5a99','#d1702a','#7a7a7a','#2b2b2b'
S=[json.load(open(f)) for f in sorted(glob.glob('../out/syn*.json'))]; ns=len(S); F='../paper/fig/'; TB='../paper/tab/'
import os; os.makedirs(F,exist_ok=True); os.makedirs(TB,exist_ok=True)
ms=lambda v,d=3,s=1:(f"{np.mean(v)*s:.{d}f}",f"{np.std(v,ddof=1)*s:.{d}f}")
pm=lambda v,d=3,s=1:("$%s\\pm%s$"%ms(v,d,s)).replace("$-0.00\\pm","$0.00\\pm")
out={}
# point table
rows=[('Last-day repeat','Last-day repeat'),('3-day profile','Three-day profile'),('Last-week repeat*','Last-week repeat$^{\\dagger}$'),('Direct ridge','Direct ridge'),('Recursive LightGBM','Recursive LightGBM'),('Direct LightGBM (quantile)','Direct LightGBM (quantile)'),('DLinear (quantile)','DLinear (quantile)'),('TCN','TCN'),('GRU','GRU'),('LSTM, original','LSTM, original design'),('LSTM + calendar + attention','LSTM + calendar + attention')]
t=[]
P=lambda n,k:[s['point'][n][k] for s in S]
def best(k,lo=True):
    v={n:np.mean(P(n,k)) for n,_ in rows if k in S[0]['point'][n]}; return (min if lo else max)(v,key=v.get)
b={k:best(k,k not in('r2n','cpu_r2','mem_r2')) for k in('mae','rmse','wmape','r2n','pin_h')}
for n,l in rows:
    c=[l]
    for k,d in(('mae',3),('rmse',3),('wmape',2),('r2n',2),('cpu_mae',2),('mem_mae',2),('disk_mae',2)):
        if n.startswith('DLinear') and k in('cpu_mae','mem_mae','disk_mae'): c.append('--'); continue
        x=pm(P(n,k),d) if k in('mae','wmape','rmse','r2n') else f"{np.mean(P(n,k)):.{d}f}"
        c.append('{\\boldmath%s}'%x if b.get(k)==n else x)
    c.append(('\\textbf{%.4f}' if b['pin_h']==n else '%.4f')%np.mean(P(n,'pin_h')) if 'pin_h' in S[0]['point'][n] else '--')
    t.append(' & '.join(c)+' \\\\')
open(TB+'point.tex','w').write('\n'.join(t))
# paired tests: per-VM MAE
ref='LSTM + calendar + attention'; pv={}
for n,_ in rows:
    if n==ref: continue
    a=np.concatenate([s['pervm'][n] for s in S]); r=np.concatenate([s['pervm'][ref] for s in S]); pv[n]=(wilcoxon(a,r).pvalue,np.median(a-r),(a>r).mean())
o=sorted(pv,key=lambda k:pv[k][0]); m=len(o); adj={};c=0
for i,k in enumerate(o): c=max(c,min(1,(m-i)*pv[k][0])); adj[k]=c
out['wilcoxon']={k:dict(p_holm=adj[k],share_vm_ref_better=float(pv[k][2]),med=float(pv[k][1])) for k in pv}
# interval table
iv=[('Sum of hourly P10/P90 (original)','Sum of hourly P10/P90 (original)'),('Independent-hours sampling','Sampling, independent hours'),('Gaussian-copula paths','Sampling, Gaussian copula'),('Direct daily quantile head','Daily quantile head, uncalibrated'),('Split conformal on daily P50','Split conformal on daily P50'),('CQR on summed quantiles','CQR on summed quantiles'),('CQR on daily head (symmetric)','CQR on daily head, one-score'),('CQR on daily head (two-sided)','CQR on daily head, two-sided')]
t=[]
I=lambda n,k:[s['iv'][n][k] for s in S]
for n,l in iv: t.append(f"{l} & {pm(I(n,'cov'),1,100)} & {np.mean(I(n,'below'))*100:.1f} & {np.mean(I(n,'above'))*100:.1f} & {pm(I(n,'width'),3)} & {pm(I(n,'winkler'),3)} \\\\")
open(TB+'iv.tex','w').write('\n'.join(t))
for n in S[0]['iv']: out['iv|'+n]={k:[float(np.mean(I(n,k))),float(np.std(I(n,k),ddof=1))] for k in('cov','below','above','width','winkler','weekend','weekday','joint')}
kinds=['web','db','batch','weekly','abandoned']; out['bykind']={n:{k:float(np.mean([s['iv'][n]['bykind'][k] for s in S])) for k in kinds} for n,_ in iv}; out['byday']={n:np.mean([s['iv'][n]['byday'] for s in S],0).tolist() for n,_ in iv}
out['onewin']=ms([s['onewin'] for s in S],4); out['week']={n:{k:ms([s['week'][n][k] for s in S],4) for k in('cov','width','winkler')} for n in S[0]['week']}; out['simul']={k:ms([s['simul'][k] for s in S],4) for k in('joint','width')}
# ablation
ab=[('LSTM + calendar + attention','Full model'),('LSTM + calendar queries','without attention'),('LSTM, original','without calendar decoder and attention'),('abl: no calendar','without any calendar input'),('abl: cost-only (single task)','cost only (single task)'),('abl: no daily head','without daily head')]
t=[]
for n,l in ab: t.append(f"{l} & {pm(P(n,'mae'),3)} & {pm(P(n,'r2n'),2)} & {pm(P(n,'pin_h'),2,100)} & {pm(P(n,'pin_d'),2,100)} \\\\")
open(TB+'abl.tex','w').write('\n'.join(t))
# sizing
sz=[('Keep current size','Keep current size'),('Past 72 h peak + 20%','Past 72 h peak + 20\\%'),('Forecast peak, no margin','Forecast peak, no margin'),('Past peak + CRC, eps=0.02','Past peak + CRC, $\\epsilon=2\\%$'),('Forecast peak + CRC, eps=0.02','Forecast peak + CRC, $\\epsilon=2\\%$'),('Past peak + CRC, eps=0.03','Past peak + CRC, $\\epsilon=3\\%$'),('Forecast peak + CRC, eps=0.03','Forecast peak + CRC, $\\epsilon=3\\%$'),('Past peak + CRC, eps=0.05','Past peak + CRC, $\\epsilon=5\\%$'),('Forecast peak + CRC, eps=0.05','Forecast peak + CRC, $\\epsilon=5\\%$'),('Oracle','Oracle (knows the week)')]
t=[]
for n,l in sz: z=lambda k:[s['size'][n][k] for s in S]; t.append(f"{l} & {pm(z('save'),1)} & {pm(z('viol'),2)} & {np.mean(z('anyv')):.1f} \\\\"); out['size|'+n]={k:[float(np.mean(z(k))),float(np.std(z(k),ddof=1))] for k in('save','viol','anyv')}
open(TB+'size.tex','w').write('\n'.join(t))
t=[]
nm={'Any hour CPU<20%, mem<30% (original)':'Any hour CPU$<$20\\%, mem.$<$30\\% (original)','All 72 h under 20%/30%':'All 72 h below 20\\%/30\\%','Peak CPU<5%, 14 d (AWS-style, CPU only)':'Peak CPU$<$5\\% over 14 d (AWS-style)','Conformal p-value<=0.05, 3 d':'Conformal $p\\leq0.05$, 3 d look-back','Conformal p-value<=0.05, 14 d':'Conformal $p\\leq0.05$, 14 d look-back'}
for n in S[0]['idle']: z=lambda k:[s['idle'][n][k] for s in S]; t.append(f"{nm[n]} & {pm(z('tpr'),1,100)} & {pm(z('fpr'),1,100)} \\\\"); out['idle|'+n]={k:[float(np.mean(z(k))),float(np.std(z(k),ddof=1))] for k in('tpr','fpr')}
open(TB+'idle.tex','w').write('\n'.join(t))
out['imp']={k:ms([s['imp'][k] for s in S],1) for k in S[0]['imp']}
dr={k:np.mean([s['drift'][k]['cov'] for s in S],0) for k in('static','ACI')}; dd=np.array(S[0]['drift']['days']); out['drift']={k:dict(before=float(v[dd<68].mean()),after=float(v[dd>=68].mean()),last10=float(v[dd>=74].mean())) for k,v in dr.items()}; out['driftw']={k:float(np.mean([s['drift'][k]['width'] for s in S],0)[dd>=74].mean()) for k in('static','ACI')}
# azure
az={}
for mode in('time','func','app'):
    try: A=json.load(open(f'../out/az_{mode}.json'))
    except Exception: continue
    az[mode]=A; r={'runs':len(A),'n':np.mean([a['n'] for a in A],0).tolist()}
    for q in A[0]['iv']:
        for k in A[0]['iv'][q]:
            r[q+'|'+k]={kk:[float(np.mean([a['iv'][q][k][kk] for a in A])),float(np.std([a['iv'][q][k][kk] for a in A],ddof=1))] for kk in A[0]['iv'][q][k]}
    r['pt']={k:{kk:float(np.mean([a['pt'][k][kk] for a in A])) for kk in('mae','med','bias')} for k in A[0]['pt']}
    out['az_'+mode]=r
meth=[('Sum of hourly P10/P90','Sum of hourly P10/P90 (original)'),('Gaussian-copula paths','Sampling, Gaussian copula'),('Direct daily quantile head','Daily quantile head, uncalibrated'),('CQR on summed quantiles','CQR on summed quantiles'),('CQR on daily head','CQR on daily head')]
if len(az)==3:
    t=[]
    for q,l in(('LSTM + calendar + attention','LSTM + calendar + attention'),('Direct LightGBM (quantile)','Direct LightGBM')):
        t.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{l}}}}}\\\\")
        for k,lb in meth:
            v=lambda m,kk,s=1,d=1:pm([a['iv'][q][k][kk] for a in az[m]],d,s); t.append(f"\\quad {lb} & {v('time','cov',100)} & {v('time','logw',1,2)} & {v('time','wl',1,2)} & {v('func','cov',100)} & {v('app','cov',100)} \\\\")
    open(TB+'az.tex','w').write('\n'.join(t))
json.dump(out,open('../out/summary.json','w'),indent=1)
# ---- figures
fig,ax=plt.subplots(1,2,figsize=(7.16,2.05),gridspec_kw=dict(wspace=.28)); show=[('Sum of hourly P10/P90 (original)','Sum of hourly quantiles',O),('Gaussian-copula paths','Gaussian copula',G),('Direct daily quantile head','Daily head, uncalibrated','#9bb7d4'),('CQR on daily head (two-sided)','CQR on daily head',B)]
for i,(n,l,c) in enumerate(show): ax[0].bar(np.arange(5)+(i-1.5)*.2,[100*out['bykind'][n][k] for k in kinds],.19,color=c,label=l)
ax[0].axhline(80,color=N,lw=.8,ls='--'); ax[0].set_xticks(range(5),['Web','Database','Batch','Weekly','Abandoned']); ax[0].set_ylabel('Daily coverage (%)'); ax[0].set_ylim(0,128); ax[0].set_yticks([0,20,40,60,80,100]); ax[0].legend(ncol=2,loc='upper left',borderaxespad=0); ax[0].set_title('(a) Simulated fleet, by workload type',fontsize=8)
if len(az)==3:
    for i,(k,l,c) in enumerate([('Sum of hourly P10/P90','',O),('Gaussian-copula paths','',G),('Direct daily quantile head','','#9bb7d4'),('CQR on daily head','',B)]):
        for j,q in enumerate(('LSTM + calendar + attention','Direct LightGBM (quantile)')):
            v=[100*a['iv'][q][k]['cov'] for a in az['time']]; ax[1].bar(j+(i-1.5)*.2,np.mean(v),.19,color=c,yerr=np.std(v,ddof=1),error_kw=dict(lw=.7,capsize=1.5))
    ax[1].axhline(80,color=N,lw=.8,ls='--');  ax[1].set_xticks([0,1],['LSTM + calendar + attention','Direct LightGBM']); ax[1].set_ylim(0,128); ax[1].set_yticks([0,20,40,60,80,100]); ax[1].set_ylabel('Daily coverage (%)'); ax[1].set_title('(b) Azure Functions trace, time-ordered',fontsize=8)
fig.savefig(F+'cov.pdf',bbox_inches='tight'); plt.close()
e=pickle.load(open('../out/ex.pkl','rb')); fig,ax=plt.subplots(2,2,figsize=(7.16,2.9),gridspec_kw=dict(width_ratios=[2,1],hspace=.55,wspace=.17))
for i,t in enumerate(('Web','Batch')):
    a=ax[i,0]; h=np.arange(168); a.plot(np.arange(-72,0),e['past'][i],color=G,lw=.8); q=e['q'][i]*e['m'][i]; a.fill_between(h,q[:,0],q[:,2],color=B,alpha=.22,lw=0,label='Hourly P10–P90'); a.plot(h,q[:,1],color=B,lw=.9,label='Hourly P50'); a.plot(h,e['y'][i],color=N,lw=.6,label='Actual'); a.axvline(0,color=N,lw=.6,ls=':'); a.set_title(f'{t} VM: hourly cost',fontsize=8); a.set_ylabel('USD/h'); a.set_xlim(-72,168); a.set_xticks(range(-72,169,24))
    d=np.arange(1,8); a=ax[i,1]; k=24*e['m'][i]
    a.vlines(d-.17,e['cs'][0][i]*k,e['cs'][1][i]*k,color=O,lw=3.2,label='Summed quantiles'); a.vlines(d+.17,e['cp'][0][i]*k,e['cp'][1][i]*k,color=B,lw=3.2,label='CQR on daily head'); a.plot(d,e['yd'][i]*k,'o',ms=2.8,color=N,label='Actual'); a.set_title(f'{t} VM: daily cost',fontsize=8); a.set_ylabel('USD/day'); a.set_xticks(d)
ax[1,0].set_xlabel('Hours from forecast origin'); ax[1,1].set_xlabel('Forecast day'); h1=ax[0,0].get_legend_handles_labels(); h2=ax[0,1].get_legend_handles_labels()
fig.legend(h1[0]+h2[0][:2],h1[1]+h2[1][:2],loc='lower center',ncol=5,bbox_to_anchor=(.5,-.09)); fig.savefig(F+'ex.pdf',bbox_inches='tight'); plt.close()
fig,ax=plt.subplots(figsize=(3.45,1.75)); ax.axvspan(68,83.5,color='#f1f1f1',lw=0); ax.plot(dd,100*dr['static'],color=O,lw=1.2,label='Static calibration'); ax.plot(dd,100*dr['ACI'],color=B,lw=1.2,label='Adaptive (ACI)'); ax.axhline(80,color=N,lw=.7,ls='--'); ax.text(68.3,97,'load volatility rises',fontsize=7); ax.set_ylim(20,103); ax.set_xlim(54,83.5); ax.set_xlabel('Day'); ax.set_ylabel('Day-1 coverage (%)'); ax.legend(loc='lower left'); fig.savefig(F+'drift.pdf',bbox_inches='tight'); plt.close()
fr=np.mean([s['front'] for s in S],0); k=(fr[:,0]<1.45); fig,ax=plt.subplots(figsize=(3.45,1.9))
for a,b_,c,l,mk in((2,1,O,'Past 72 h peak','s'),(4,3,B,'Forecast peak','o')): ax.plot(np.maximum(fr[k,a],.05),fr[k,b_],'-'+mk,ms=3,lw=1,color=c,label=l)
for la in(.9,1.,1.1,1.2): 
    i=int(np.argmin(abs(fr[:,0]-la))); ax.annotate(f'λ={la:.1f}',(fr[i,4],fr[i,3]),textcoords='offset points',xytext=(3,-9),fontsize=6.5,color=B)
ax.set_xscale('log'); ax.set_xticks([.1,.3,1,3,10],['0.1','0.3','1','3','10']); ax.axhline(0,color=G,lw=.5); ax.set_xlabel('Hours above 90% of capacity (%, log scale)'); ax.set_ylabel('Cost saving (%)'); ax.legend(loc='upper left'); fig.savefig(F+'front.pdf',bbox_inches='tight'); plt.close()
fig,ax=plt.subplots(figsize=(3.45,1.7)); d=np.arange(1,8)
for n,l,c,ls in(('Recursive LightGBM','Recursive LightGBM',O,'-'),('LSTM, original','LSTM, original design',G,'-'),('LSTM + calendar + attention','LSTM + calendar + attention',B,'-'),('Direct LightGBM (quantile)','Direct LightGBM',N,'--')): ax.plot(d,np.mean([s['point'][n]['day'] for s in S],0),ls,marker='o',ms=2.5,lw=1.1,color=c,label=l)
ax.set_ylim(0,None); ax.set_xlabel('Forecast day'); ax.set_ylabel('Daily cost MAPE (%)'); ax.legend(ncol=1,loc='lower right'); fig.savefig(F+'lead.pdf',bbox_inches='tight'); plt.close()
print(ns,json.dumps(out,indent=0)[:200])
# ---- real servers (Bitbrains): tables and figures
import bbagg; R=json.load(open('../out/bbsum.json')); BB=bbagg.B
M=[('LSTM + calendar + attention','LSTM + calendar + attention, 72 h input'),('Direct LightGBM (72 h)','Direct LightGBM, 72 h input'),('Direct LightGBM (168 h)','Direct LightGBM, 168 h input')]
kk=[('Sum of hourly P10/P90','Sum of hourly P10/P90 (original)'),('Gaussian-copula paths','Sampling, Gaussian copula'),('Direct daily quantile head','Daily quantile head, uncalibrated'),('CQR on summed quantiles','CQR on summed quantiles'),('CQR on daily head','CQR on daily head'),('CQR on daily head, by group','CQR on daily head, by volatility group')]
t=[]
for m,l in M:
    t.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{l}}}}}\\\\")
    for k,lb in kk:
        v=[s['iv'][m][k] for s in BB]; f=lambda q:[x[q] for x in v]; gr=np.mean(f('g'),0)*100; cv=np.array(f('cov'))*100
        t.append(f"\\quad {lb} & {pm(cv,1)} & {cv.min():.1f}--{cv.max():.1f} & {gr[0]:.0f} / {gr[1]:.0f} / {gr[2]:.0f} & {np.mean(f('width')):.3f} & {pm(f('winkler'),3)} & {100*np.mean([s['iv'][m][k]['cov'] for s in bbagg.U]):.1f} \\\\".replace('\\multicolumn{8}','\\multicolumn{7}'))
open(TB+'bb.tex','w').write('\n'.join(t).replace('multicolumn{8}','multicolumn{7}'))
t=[]; 
for n,l in (('Keep current size','Keep current size'),('Past 72 h peak + 20%','Past 72 h peak + 20\\%'),('14-day P99.5 + 20% (AWS-style)','14-day P99.5 + 20\\% (AWS-style)'),('Forecast peak, no margin','Forecast peak, no margin'),('Past 72 h peak + CRC 0.01','Past peak + CRC, $\\epsilon=1\\%$'),('Forecast peak + CRC 0.01','Forecast peak + CRC, $\\epsilon=1\\%$'),('Past 72 h peak + CRC 0.02','Past peak + CRC, $\\epsilon=2\\%$'),('Forecast peak + CRC 0.02','Forecast peak + CRC, $\\epsilon=2\\%$'),('Oracle','Oracle (knows the week)')): z=R['size'][n]; t.append(f"{l} & {z[0]:.1f} & {z[1]:.2f} & {z[2]:.1f} \\\\")
open(TB+'bbsize.tex','w').write('\n'.join(t))
t=[]
for n,l in (('orig','Any hour CPU$<$20\\%, mem.$<$30\\% (original)'),('all72','All 72 h below 20\\%/30\\%'),('aws','Peak CPU$<$5\\% over 14 d (AWS-style)'),('conf','Conformal $p\\leq0.05$, 14 d look-back')): z=R['idle'][n]; t.append(f"{l} & {z['flag']:.1f} & {z['fa']:.1f} & {z['wake']:.1f} \\\\")
open(TB+'bbidle.tex','w').write('\n'.join(t))
fig,ax=plt.subplots(1,3,figsize=(7.16,2.1),gridspec_kw=dict(wspace=.3,width_ratios=[1.15,1.25,.95])); C=[O,G,'#9bb7d4',B]
for i,(n,l,c) in enumerate(show): ax[0].bar(np.arange(5)+(i-1.5)*.2,[100*out['bykind'][n][k] for k in kinds],.19,color=c,label=l.replace(' (ours)',''))
ax[0].set_xticks(range(5),['Web','DB','Batch','Weekly','Aband.'],fontsize=7); ax[0].set_title('(a) Simulated, by type',fontsize=8)
S4=['Sum of hourly P10/P90','Gaussian-copula paths','Direct daily quantile head','CQR on daily head']
for j,(m,_) in enumerate(M):
    for i,k in enumerate(S4):
        v=[100*s['iv'][m][k]['cov'] for s in BB]; x=j+(i-1.5)*.2; ax[1].bar(x,np.mean(v),.19,color=C[i]); ax[1].plot([x]*len(v),v,'o',ms=1.8,color=N,mew=0)
ax[1].set_xticks(range(3),['LSTM','LightGBM\n72 h','LightGBM\n168 h']); ax[1].set_title('(b) Real servers (Bitbrains)',fontsize=8)
for j,q in enumerate(('LSTM + calendar + attention','Direct LightGBM (quantile)')):
    for i,k in enumerate(S4): v=[100*a['iv'][q][k]['cov'] for a in az['time']]; x=j+(i-1.5)*.2; ax[2].bar(x,np.mean(v),.19,color=C[i]); ax[2].plot([x]*len(v),v,'o',ms=1.8,color=N,mew=0)
ax[2].set_xticks([0,1],['LSTM','LightGBM']); ax[2].set_title('(c) Azure Functions',fontsize=8)
for a in ax: a.axhline(80,color=N,lw=.8,ls='--'); a.set_ylim(0,102)
ax[0].set_ylabel('Daily coverage (%)'); fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.5,-.17)); fig.savefig(F+'cov.pdf',bbox_inches='tight'); plt.close()
fig,ax=plt.subplots(figsize=(3.45,1.75))
for i,(k,l,c) in enumerate((('CQR on daily head','One calibration for all','#9bb7d4'),('CQR on daily head, by group','Calibrated by group',B))): ax.bar(np.arange(3)+(i-.5)*.34,[100*x for x in R['bcross'][M[2][0]][k]['g']],.32,color=c,label=l)
ax.axhline(80,color=N,lw=.8,ls='--'); ax.set_xticks(range(3),['Steady','Medium','Volatile']); ax.set_ylabel('Daily coverage (%)'); ax.set_ylim(0,118); ax.set_yticks([0,20,40,60,80,100]); ax.legend(ncol=2,loc='upper left',borderaxespad=0); fig.savefig(F+'group.pdf',bbox_inches='tight'); plt.close()
