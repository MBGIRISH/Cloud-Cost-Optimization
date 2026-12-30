import json,glob,numpy as np
from scipy.stats import wilcoxon
def load(p): return [json.load(open(f)) for f in sorted(glob.glob(f'../out/bb_{p}*.json'))]
B,U=load('base'),load('use'); g=lambda S,f:(float(np.mean([f(s) for s in S],0)) if np.ndim(f(S[0]))==0 else np.mean([f(s) for s in S],0).tolist())
o={'n':B[0]['N'],'seeds':len(B),'useseeds':len(U)}
sd=lambda S,f:float(np.std([f(s) for s in S],ddof=1))
ms=['LSTM + calendar + attention','Direct LightGBM (72 h)','Direct LightGBM (168 h)']; ks=list(B[0]['iv'][ms[0]]); ks=[k for k in ks if k not in('hourly','weekcqr','hourlycal')]
for t,S in(('b',B),('u',U)):
    ks=[k for k in S[0]['iv'][ms[0]] if k not in('hourly','weekcqr','hourlycal') and all(k in s['iv'][ms[0]] for s in S)]
    o[t+'iv']={m:{k:{q:(g(S,lambda s:s['iv'][m][k][q]),sd(S,lambda s:s['iv'][m][k][q]) if q not in('g','day') else 0) for q in('cov','below','above','width','winkler','week','g')} for k in ks} for m in ms}
    o[t+'hourly']={m:g(S,lambda s:s['iv'][m]['hourly']) for m in ms}; o[t+'hourlycal']={m:g(S,lambda s:s['iv'][m].get('hourlycal',0)) for m in ms}; o[t+'cross']={m:{k:dict(cov=g(S,lambda s:s['cross'][m][k]['cov']),g=g(S,lambda s:s['cross'][m][k]['g']),sd=g(S,lambda s:s['cross'][m][k]['sd'])) for k in S[0]['cross'][m]} for m in ms}
    o[t+'pt']={n:{q:(g(S,lambda s:s['pt'][n][q]),sd(S,lambda s:s['pt'][n][q])) for q in('mae','wape','bias')} for n in S[0]['pt']}
pv={n:np.mean([s['pervm'][n] for s in B],0) for n in B[0]['pervm']}; r='Direct LightGBM (168 h)'; c=[(n,wilcoxon(pv[n],pv[r]).pvalue,float((pv[n]>pv[r]).mean())) for n in pv if n!=r]; c.sort(key=lambda x:x[1]); q=0; o['wil']={}
for i,(n,p,s) in enumerate(c): q=max(q,min(1,(len(c)-i)*p)); o['wil'][n]=(q,s)
o['size']={k:(g(B,lambda s:s['size'][k][:4 if 'CRC' in k else 3])) for k in B[0]['size']}; o['idle']=B[0]['idle']
json.dump(o,open('../out/bbsum.json','w'),indent=1)
if __name__=='__main__':
    for t in 'bu':
        print(t,{k:[round(x,4) for x in v['mae']+v['wape']] for k,v in o[t+'pt'].items()}); print(o[t+'hourly'])
        for m in ms:
            for k in ks: v=o[t+'iv'][m][k]; print(m[:24],'|',k,'| cov %.3f±%.3f width %.3f score %.3f±%.3f week %.3f'%(*v['cov'],v['width'][0],*v['winkler'],v['week'][0]),np.round(v['g'][0],2))
            print('   cross',o[t+'cross'][m])
    print(o['wil']); [print(k,np.round(v,2)) for k,v in o['size'].items()]; print(o['idle'])
