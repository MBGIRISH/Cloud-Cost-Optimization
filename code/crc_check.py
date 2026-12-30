"""Does conformal risk control hold on average? Past-peak rule, many fresh fleets (no forecaster needed)."""
import sys,json,numpy as np
from gen import *
from multiprocessing import Pool
cat=np.array([1,2,4,8,16,32]); ev=np.arange(54*24,83*24+1,24)[::7]; lam=np.arange(.5,6.01,.05)
def one(seed):
    F=fleet(50000+seed,200); u=F['util'][...,:2]/100; sv=F['size'][:,None]
    pk=np.stack([u[:,o-72:o].max((1,2)) for o in ev],1); need=np.stack([u[:,o:o+168].max(2) for o in ev],1)*sv[...,None]
    def viol(la): s=cat[np.minimum(np.searchsorted(cat,np.minimum(pk*la*sv,32)-1e-9),5)]; return (need>.9*s[...,None]).mean(2).mean(1)
    L=np.stack([viol(l) for l in lam]); assert (np.diff(L,axis=0)<=1e-12).all()
    r=[]
    for eps in(.02,.03,.05): k=int(np.argmax((L[:,:100].sum(1)+1)/101<=eps)); r.append((L[k,100:].mean(),lam[k]))
    return r
if __name__=='__main__':
    with Pool(2) as p: r=np.array(p.map(one,range(300)))
    o={e:dict(mean=float(100*r[:,i,0].mean()),se=float(100*r[:,i,0].std(ddof=1)/300**.5),sd=float(100*r[:,i,0].std(ddof=1)),share_above=float((r[:,i,0]>float(e)).mean())) for i,e in enumerate(('0.02','0.03','0.05'))}
    print(json.dumps(o,indent=1)); json.dump(o,open('../out/crc_check.json','w'))
