"""Bitbrains GWA-T-12 fastStorage -> hourly and 5-minute arrays. Run from bb/ with CSVs in raw/2013-8/."""
import glob,os,numpy as np,pandas as pd
fs=[f for f in sorted(glob.glob('raw/2013-8/*.csv'))]; T0=1376314800; N5=8640   # first full 5-min grid point; 30 days
C=['t','cores','cap','mhz','cpu','memcap','mem','dr','dw','nr','nt']; out=[];why={'short':0,'no capacity':0,'size changed':0,'gaps':0,'never used':0}
for f in fs:
    d=pd.read_csv(f,sep=';',skipinitialspace=True,header=0,names=C); d=d.drop_duplicates('t').sort_values('t')
    if len(d)<100 or (d.t.max()-d.t.min())<29.8*86400: why['short']+=1; continue
    if (d.cap<=0).mean()>.01 or (d.memcap<=0).mean()>.01: why['no capacity']+=1; continue
    if d.cores.nunique()>1:   # memory allocation may drift (ballooning); core count may not
        why['size changed']+=1; continue
    k=((d.t-T0)//300).astype(int); g=d.assign(k=k)[(k>=0)&(k<N5)].groupby('k').mean().reindex(range(N5))
    if g.cpu.isna().mean()>.02 or g.cpu.isna().astype(int).groupby(g.cpu.notna().cumsum()).sum().max()>36: why['gaps']+=1; continue
    miss=g.cpu.isna().mean(); g=g.ffill().bfill()
    if g.cpu.max()<=0: why['never used']+=1; continue
    out.append((os.path.basename(f)[:-4],g.cores.iloc[0],g.memcap.median()/2**20,g.cpu.values,100*g.mem.values/g.memcap.values,(g.dr+g.dw+g.nr+g.nt).values,miss))
n=len(out); print(len(fs),'files ->',n,'kept',why); cpu5=np.stack([o[3] for o in out]).astype(np.float32); hr=lambda i:np.stack([o[i] for o in out]).reshape(n,720,12).mean(2).astype(np.float32)
z=dict(vm=np.array([o[0] for o in out]),cores=np.array([o[1] for o in out]),memgb=np.array([o[2] for o in out]),cpu5=cpu5,cpu=hr(3),mem=np.clip(hr(4),0,100),io=hr(5),miss=np.array([o[6] for o in out]))
np.savez_compressed('bb.npz',**z,why=str(why))
print('missing 5-min share',z['miss'].mean(),z['miss'].max()); print('cpu mean',z['cpu'].mean(),'mem mean',z['mem'].mean()); print('cores',np.unique(z['cores'],return_counts=True)); print('frac VM mean cpu <5',(z['cpu'].mean(1)<5).mean()); print('hourly cpu>100',(z['cpu']>100).mean())
