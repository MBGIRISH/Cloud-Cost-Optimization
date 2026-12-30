"""Heterogeneous synthetic VM fleet. Every VM is an i.i.d. draw, so VMs are exchangeable."""
import numpy as np
DAYS=90; T=DAYS*24
PV=0.048   # USD per vCPU-hour, assumed on-demand rate
def cost_fn(cpu,size,mult=1.0):
    return mult*size*PV*(0.4+0.6*cpu/100)*(1+0.25*(cpu>80))
def make_vm(rng):
    h=np.arange(T)%24; d=(np.arange(T)//24)%7; we=(d>=5)
    kind=rng.choice(['web','db','batch','weekly','abandoned'],p=[.33,.25,.22,.08,.12])
    size=rng.choice([2,4,8,16],p=[.3,.35,.25,.1])
    scale=rng.uniform(.35,1.0)
    if kind=='web':
        c=rng.uniform(11,15); w=rng.uniform(3,5)
        cpu=rng.uniform(8,16)+rng.uniform(40,65)*np.exp(-.5*((h-c)/w)**2)*np.where(we,rng.uniform(.15,.5),1)
        mem=rng.uniform(25,40)+.45*cpu
    elif kind=='db':
        cpu=rng.uniform(35,60)+rng.uniform(4,14)*np.sin(2*np.pi*(h-9)/24); mem=rng.uniform(50,70)+.15*cpu
    elif kind=='batch':
        s=rng.integers(0,5); L=rng.integers(2,5)
        cpu=rng.uniform(5,12)+rng.uniform(55,80)*((h>=s)&(h<s+L)); mem=rng.uniform(15,28)+.5*cpu
    elif kind=='weekly':   # looks idle except for one job a week
        day=rng.integers(0,7); s=rng.integers(0,18); L=rng.integers(3,7)
        cpu=rng.uniform(2,6)+rng.uniform(50,80)*((d==day)&(h>=s)&(h<s+L)); mem=rng.uniform(12,24)+.4*cpu
    else:
        cpu=np.full(T,rng.uniform(1,5)); mem=np.full(T,rng.uniform(8,24)); scale=1
    cpu=cpu*scale*(1+rng.uniform(0,.3)*np.arange(T)/T)
    if kind!='abandoned':
        cpu=cpu*np.repeat(np.exp(rng.normal(0,rng.uniform(.03,.15),DAYS)),24)   # day-level shock
    phi=rng.uniform(.2,.9); e=np.zeros(T); z=rng.normal(size=T)
    for t in range(1,T): e[t]=phi*e[t-1]+np.sqrt(1-phi**2)*z[t]
    cpu=cpu*(1+rng.uniform(.05,.15)*e)
    if kind!='abandoned':
        sp=rng.random(T)<.004; cpu=cpu+sp*rng.uniform(20,45,T)
    else: cpu=cpu+(rng.random(T)<.004)*rng.uniform(1,8,T)
    cpu=np.clip(cpu,.3,100); mem=np.clip(mem*(1+.03*rng.normal(size=T)),2,100)
    disk=np.clip(rng.uniform(20,60)+rng.uniform(0,12)*np.arange(T)/T+rng.normal(0,.6,T),0,100)
    return kind,size,np.stack([cpu,mem,disk],1).astype(np.float32),cost_fn(cpu,size).astype(np.float32)
def fleet(seed,n):
    rng=np.random.default_rng(seed); r=[make_vm(rng) for _ in range(n)]
    return dict(kind=np.array([x[0] for x in r]),size=np.array([x[1] for x in r]),util=np.stack([x[2] for x in r]),cost=np.stack([x[3] for x in r]))
