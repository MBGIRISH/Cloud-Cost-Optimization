import numpy as np,torch,torch.nn as nn,copy
TAU=torch.tensor([.1,.5,.9])
def calfeat(t):
    h=t%24; d=(t//24)%7
    return np.stack([np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.sin(2*np.pi*d/7),np.cos(2*np.pi*d/7),(d>=5)*1.],-1).astype(np.float32)
def pin(y,q): e=y[...,None]-q; return torch.maximum(TAU*e,(TAU-1)*e).mean()
class TCNBlock(nn.Module):
    def __init__(s,i,o,d): super().__init__(); s.p=2*d; s.c=nn.Conv1d(i,o,3,dilation=d); s.r=nn.Conv1d(i,o,1)
    def forward(s,x): return torch.relu(s.c(nn.functional.pad(x,(s.p,0))))+s.r(x)
class Net(nn.Module):
    """enc: lstm|gru|tcn|dlinear ; dec: dense (last state -> all hours) | query (calendar queries) ; att: attention"""
    def __init__(s,nf,H,enc='lstm',dec='query',att=True,h=64,L=72):
        super().__init__(); s.H,s.D,s.enc,s.dec,s.att=H,H//24,enc,dec,att
        if enc=='lstm': s.e=nn.LSTM(nf,h,2,batch_first=True)
        elif enc=='gru': s.e=nn.GRU(nf,h,2,batch_first=True)
        elif enc=='tcn': s.e=nn.Sequential(*[TCNBlock(nf if i==0 else h,h,2**i) for i in range(5)])
        elif enc=='dlinear': s.e=nn.Linear(nf*L*1,h) ; s.lin=nn.ModuleList([nn.Linear(L,H*6+s.D*3) for _ in range(2)])
        if enc=='dlinear': return
        if dec=='dense':
            s.c=nn.Sequential(nn.Linear(h,128),nn.ReLU(),nn.Linear(128,H*3)); s.u=nn.Sequential(nn.Linear(h,128),nn.ReLU(),nn.Linear(128,H*3)); s.dd=nn.Sequential(nn.Linear(h,128),nn.ReLU(),nn.Linear(128,s.D*3))
        else:
            s.q=nn.Sequential(nn.Linear(6,h),nn.ReLU(),nn.Linear(h,h))
            if att: s.k=nn.Linear(h,32,bias=False); s.qk=nn.Linear(h,32,bias=False)
            s.t=nn.Sequential(nn.Linear(h*(3 if att else 2),96),nn.ReLU()); s.c=nn.Linear(96,3); s.u=nn.Linear(96,3); s.dd=nn.Sequential(nn.Linear(96,64),nn.ReLU(),nn.Linear(64,3))
    def forward(s,x,fc):
        B=len(x)
        if s.enc=='dlinear':   # trend/remainder linear maps on the cost channel
            y=x[...,3]; tr=nn.functional.avg_pool1d(nn.functional.pad(y[:,None],(12,12),mode='replicate'),25,1)[:,0]
            o=s.lin[0](tr)+s.lin[1](y-tr); H=s.H
            return o[:,:3*H].view(B,H,3),o[:,6*H:].view(B,s.D,3),o[:,3*H:6*H].view(B,H,3)
        if s.enc=='tcn': z=s.e(x.transpose(1,2)).transpose(1,2)
        else: z=s.e(x)[0]
        l=z[:,-1]
        if s.dec=='dense': return s.c(l).view(B,s.H,3),s.dd(l).view(B,s.D,3),s.u(l).view(B,s.H,3)
        q=s.q(torch.cat([fc,torch.linspace(0,1,s.H)[None,:,None].expand(B,-1,1)],-1)); p=[q,l[:,None].expand(-1,s.H,-1)]
        if s.att: p.append(torch.softmax(s.qk(q)@s.k(z).transpose(1,2)/32**.5,-1)@z)
        k=s.t(torch.cat(p,-1))
        return s.c(k),s.dd(k.view(B,s.D,24,-1).mean(2)),s.u(k)
def fit(net,tr,va,ep=30,bs=128,lr=3e-3,pat=6,wu=1.,wd=1.,wc=1.,seed=0,stepcap=50):
    torch.manual_seed(seed); g=np.random.default_rng(seed)
    opt=torch.optim.Adam(net.parameters(),lr); best=(1e9,None); bad=0
    def loss(b):
        c,d,u=net(b['x'],b['f']); return wc*pin(b['c'],c)+wd*pin(b['d'],d)+wu*((u-b['u'])**2).mean()
    n=len(tr['x'])
    for e in range(ep):
        net.train(); p=g.permutation(n)[:stepcap*bs]
        for i in range(0,len(p),bs):
            j=p[i:i+bs]; l=loss({k:v[j] for k,v in tr.items()}); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        net.eval()
        with torch.no_grad(): v=np.mean([float(loss({k:v[i:i+1024] for k,v in va.items()})) for i in range(0,len(va['x']),1024)])
        if v<best[0]-1e-5: best=(v,copy.deepcopy(net.state_dict())); bad=0
        else:
            bad+=1
            if bad>=pat: break
    net.load_state_dict(best[1]); return net,e+1
def pred(net,b):
    net.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(b['x']),1024): o.append([z.numpy() for z in net(b['x'][i:i+1024],b['f'][i:i+1024])])
    c,d,u=[np.concatenate(z) for z in zip(*o)]
    return np.sort(c,-1),np.sort(d,-1),u
