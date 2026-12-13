"""compute baseline representations aligned with the window grid of win_all_S60.pkl"""
import sys, pickle, numpy as np, time
sys.path.insert(0,'code'); import build_all_loaders as L; from raw_feats import *; from feat import W
PK=sys.argv[1] if len(sys.argv)>1 else 'work/win_all_S60.pkl'
R=pickle.load(open(PK,'rb')); out={}
rng=np.random.default_rng(0)
for v in R:
    t=time.time(); S=R[v]['S']; com=R[v]['commissioning']; caps={c['name']:c for c in R[v]['caps'] if c['type']!='calibration'}
    out[v]={}
    for n,ty,ld in L.SPEC[v]():
        if n not in caps: continue
        a=ld()
        if n in com: a=a[a['ts']>=a['ts'][0]+S]
        t0=a['ts'][0]; nw=len(caps[n]['y'])
        F=frame_feats(a); w=((a['ts']-t0)//W).astype(np.int64)
        A=abs_window_feats(a,t0)
        assert len(A)==nw, (v,n,len(A),nw)
        # training subsample of frames: all attack frames + 3% of normal frames (max 2e5 attack frames)
        att=np.where(a['lab']==1)[0]; nor=np.where(a['lab']==0)[0]
        if len(att)>200000: att=rng.choice(att,200000,replace=False)
        sel=np.r_[att,rng.choice(nor,int(len(nor)*0.03),replace=False)]
        out[v][n]=dict(A=A,frames_train=(F[sel],a['lab'][sel]))
    print(v,round(time.time()-t),flush=True)
    pickle.dump(out[v],open(f'work/raw_{v}.pkl','wb'),protocol=4); out[v]=None
