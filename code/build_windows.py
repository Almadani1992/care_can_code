"""Compute vehicle-relative window features for every capture of every can-train-and-test vehicle.
Commissioning: first C_PROF s of the vehicle's first attack-free capture build the profile; the next
C_CAL s are kept for threshold calibration; the rest of that capture is test data."""
import sys, pickle, numpy as np, time
sys.path.insert(0,'code'); from ctt import *; from feat import *
C_PROF=float(sys.argv[1]) if len(sys.argv)>1 else 200.0; C_CAL=100.0
OUT=sys.argv[2] if len(sys.argv)>2 else 'work/win_ctt.pkl'
ENV=(sys.argv[3]!='noenv') if len(sys.argv)>3 else True
def atype(f):
    n=f.rsplit('-',1)[0]
    return 'normal' if n in ('attack-free','accessory') else n
R={}
for v in VEH:
    t=time.time(); fs=files(v); af=[f for f in fs if f.startswith('attack-free')][0]
    a=load(v,af); t0=a['ts'][0]
    com=a[a['ts']<t0+C_PROF]; P=Profile(com); P.fit_envelope(com) if ENV else None; caps=[]
    for f in fs:
        b=load(v,f)
        if f==af:
            cal=b[(b['ts']>=t0+C_PROF)&(b['ts']<t0+C_PROF+C_CAL)]; X,y,top,tw=window_features(cal,P)
            caps.append(dict(name=f+'#cal',type='calibration',X=X,y=y,top=top,tw=tw))
            b=b[b['ts']>=t0+C_PROF+C_CAL]
        X,y,top,tw=window_features(b,P)
        caps.append(dict(name=f,type=atype(f),X=X,y=y,top=top,tw=tw,att_ids=np.unique(b['id'][b['lab']==1])))
    R[v]=dict(profile=P,caps=caps,commissioning=af)
    print(v,len(caps),round(time.time()-t,1),flush=True)
pickle.dump(R,open(OUT,'wb'))
