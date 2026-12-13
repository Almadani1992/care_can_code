"""ROAD: frame labels from capture metadata (injected ID within the injection interval; any ID for fuzzing)."""
import sys, json, pickle, numpy as np, glob, os, time
sys.path.insert(0,'code'); from ctt import DT; from feat import *
C_PROF=float(sys.argv[1]) if len(sys.argv)>1 else 200.0; C_CAL=100.0
OUT=sys.argv[2] if len(sys.argv)>2 else 'work/win_road.pkl'
B='bin_road'; meta=json.load(open(f'{B}/meta.json'))
def load(n):
    a=np.fromfile(f'{B}/{n}.bin',DT); m=meta[n]; iv=m.get('injection_interval')
    if iv:
        t=a['ts']-a['ts'][0]; inwin=(t>=iv[0])&(t<=iv[1])
        aid=m.get('injection_id')
        a['lab']=(inwin&(a['id']==int(aid,16))) if (aid and aid!='XXX') else inwin
    return a
def atype(n):
    if n.startswith('ambient'): return 'normal'
    for k in ['correlated_signal','max_speedometer','max_engine_coolant_temp','reverse_light_on','reverse_light_off','fuzzing']:
        if n.startswith(k): return k+('_masq' if n.endswith('masquerade') else '')
names=sorted(n for n in meta if not n.startswith('accelerator'))
af='ambient_dyno_drive_basic_long'; a=load(af); t0=a['ts'][0]
com=a[a['ts']<t0+C_PROF]; P=Profile(com); P.fit_envelope(com); caps=[]
for n in names:
    b=load(n)
    if n==af:
        cal=b[(b['ts']>=t0+C_PROF)&(b['ts']<t0+C_PROF+C_CAL)]; X,y,top,tw=window_features(cal,P)
        caps.append(dict(name=n+'#cal',type='calibration',X=X,y=y,top=top,tw=tw)); b=b[b['ts']>=t0+C_PROF+C_CAL]
    X,y,top,tw=window_features(b,P)
    caps.append(dict(name=n,type=atype(n),X=X,y=y,top=top,tw=tw,att_ids=np.unique(b['id'][b['lab']==1])))
    print(n,len(b),round(b['ts'][-1]-b['ts'][0]),int(y.sum()),flush=True)
pickle.dump({'ROAD':dict(profile=P,caps=caps,commissioning=af)},open(OUT,'wb'))
