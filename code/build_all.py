"""Window features for every capture of ctt (4 vehicles) and ROAD.
Commissioning = the first S seconds of each attack-free capture of the vehicle (profile from the first 2/3, calibration
windows from the last 1/3); the remainder of these captures is test data."""
import sys, json, pickle, numpy as np, time
sys.path.insert(0,'code'); import ctt; from feat import *
S=float(sys.argv[1]) if len(sys.argv)>1 else 60.0
OUT=sys.argv[2] if len(sys.argv)>2 else f'work/win_all_S{int(S)}.pkl'
NCOM=int(sys.argv[3]) if len(sys.argv)>3 else 99           # max number of commissioning captures
ENV=(sys.argv[4]!='noenv') if len(sys.argv)>4 else True
B='bin_road'; meta=json.load(open(f'{B}/meta.json'))
def road_load(n):
    a=np.fromfile(f'{B}/{n}.bin',ctt.DT); m=meta[n]; iv=m.get('injection_interval')
    if iv:
        t=a['ts']-a['ts'][0]; inwin=(t>=iv[0])&(t<=iv[1]); aid=m.get('injection_id')
        a['lab']=(inwin&(a['id']==int(aid,16))) if (aid and aid!='XXX') else inwin
    return a
def road_type(n):
    if n.startswith('ambient'): return 'normal'
    for k in ['correlated_signal','max_speedometer','max_engine_coolant_temp','reverse_light_on','reverse_light_off','fuzzing']:
        if n.startswith(k): return k+('_masq' if n.endswith('masquerade') else '')
def ctt_type(f):
    n=f.rsplit('-',1)[0]; return 'normal' if n in ('attack-free','accessory') else n
SPEC={v:(lambda v=v:[(f,ctt_type(f),lambda f=f,v=v:ctt.load(v,f)) for f in ctt.files(v)]) for v in ctt.VEH}
SPEC['ROAD']=lambda:[(n,road_type(n),lambda n=n:road_load(n)) for n in sorted(meta) if not n.startswith('accelerator')]
ROAD_COM=['ambient_dyno_drive_basic_long','ambient_dyno_idle_radio_infotainment','ambient_highway_street_driving_long','ambient_dyno_drive_extended_long']
R={}
for v,spec in SPEC.items():
    t=time.time(); L=spec()
    com_names=[n for n,ty,_ in L if (n in ROAD_COM if v=='ROAD' else ty=='normal')][:NCOM]
    prof=[];cal=[];data={}
    off=0.0
    for n,ty,ld in L:
        a=ld(); data[n]=a
        if n in com_names:
            t0=a['ts'][0]; p=a[a['ts']<t0+S*2/3].copy(); c=a[(a['ts']>=t0+S*2/3)&(a['ts']<t0+S)].copy()
            if len(p)==0: continue
            p['ts']+=off-t0; off=p['ts'][-1]+5.0; prof.append(p); cal.append(c)
            data[n]=a[a['ts']>=t0+S]
    com=np.concatenate(prof); P=Profile(com)
    if ENV: P.fit_envelope(com)
    caps=[]
    for c in cal:
        if len(c)<100: continue
        X,y,top,tw=window_features(c,P); caps.append(dict(name='cal',type='calibration',X=X,y=y,top=top,tw=tw))
    for n,ty,_ in L:
        b=data[n]
        if len(b)<1000: continue
        X,y,top,tw=window_features(b,P)
        caps.append(dict(name=n,type=ty,X=X,y=y,top=top,tw=tw,att_ids=np.unique(b['id'][b['lab']==1])))
    R[v]=dict(profile=P,caps=caps,commissioning=com_names,S=S)
    print(v,len(caps),'commissioning',com_names,round(time.time()-t,1),flush=True)
pickle.dump(R,open(OUT,'wb'))
