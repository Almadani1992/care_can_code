"""Window features for every capture of ctt (4 vehicles) and ROAD.
Commissioning = the first S seconds of each attack-free capture of the vehicle (profile from the first 2/3, calibration
windows from the last 1/3); the remainder of these captures is test data."""
import sys, json, pickle, numpy as np, time
sys.path.insert(0,'code'); import ctt; from feat import *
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
