"""compare threshold-transfer rules on several commissioning budgets"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from models import *
rows=[]
for S in sys.argv[1:]:
    R=pickle.load(open(f'work/win_all_S{S}.pkl','rb')); VEH=list(R)
    for tv in VEH:
        src=[v for v in VEH if v!=tv]
        m=gbm(np.vstack([stack(R,v)[0] for v in src]),np.concatenate([stack(R,v)[1] for v in src]))
        caps=caps_of(R,tv,excl_types=SYN); sc=[m.predict_proba(c['X'])[:,1] for c in caps]
        per={}
        for u in src:
            o=[x for x in src if x!=u]; mu=gbm(np.vstack([stack(R,x)[0] for x in o]),np.concatenate([stack(R,x)[1] for x in o]))
            per[u]=np.concatenate([mu.predict_proba(c['X'][clean_mask(c['y'])])[:,1] for c in caps_of(R,u,excl_types=SYN) if clean_mask(c['y']).any()])
        pool=np.concatenate(list(per.values()))
        rules={'pooled q.9995':np.quantile(pool,.9995),'pooled q.999':np.quantile(pool,.999),
               'median of per-source q.9995':np.median([np.quantile(p,.9995) for p in per.values()]),
               'median of per-source q.999':np.median([np.quantile(p,.999) for p in per.values()])}
        for k,t in rules.items():
            o=evaluate(caps,sc,t); rows.append(dict(S=S,target=tv,rule=k,thr=t,detected=o['detected'],events=o['events'],fe=o['fe'],clean_h=o['clean_h'],fa_win=o['fa_win']))
        print(S,tv,{k:round(v,4) for k,v in rules.items()},flush=True)
D=pd.DataFrame(rows); D.to_csv('work/thr_variants_'+'_'.join(sys.argv[1:])+'.csv',index=False)
g=D.groupby(['S','rule']).agg(det=('detected','sum'),ev=('events','sum'),fe=('fe','sum'),h=('clean_h','sum')); g['fe_h']=g.fe/g.h; print(g)
