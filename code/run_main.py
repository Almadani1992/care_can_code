import sys, pickle, numpy as np, pandas as pd, warnings, time; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from feat import FEATS; from models import *
from sklearn.ensemble import IsolationForest
PK=sys.argv[1] if len(sys.argv)>1 else 'work/win_all_S60.pkl'; QT=float(sys.argv[2]) if len(sys.argv)>2 else 0.9995
TAG=sys.argv[3] if len(sys.argv)>3 else 'main'
R=pickle.load(open(PK,'rb')); VEH=list(R); rows=[]; per=[]
def cal_of(v): return np.vstack([c['X'] for c in R[v]['caps'] if c['type']=='calibration'])
for tv in VEH:
    t=time.time(); src=[v for v in VEH if v!=tv]
    m=gbm(np.vstack([stack(R,v)[0] for v in src]),np.concatenate([stack(R,v)[1] for v in src]))
    caps=caps_of(R,tv,excl_types=SYN); C=cal_of(tv); res={}
    sc=[m.predict_proba(c['X'])[:,1] for c in caps]
    res['Ours']=(evaluate(caps,sc,transfer_threshold(R,src,QT)),sc)
    m0=gbm(np.vstack([stack(R,v,excl_types=SYN)[0] for v in src]),np.concatenate([stack(R,v,excl_types=SYN)[1] for v in src]))
    s0=[m0.predict_proba(c['X'])[:,1] for c in caps]
    res['Ours without synthetic attacks']=(evaluate(caps,s0,transfer_threshold(R,src,QT,excl_types=SYN)),s0)
    res['Ours, target-calibrated threshold']=(evaluate(caps,sc,m.predict_proba(C)[:,1].max()),sc)
    f=IsolationForest(n_estimators=200,random_state=0).fit(C); s2=[-f.score_samples(c['X']) for c in caps]
    res['Isolation Forest (target normal)']=(evaluate(caps,s2,-f.score_samples(C).max()),s2)
    J=[FEATS.index(k) for k in ('cnt_ratio','minIAT_ratio','iat_dev','unk_frames','unk_ids')]
    mx=np.maximum(C[:,J].max(0),1e-3); s3=[(c['X'][:,J]/mx).max(1) for c in caps]
    res['Timing envelope rule']=(evaluate(caps,s3,1.0),s3)
    for k,(o,s) in res.items():
        rows.append(dict(target=tv,method=k,**{q:o[q] for q in ('auroc','auprc','events','detected','delay_med','fe','fe_per_h','fa_win','clean_h')}))
        for ty,(d,n) in o['per_type'].items(): per.append(dict(target=tv,method=k,type=ty,detected=d,events=n))
        print(f"{tv:9s} {k:36s} AUROC={o['auroc']:.3f} AUPRC={o['auprc']:.3f} det={o['detected']}/{o['events']} FE/h={o['fe_per_h']:.2f}",flush=True)
    pickle.dump({k:s for k,(o,s) in res.items()},open(f'work/scores_{TAG}_{tv}.pkl','wb'))
    print('  ',round(time.time()-t),'s; ours per type',res['Ours'][0]['per_type'],flush=True)
pd.DataFrame(rows).to_csv(f'work/res_{TAG}.csv',index=False); pd.DataFrame(per).to_csv(f'work/pertype_{TAG}.csv',index=False)
