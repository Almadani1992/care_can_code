import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from feat import FEATS
from sklearn.ensemble import IsolationForest
R=pickle.load(open('work/'+(sys.argv[1] if len(sys.argv)>1 else 'win_ctt.pkl'),'rb')); VEH=list(R)
def stack(v,types=None):
    cs=[c for c in R[v]['caps'] if c['type']!='calibration' and (types is None or c['type'] in types)]
    return np.vstack([c['X'] for c in cs]),np.concatenate([c['y'] for c in cs])
def gbm(X,y,seed=0):
    w=np.where(y,0.5/y.mean(),0.5/(1-y.mean()))
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,
                         colsample_bytree=0.8,reg_lambda=1.0,random_state=seed,verbose=-1,n_jobs=2)
    return m.fit(X,y,sample_weight=w)
QT=float(sys.argv[2]) if len(sys.argv)>2 else 0.9995
rows=[]
for tv in VEH:
    src=[v for v in VEH if v!=tv]
    Xs=np.vstack([stack(v)[0] for v in src]); ys=np.concatenate([stack(v)[1] for v in src])
    caps=[c for c in R[tv]['caps'] if c['type']!='calibration']; cal=[c for c in R[tv]['caps'] if c['type']=='calibration'][0]
    res={}
    # ours: source-supervised on vehicle-relative features, threshold from target calibration
    m=gbm(Xs,ys); sc=[m.predict_proba(c['X'])[:,1] for c in caps]; thr=m.predict_proba(cal['X'])[:,1].max()
    res['Ours (target-calibrated)']=evaluate(caps,sc,thr)
    # threshold transferred from the source vehicles (cross-fitted on their clean windows)
    pool=[]
    for v in src:
        mv=gbm(np.vstack([stack(u)[0] for u in src if u!=v]),np.concatenate([stack(u)[1] for u in src if u!=v]))
        for c in R[v]['caps']:
            if c['type']!='calibration' and clean_mask(c['y']).any(): pool.append(mv.predict_proba(c['X'][clean_mask(c['y'])])[:,1])
    thr_s=np.quantile(np.concatenate(pool),QT)
    res['Ours']=evaluate(caps,sc,thr_s)
    # unsupervised IF on relative features fitted on target calibration windows
    f=IsolationForest(n_estimators=200,random_state=0).fit(cal['X']); sc=[-f.score_samples(c['X']) for c in caps]
    res['IF (relative, target-normal)']=evaluate(caps,sc,-f.score_samples(cal['X']).max())
    # timing rule: max of timing features relative to calibration max
    J=[FEATS.index(k) for k in ('cnt_ratio','minIAT_ratio','iat_dev','unk_frames','unk_ids')]
    mx=np.maximum(cal['X'][:,J].max(0),1e-3); sc=[(c['X'][:,J]/mx).max(1) for c in caps]
    res['Timing rule']=evaluate(caps,sc,1.0)
    for k,o in res.items():
        rows.append(dict(target=tv,method=k,**{q:o[q] for q in ('auroc','auprc','events','detected','delay_med','fe','fe_per_h','fa_win','clean_h')}))
        print(tv,k,{q:(round(o[q],3) if isinstance(o[q],float) else o[q]) for q in ('auroc','auprc','detected','events','delay_med','fe','fe_per_h')},flush=True)
    print('  per type ours',res['Ours']['per_type'])
pd.DataFrame(rows).to_csv('work/lovo_'+(sys.argv[3] if len(sys.argv)>3 else 'v1')+'.csv',index=False)
