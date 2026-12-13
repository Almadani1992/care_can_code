import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb, warnings, time; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from models import *; from raw_feats import *; from feat import W
import build_all_loaders as L
PK='work/win_all_S60.pkl'; QT=0.9995
R=pickle.load(open(PK,'rb')); VEH=list(R); RAW={v:pickle.load(open(f'work/raw_{v}.pkl','rb')) for v in VEH}
rows=[]; only=sys.argv[1:] or VEH
# absolute-window representation placed into a copy of R so that the shared helpers can be used
RA={v:dict(caps=[dict(c,X=RAW[v][c['name']]['A']) for c in caps_of(R,v,excl_types=SYN)]) for v in VEH}
for tv in only:
    t=time.time(); src=[v for v in VEH if v!=tv]; caps=caps_of(R,tv,excl_types=SYN); res={}
    m=gbm(np.vstack([stack(RA,v)[0] for v in src]),np.concatenate([stack(RA,v)[1] for v in src]))
    s=[m.predict_proba(RAW[tv][c['name']]['A'])[:,1] for c in caps]
    res['Window statistics (absolute)']=(evaluate(caps,s,transfer_threshold(RA,src,QT)),s)
    Xf=np.vstack([RAW[v][n]['frames_train'][0] for v in src for n in RAW[v]]); yf=np.concatenate([RAW[v][n]['frames_train'][1] for v in src for n in RAW[v]])
    mf=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.1,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,
                          colsample_bytree=0.8,random_state=0,verbose=-1,n_jobs=2).fit(Xf,yf,sample_weight=np.where(yf==1,0.5/yf.mean(),0.5/(1-yf.mean())))
    names={c['name'] for c in caps}; S=R[tv]['S']; sf={}
    for n,ty,ld in L.SPEC[tv]():
        if n not in names: continue
        a=ld()
        if n in R[tv]['commissioning']: a=a[a['ts']>=a['ts'][0]+S]
        p=mf.predict_proba(frame_feats(a))[:,1]; w=((a['ts']-a['ts'][0])//W).astype(np.int64)
        sw=np.zeros(int(w.max())+1); np.maximum.at(sw,w,p); sf[n]=sw
    s2=[sf[c['name']] for c in caps]
    res['Frame classifier (raw ID and payload)']=(evaluate(caps,s2,0.5),s2)
    for k,(o,s) in res.items():
        rows.append(dict(target=tv,method=k,**{q:o[q] for q in ('auroc','auprc','events','detected','delay_med','fe','fe_per_h','fa_win','clean_h')}))
        print(f"{tv:9s} {k:40s} AUROC={o['auroc']:.3f} AUPRC={o['auprc']:.3f} det={o['detected']}/{o['events']} FE/h={o['fe_per_h']:.2f} fa_win={o['fa_win']:.3f}",flush=True)
    pickle.dump({k:s for k,(o,s) in res.items()},open(f'work/scores_base_{tv}.pkl','wb'))
    print('  ',round(time.time()-t),'s',flush=True)
pd.DataFrame(rows).to_csv('work/res_base_'+'_'.join(only)+'.csv',index=False)
