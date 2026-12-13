import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from models import *; from feat import FEATS
QT=0.9995; rows=[]
TIM=[FEATS.index(k) for k in ('cnt_ratio','minIAT_ratio','iat_dev','prio','unk_frames','unk_ids','bus_ratio','missing_ids','n_ids_hi')]
PAY=[FEATS.index(k) for k in ('surp_z_mean','surp_z_max','novel_bytes','dlc_mis','const_break','const_stuck','unk_frames','unk_ids')]
for tag,pk,cols in [('Without envelope','work/win_all_S60_noenv.pkl',None),
                    ('Timing and bus features only','work/win_all_S60.pkl',TIM),
                    ('Payload features only','work/win_all_S60.pkl',PAY)]:
    R=pickle.load(open(pk,'rb')); VEH=list(R)
    for tv in VEH:
        src=[v for v in VEH if v!=tv]
        m=gbm(np.vstack([stack(R,v,cols)[0] for v in src]),np.concatenate([stack(R,v,cols)[1] for v in src]))
        caps=caps_of(R,tv); sc=[m.predict_proba(c['X'] if cols is None else c['X'][:,cols])[:,1] for c in caps]
        o=evaluate(caps,sc,transfer_threshold(R,src,QT,cols))
        rows.append(dict(variant=tag,target=tv,**{q:o[q] for q in ('auroc','auprc','events','detected','fe','fe_per_h','fa_win','clean_h')}))
        print(tag,tv,round(o['auroc'],3),o['detected'],o['events'],round(o['fe_per_h'],2),flush=True)
pd.DataFrame(rows).to_csv('work/res_ablation.csv',index=False)
