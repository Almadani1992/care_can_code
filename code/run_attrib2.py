"""Attribution: score each ID's own feature row with the source-trained model; the top-scoring ID names the attacked
ID. An attack whose ID is unknown to the profile counts as attributed when the window is flagged for unknown IDs."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from models import *; from feat import *
import build_all_loaders as L
R=pickle.load(open('work/win_all_S60.pkl','rb')); VEH=list(R); rows=[]
for tv in VEH:
    src=[v for v in VEH if v!=tv]; m=gbm(np.vstack([stack(R,v)[0] for v in src]),np.concatenate([stack(R,v)[1] for v in src]))
    P=R[tv]['profile']; S=R[tv]['S']; caps={c['name']:c for c in caps_of(R,tv,excl_types=SYN)}
    for n,ty,ld in L.SPEC[tv]():
        if n not in caps or ty=='normal': continue
        c=caps[n]; a=ld()
        if n in R[tv]['commissioning']: a=a[a['ts']>=a['ts'][0]+S]
        wi,ki,per=window_features(a,P,return_per=True); per=per-P.env[ki]
        s=m.predict_proba(c['X'])[:,1]
        for st,en in events(c['y']):
            j=st+int(np.argmax(s[st:en+3])); sel=wi==j
            if not sel.any(): continue
            Xi=np.repeat(c['X'][j:j+1],sel.sum(),0); Xi[:,:9]=per[sel]
            pid=m.predict_proba(Xi)[:,1]; top=P.ids[ki[sel][np.argmax(pid)]]
            att=c['att_ids']; unknown_att=len(np.setdiff1d(att,P.ids))>0
            hit=(top in att) or (unknown_att and c['X'][j,FEATS.index('unk_frames')]>0)
            rows.append(dict(target=tv,type=ty,top=int(top),hit=bool(hit),unknown_att=unknown_att,n_att=len(att),detected=bool(s[j]>0)))
    print(tv,flush=True)
D=pd.DataFrame(rows); D.to_csv('work/res_attrib2.csv',index=False)
print(D.groupby('type').hit.agg(['mean','count']).round(2)); print('overall',D.hit.mean().round(3),'single-ID attacks',D[D.n_att==1].hit.mean().round(3))
