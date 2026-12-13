import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from feat import FEATS; from models import *
from sklearn.ensemble import IsolationForest
R=pickle.load(open('work/win_ctt_env.pkl','rb')); RD=pickle.load(open('work/win_road.pkl','rb'))['ROAD']
src=list(R); QT=float(sys.argv[1]) if len(sys.argv)>1 else 0.9995
Xs=np.vstack([stack(R,v)[0] for v in src]); ys=np.concatenate([stack(R,v)[1] for v in src]); m=gbm(Xs,ys)
thr=transfer_threshold(R,src,QT)
caps=[c for c in RD['caps'] if c['type']!='calibration']; cal=[c for c in RD['caps'] if c['type']=='calibration'][0]
sc=[m.predict_proba(c['X'])[:,1] for c in caps]
P=lambda k,o: print(k,{q:(round(v,3) if isinstance(v,float) else v) for q,v in o.items()})
P('Ours',evaluate(caps,sc,thr))
P('Ours target-cal',evaluate(caps,sc,m.predict_proba(cal['X'])[:,1].max()))
f=IsolationForest(n_estimators=200,random_state=0).fit(cal['X']); s2=[-f.score_samples(c['X']) for c in caps]
P('IF',evaluate(caps,s2,-f.score_samples(cal['X']).max()))
J=[FEATS.index(k) for k in ('cnt_ratio','minIAT_ratio','iat_dev','unk_frames','unk_ids')]
mx=np.maximum(cal['X'][:,J].max(0),1e-3); s3=[(c['X'][:,J]/mx).max(1) for c in caps]
P('Timing',evaluate(caps,s3,1.0))
