"""E2 unseen attack types, E4 number of source vehicles, E5 attribution, E6 runtime"""
import sys, pickle, itertools, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from evalib import *; from models import *; from feat import *
PK='work/win_all_S60.pkl'; QT=0.9995
R=pickle.load(open(PK,'rb')); VEH=list(R); CTT=VEH[:4]
which=sys.argv[1]
base=lambda t: t.replace('-accessory','')
if which=='unseen':
    rows=[]
    TYPES=['DoS','double','triple','force-neutral','fuzzing','interval','rpm','speed','standstill','systematic']
    for tv in CTT:
        src=[v for v in VEH if v!=tv]
        for T in TYPES:
            excl=tuple(t for t in {T,T+'-accessory'})+SYN
            Rx={v:dict(caps=[c for c in R[v]['caps'] if c['type']=='calibration' or base(c['type'])!=T]) for v in VEH}
            m=gbm(np.vstack([stack(Rx,v)[0] for v in src]),np.concatenate([stack(Rx,v)[1] for v in src]))
            thr=transfer_threshold(Rx,src,QT)
            caps=[c for c in caps_of(R,tv) if base(c['type'])==T]
            o=evaluate(caps,[m.predict_proba(c['X'])[:,1] for c in caps],thr)
            rows.append(dict(target=tv,type=T,detected=o['detected'],events=o['events'],auroc=o['auroc']))
            print(tv,T,o['detected'],o['events'],round(o['auroc'],3),flush=True)
    pd.DataFrame(rows).to_csv('work/res_unseen.csv',index=False)
if which=='nsrc':
    rows=[]
    for tv in VEH:
        others=[v for v in VEH if v!=tv]
        for k in (2,3,4):
            for src in itertools.combinations(others,k):
                src=list(src); m=gbm(np.vstack([stack(R,v)[0] for v in src]),np.concatenate([stack(R,v)[1] for v in src]))
                caps=caps_of(R,tv); o=evaluate(caps,[m.predict_proba(c['X'])[:,1] for c in caps],transfer_threshold(R,src,QT))
                rows.append(dict(target=tv,k=k,sources='+'.join(src),auroc=o['auroc'],det_rate=o['det_rate'],fe_per_h=o['fe_per_h'],fa_win=o['fa_win']))
                print(tv,k,src,round(o['auroc'],3),round(o['det_rate'],3),round(o['fe_per_h'],2),flush=True)
    pd.DataFrame(rows).to_csv('work/res_nsrc.csv',index=False)
if which=='attrib':
    rows=[]
    for tv in VEH:
        S=pickle.load(open(f'work/scores_main_{tv}.pkl','rb'))['Ours']; caps=caps_of(R,tv)
        P=R[tv]['profile']
        for c,s in zip(caps,S):
            known=np.intersect1d(c['att_ids'],P.ids)
            for st,en in events(c['y']):
                seg=s[st:en+3]; j=st+int(np.argmax(seg))
                rows.append(dict(target=tv,type=c['type'],n_att_ids=len(c['att_ids']),known=len(known)>0,top=c['top'][j],
                                 hit=bool(c['top'][j] in c['att_ids']),unk=bool(c['X'][j,FEATS.index('unk_frames')]>0)))
    D=pd.DataFrame(rows); D.to_csv('work/res_attrib.csv',index=False)
    print(D.groupby('type')[['hit','unk']].mean().round(2)); print('overall known-id attacks',D[D.known].hit.mean())
if which=='runtime':
    import ctt
    a=ctt.load('Traverse','attack-free-1'); a=a[a['ts']<a['ts'][0]+600]
    P=R['Traverse']['profile']; m=gbm(np.vstack([stack(R,v)[0] for v in CTT[:3]]),np.concatenate([stack(R,v)[1] for v in CTT[:3]]))
    t=time.time(); X,y,top,tw=window_features(a,P); t1=time.time()-t
    t=time.time(); 
    for _ in range(20): m.predict_proba(X)
    t2=(time.time()-t)/20
    print('frames',len(a),'windows',len(X),'feature s',round(t1,3),'frames/s',round(len(a)/t1),'per window us feat',round(t1/len(X)*1e6,1),'predict us/window',round(t2/len(X)*1e6,2))
    print('model trees',m.n_estimators,'profile ids',P.K,'profile bytes',P.seen.nbytes+P.wflip.nbytes+P.env.nbytes)
