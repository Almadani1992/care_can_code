import numpy as np, pickle
from sklearn.metrics import roc_auc_score, average_precision_score
from feat import W, FEATS
GAP_EV=60; GUARD=10; MERGE=4      # windows: event gap 30 s, guard 5 s, alarm merge 2 s
def events(y):
    idx=np.where(y)[0]
    if len(idx)==0: return []
    br=np.where(np.diff(idx)>GAP_EV)[0]; st=np.r_[idx[0],idx[br+1]]; en=np.r_[idx[br],idx[-1]]
    return list(zip(st,en))
def clean_mask(y):
    m=np.ones(len(y),bool)
    for s,e in events(y): m[max(0,s-GUARD):e+GUARD+1]=False
    return m
def episodes(alarm,mask):
    idx=np.where(alarm&mask)[0]
    if len(idx)==0: return 0
    return 1+int(np.sum(np.diff(idx)>MERGE))
def evaluate(caps,scores,thr):
    """caps: list of capture dicts of the target vehicle (calibration capture excluded); scores: list of arrays"""
    ys=np.concatenate([c['y'] for c in caps]); ss=np.concatenate(scores)
    out=dict(auroc=roc_auc_score(ys,ss),auprc=average_precision_score(ys,ss))
    det=[];delays=[];fe=0;clean=0;fa_w=0;per_type={}
    for c,s in zip(caps,scores):
        al=s>thr; m=clean_mask(c['y']); fe+=episodes(al,m); clean+=m.sum(); fa_w+=(al&m).sum()
        for st,en in events(c['y']):
            hit=np.where(al[st:en+3])[0]; d=len(hit)>0; det.append(d)
            per_type.setdefault(c['type'],[]).append(d)
            if d: delays.append(hit[0]*W)
    hours=clean*W/3600
    out.update(events=len(det),detected=int(np.sum(det)),det_rate=np.mean(det),delay_med=np.median(delays) if delays else np.nan,
               fe=fe,fe_per_h=fe/hours,fa_win=fa_w/max(clean,1),clean_h=hours,
               per_type={k:(int(np.sum(v)),len(v)) for k,v in per_type.items()})
    return out
