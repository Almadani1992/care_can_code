import numpy as np, lightgbm as lgb
from evalib import clean_mask
SYN=('syn_masq_const','syn_masq_freeze','syn_masq_bits','syn_masq_replay','syn_suspension')
def gbm(X,y,seed=0):
    w=np.where(y,0.5/y.mean(),0.5/(1-y.mean()))
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,
                         colsample_bytree=0.8,reg_lambda=1.0,random_state=seed,verbose=-1,n_jobs=2)
    return m.fit(X,y,sample_weight=w)
def caps_of(R,v,types=None,excl_types=()):
    return [c for c in R[v]['caps'] if c['type']!='calibration' and (types is None or c['type'] in types) and c['type'] not in excl_types]
def stack(R,v,cols=None,**kw):
    cs=caps_of(R,v,**kw); X=np.vstack([c['X'] for c in cs]); y=np.concatenate([c['y'] for c in cs])
    return (X if cols is None else X[:,cols]),y
def transfer_threshold(R,src,q,cols=None,fit=gbm,**kw):
    """cross-fitted threshold: for each source vehicle, a model trained on the other sources scores its clean windows"""
    pool=[]
    for v in src:
        o=[u for u in src if u!=v]
        mv=fit(np.vstack([stack(R,u,cols,**kw)[0] for u in o]),np.concatenate([stack(R,u,cols,**kw)[1] for u in o]))
        for c in caps_of(R,v,excl_types=SYN):
            mk=clean_mask(c['y'])
            if mk.any(): pool.append(mv.predict_proba(c['X'][mk] if cols is None else c['X'][mk][:,cols])[:,1])
    return np.quantile(np.concatenate(pool),q)
