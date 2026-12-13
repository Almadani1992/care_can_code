"""Raw (vehicle-specific) representations used by the baselines.
frame_feats: per frame [id, dlc, 8 bytes, iat of the same id]   (the usual supervised CAN IDS input)
abs_window_feats: per window statistics computed without any vehicle profile"""
import numpy as np
from feat import W, prev_same_id
def frame_feats(a):
    ids=a['id'].astype(np.int64); prev=prev_same_id(ids,a['ts'])
    iat=np.where(prev>=0,a['ts']-a['ts'][np.maximum(prev,0)],-1.0)
    return np.c_[ids,a['dlc'],a['d'].astype(np.float32),iat].astype(np.float32)
ABS=['frames','uniq_ids','min_iat_id','mean_iat_id','hamming_mean','hamming_max','byte_entropy','dlc_lt8','max_id_share','id_mean','id_min']
def abs_window_feats(a,t0):
    ts=a['ts']; ids=a['id'].astype(np.int64); w=((ts-t0)//W).astype(np.int64); nw=int(w.max())+1
    prev=prev_same_id(ids,ts); has=prev>=0
    iat=np.where(has,ts-ts[np.maximum(prev,0)],np.nan)
    ham=np.where(has,np.unpackbits(a['d']^a['d'][np.maximum(prev,0)],axis=1).sum(1),0).astype(float)
    n=np.bincount(w,minlength=nw).astype(float); nn=np.maximum(n,1)
    X=np.zeros((nw,len(ABS)))
    X[:,0]=n
    u=np.unique(w*4096+np.minimum(ids,4095)); X[:,1]=np.bincount(u//4096,minlength=nw)
    mi=np.full(nw,np.inf); np.minimum.at(mi,w[has],iat[has]); X[:,2]=np.where(np.isinf(mi),1.0,mi)
    X[:,3]=np.bincount(w[has],iat[has],minlength=nw)/np.maximum(np.bincount(w[has],minlength=nw),1)
    X[:,4]=np.bincount(w,ham,minlength=nw)/nn
    mh=np.zeros(nw); np.maximum.at(mh,w,ham); X[:,5]=mh
    vals=a['d'].astype(np.int64); H=np.zeros(nw)
    for j in range(8):
        c=np.zeros((nw,256)); np.add.at(c,(w,vals[:,j]),1); p=c/nn[:,None]; H+=-(np.where(p>0,p*np.log2(np.maximum(p,1e-12)),0)).sum(1)
    X[:,6]=H/8; X[:,7]=np.bincount(w,(a['dlc']<8).astype(float),minlength=nw)/nn
    cnt=np.bincount(w*4096+np.minimum(ids,4095),minlength=nw*4096).reshape(nw,4096); X[:,8]=cnt.max(1)/nn
    X[:,9]=np.bincount(w,ids.astype(float),minlength=nw)/nn
    mn=np.full(nw,4096.0); np.minimum.at(mn,w,ids.astype(float)); X[:,10]=mn
    return X
