"""Vehicle-relative CAN features.
profile(): per-ID normal profile from a short attack-free commissioning capture of a vehicle.
window_features(): per (window, ID) features relative to the profile, aggregated to window level."""
import numpy as np
W=0.5            # window length (s)
SIL=1.0; RESTART=2.0   # bus silence that marks a wake-up, and the guard after it (s)
EPS=1e-9
def u64(d):      # (n,8) uint8 -> uint64 (big-endian byte order irrelevant)
    return np.ascontiguousarray(d).view('>u8').ravel().astype(np.uint64)

def prev_same_id(ids,ts):
    o=np.lexsort((ts,ids)); prev=np.full(len(ids),-1,np.int64)
    same=np.r_[False,ids[o][1:]==ids[o][:-1]]
    prev[o[same]]=o[np.where(same)[0]-1]
    # wake-up guard: after a bus silence, the first frames of every ID have no valid predecessor
    gap=np.r_[0.0,np.diff(ts)]; wake=ts[gap>=SIL]
    if len(wake):
        j=np.searchsorted(wake,ts,side='right')-1; guard=(j>=0)&(ts-wake[np.maximum(j,0)]<RESTART)
        prev[guard]=-1
    return prev

class Profile:
    def __init__(self,a,alpha=1.0):
        ids=a['id'].astype(np.int64); ts=a['ts']; d=a['d']; dlc=a['dlc']
        self.ids=np.unique(ids); self.K=len(self.ids); self.T=ts[-1]-ts[0]
        idx=np.searchsorted(self.ids,ids); prev=prev_same_id(ids,ts); has=prev>=0
        iat=np.where(has,ts-ts[np.maximum(prev,0)],np.nan)
        self.period=np.array([np.nanmedian(iat[idx==k]) if np.sum(has&(idx==k))>0 else self.T for k in range(self.K)])
        self.period=np.maximum(self.period,1e-4)
        self.rate=np.bincount(idx,minlength=self.K)/self.T                      # frames per second
        r=iat/self.period[idx]
        self.iat_mad=np.array([np.nanmedian(np.abs(r[idx==k]-1)) if np.sum(has&(idx==k))>2 else 1.0 for k in range(self.K)])+0.02
        self.dlc=np.array([np.bincount(dlc[idx==k],minlength=9).argmax() for k in range(self.K)])
        bits=np.unpackbits(d,axis=1)                                            # (n,64)
        flips=bits^bits[np.maximum(prev,0)]; flips[~has]=0
        nf=np.bincount(idx[has],minlength=self.K).astype(float)
        cnt=np.zeros((self.K,64)); np.add.at(cnt,idx[has],flips[has])
        p=(cnt+alpha)/(nf[:,None]+2*alpha); self.lp1=np.log(p); self.lp0=np.log1p(-p)
        self.wflip=self.lp0-self.lp1                                            # surprise added per flipped bit
        self.base=-self.lp0.sum(1)
        s=self.surprise(idx[has],flips[has])
        self.s_mu=np.array([s[idx[has]==k].mean() if nf[k]>0 else 0 for k in range(self.K)])
        self.s_sd=np.array([s[idx[has]==k].std() if nf[k]>1 else 1 for k in range(self.K)])+0.5
        seen=np.zeros((self.K,8,256),bool)
        for j in range(8): seen[idx,j,d[:,j]]=True
        seen[:,:,:]|=False; self.seen=seen
        self.nvals=seen.sum(2)                                                  # distinct values per byte position
        self.prio=np.argsort(np.argsort(self.ids))/max(self.K-1,1)              # priority percentile (0 = highest)
        same=(d==d[np.maximum(prev,0)]).all(1)&has
        self.const=np.array([same[idx==k].mean() if nf[k]>0 else 1 for k in range(self.K)])
    def fit_envelope(self,a,q=1.0):
        """per-ID envelope: the q-quantile (default max) of each per-ID window feature on commissioning data"""
        self.env=None
        wi,ki,per=window_features(a,self,return_per=True)
        env=np.zeros((self.K,per.shape[1]))
        for k in range(self.K):
            m=ki==k
            if m.sum(): env[k]=np.quantile(per[m],q,axis=0)
        env[:,0]=np.maximum(env[:,0],np.log(1.5))                    # count may rise by 50% before it counts as excess
        self.env=env; return self
    def surprise(self,k,flips):
        out=np.empty(len(k))
        for s in range(0,len(k),400000):
            sl=slice(s,s+400000); out[sl]=self.base[k[sl]]+(flips[sl]*self.wflip[k[sl]]).sum(1)
        return out

FEATS=['cnt_ratio','minIAT_ratio','iat_dev','surp_z_mean','surp_z_max','novel_bytes','dlc_mis','const_break','const_stuck',
       'prio','unk_frames','unk_ids','bus_ratio','missing_ids','n_ids_hi']
def window_features(a,P,t0=None,envelope=True,return_per=False):
    """returns (X window-level [nw,len(FEATS)], y window labels, per-window top ID, window start times)"""
    ids=a['id'].astype(np.int64); ts=a['ts']; d=a['d']; dlc=a['dlc']; lab=a['lab']
    t0=ts[0] if t0 is None else t0; w=((ts-t0)//W).astype(np.int64); nw=int(w.max())+1
    pos=np.searchsorted(P.ids,ids); pos=np.minimum(pos,P.K-1); known=P.ids[pos]==ids; k=np.where(known,pos,-1)
    prev=prev_same_id(ids,ts); has=(prev>=0)&known
    iat=np.where(has,ts-ts[np.maximum(prev,0)],np.nan)
    bits=np.unpackbits(d,axis=1); flips=bits^bits[np.maximum(prev,0)]; flips[~has]=0
    surp=np.full(len(ts),np.nan); hk=np.where(has)[0]
    surp[hk]=(P.surprise(k[hk],flips[hk])-P.s_mu[k[hk]])/P.s_sd[k[hk]]
    novel=np.zeros(len(ts))
    kk=np.where(known)[0]
    for j in range(8): novel[kk]+=(~P.seen[k[kk],j,d[kk,j]])&(j<dlc[kk])
    same=np.zeros(len(ts),bool); same[hk]=(d[hk]==d[prev[hk]]).all(1)
    # per (window, id) aggregates for known ids
    key=w[kk]*P.K+k[kk]; uk,inv=np.unique(key,return_inverse=True); wi=uk//P.K; ki=uk%P.K
    cnt=np.bincount(inv); exp_cnt=np.maximum(W/P.period[ki],1e-3)
    cnt_ratio=np.log((cnt+0.5)/(exp_cnt+0.5))
    r=iat[kk]/P.period[k[kk]]; rr=np.where(np.isnan(r),np.inf,r)
    minr=np.full(len(uk),np.inf); np.minimum.at(minr,inv,rr); minr=np.where(np.isinf(minr),1.0,minr)
    dev=np.where(np.isnan(r),0,np.abs(r-1)/P.iat_mad[k[kk]]); iat_dev=np.bincount(inv,dev)/cnt
    sz=np.nan_to_num(surp[kk],nan=0.0); s_mean=np.bincount(inv,sz)/cnt
    s_max=np.full(len(uk),-np.inf); np.maximum.at(s_max,inv,sz)
    nov=np.bincount(inv,novel[kk])/cnt
    dm=np.bincount(inv,(dlc[kk]!=P.dlc[k[kk]]).astype(float))/cnt
    fsame=np.bincount(inv,same[kk].astype(float))/cnt
    cbreak=np.maximum(P.const[ki]-fsame,0)*(P.const[ki]>0.95)     # normally constant ID now changing
    cstuck=np.maximum(fsame-P.const[ki],0)                        # normally changing ID now frozen
    slog=lambda x: np.sign(x)*np.log1p(np.abs(x))
    per=np.c_[cnt_ratio,-np.log(np.maximum(minr,1e-4)),np.log1p(iat_dev),slog(s_mean),slog(s_max),nov,dm,cbreak,cstuck]
    if return_per: return wi,ki,per
    if envelope and getattr(P,'env',None) is not None:
        per=per-P.env[ki]                                          # excess over the per-ID commissioning envelope
    # window-level: max over ids of each per-id feature; record arg-max id by a combined score
    X=np.full((nw,len(FEATS)),0.0); X[:,:9]=-np.inf
    for j in range(9): np.maximum.at(X[:,j],wi,per[:,j])
    X[:,:9]=np.where(np.isinf(X[:,:9]),0,X[:,:9])
    comb=np.clip(per[:,0],0,None)+per[:,1]/3+np.clip(per[:,3],0,None)/3+per[:,5]
    top=np.full(nw,-1); best=np.full(nw,-np.inf)
    o=np.lexsort((comb,wi)); last=np.r_[wi[o][1:]!=wi[o][:-1],True]; top[wi[o][last]]=P.ids[ki[o][last]]
    # priority of the highest-priority (lowest id) frame relative to the vehicle
    minid=np.full(nw,np.iinfo(np.int64).max); np.minimum.at(minid,w,ids)
    X[:,9]=np.searchsorted(P.ids,minid)/max(P.K,1)
    unk=~known
    X[:,10]=np.bincount(w,unk.astype(float),minlength=nw)/np.maximum(np.bincount(w,minlength=nw),1)
    if unk.any():
        ku=np.unique(w[unk]*4096+ids[unk]); X[:,11]=np.log1p(np.bincount(ku//4096,minlength=nw))
    X[:,12]=np.log((np.bincount(w,minlength=nw)+1)/(P.rate.sum()*W+1))
    present=np.bincount(wi,minlength=nw); hi=(P.period<W/2)                  # ids expected at least twice per window
    hp=np.bincount(wi[hi[ki]],minlength=nw); X[:,13]=1-hp/max(hi.sum(),1)
    X[:,14]=present/P.K
    y=np.bincount(w,lab.astype(float),minlength=nw)>0
    return X,y,top,t0+np.arange(nw)*W
