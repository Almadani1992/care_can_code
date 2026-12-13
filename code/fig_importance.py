import sys, pickle, numpy as np
sys.path.insert(0,'code'); from style import *; from models import *; from feat import FEATS
R=pickle.load(open('work/win_all_S60.pkl','rb')); VEH=list(R); G=[]
for tv in VEH:
    src=[v for v in VEH if v!=tv]; m=gbm(np.vstack([stack(R,v)[0] for v in src]),np.concatenate([stack(R,v)[1] for v in src]))
    g=m.booster_.feature_importance('gain'); G.append(g/g.sum())
G=np.array(G)*100
NAME={'cnt_ratio':'Count excess','minIAT_ratio':'Shortest-interval excess','iat_dev':'Interval-deviation excess','surp_z_mean':'Mean surprise excess',
 'surp_z_max':'Max surprise excess','novel_bytes':'Novel-byte excess','dlc_mis':'DLC mismatch','const_break':'Constancy break','const_stuck':'Constancy stuck',
 'prio':'Top-priority rank','unk_frames':'Unknown-ID frames','unk_ids':'Unknown IDs','bus_ratio':'Bus-load ratio','missing_ids':'Missing IDs','n_ids_hi':'IDs present'}
o=np.argsort(-G.mean(0))
fig,ax=plt.subplots(figsize=(COL,2.5))
y=np.arange(len(o)); ax.barh(y,G.mean(0)[o],0.62,color=HB[0][0],hatch=HB[0][1],edgecolor='black',lw=0.5,xerr=[G.mean(0)[o]-G.min(0)[o],G.max(0)[o]-G.mean(0)[o]],
        error_kw=dict(lw=0.6,capsize=1.5))
grp=['timing' if FEATS[i] in ('cnt_ratio','minIAT_ratio','iat_dev') else 'payload' if FEATS[i] in ('surp_z_mean','surp_z_max','novel_bytes','dlc_mis','const_break','const_stuck') else 'bus' for i in o]
ax.set_yticks(y); ax.set_yticklabels([NAME[FEATS[i]]+(' (T)' if g=='timing' else ' (P)' if g=='payload' else ' (B)') for i,g in zip(o,grp)],fontsize=6.5); ax.invert_yaxis()
ax.set_xlabel('Share of split gain (%)'); ax.tick_params(right=False); ax.set_xlim(0,max(G.max(0))*1.08)
save(fig,'fig_importance')
np.save('work/importance.npy',G); print(dict(zip([FEATS[i] for i in o],np.round(G.mean(0)[o],1))))
