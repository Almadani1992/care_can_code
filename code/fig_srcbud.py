"""Fig: number of source vehicles; Fig: commissioning budget"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'code'); from style import *
N=pd.read_csv('work/res_nsrc.csv'); VEH=['Impala','Silverado','Traverse','Forester','ROAD']; MK=['o','s','^','D','v']
fig,axs=plt.subplots(1,2,figsize=(COL,1.85),gridspec_kw=dict(wspace=0.45))
for j,(col,lab) in enumerate([('det_rate','Attacks detected (%)'),('fe_per_h','False episodes / h')]):
    ax=axs[j]
    for i,(v,mk) in enumerate(zip(VEH,MK)):
        for k in (2,3,4):
            y=N[(N.target==v)&(N.k==k)][col].values*(100 if j==0 else 1)
            ax.plot(np.full(len(y),k)+(i-2)*0.07,y,ls='none',marker=mk,ms=3,mfc='white',mec=ML[i],mew=0.8,label=v if k==2 else None)
    m=N.groupby('k')[col].mean()*(100 if j==0 else 1); ax.plot(m.index,m.values,color='black',lw=1.3,marker='_',ms=10,label='mean')
    ax.set_xticks([2,3,4]); ax.set_xlim(1.6,4.4); ax.set_xlabel('Source vehicles'); ax.set_ylabel(lab)
    if j==1: ax.set_yscale('symlog',linthresh=1); ax.set_ylim(-0.2,200)
    else: ax.set_ylim(-3,105)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=6,bbox_to_anchor=(0.5,1.12),fontsize=6,handlelength=1.0,columnspacing=0.6)
save(fig,'fig_sources')
B=pd.read_csv('work/budget_summary.csv'); B['grp']=np.where(B.target=='ROAD','ROAD','can-train-and-test')
g=B.groupby(['grp','S']).agg(det=('detected','sum'),ev=('events','sum'),fe=('fe','sum'),h=('clean_h','sum')).reset_index()
fig,axs=plt.subplots(1,2,figsize=(COL,1.75),gridspec_kw=dict(wspace=0.45))
for i,(grp,mk) in enumerate([('can-train-and-test','o'),('ROAD','s')]):
    r=g[g.grp==grp]; x=r.S*4/60
    axs[0].plot(x,r.det/r.ev*100,marker=mk,color=ML[i],label=grp,mfc='white' if i else ML[i])
    axs[1].plot(x,r.fe/r.h,marker=mk,color=ML[i],label=grp,mfc='white' if i else ML[i])
for ax,lab in zip(axs,['Attacks detected (%)','False episodes / h']):
    ax.set_xscale('log',base=2); ax.set_xticks([1,2,4,8]); ax.set_xticklabels(['1','2','4','8']); ax.minorticks_off()
    ax.set_xlabel('Commissioning (min)'); ax.set_ylabel(lab)
axs[0].set_ylim(0,105); axs[1].set_yscale('symlog',linthresh=1); axs[1].set_ylim(0,100)
leg(axs[0],loc='center right',fontsize=6)
save(fig,'fig_budget')
