"""Fig: detection vs false-alarm episodes per hour, threshold swept on the target (all methods)"""
import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from style import *; from evalib import *; from models import *
R=pickle.load(open('work/win_all_S60.pkl','rb')); VEH=list(R)
M=[('Ours','CARE','o'),('Frame classifier (raw ID and payload)','Frame classifier','s'),('Window statistics (absolute)','Window statistics','^'),
   ('Timing envelope rule','Timing envelope rule','D'),('Isolation Forest (target normal)','Isolation Forest','v')]
def curve(caps,sc):
    allc=np.concatenate([s[clean_mask(c['y'])] for c,s in zip(caps,sc)]); alla=np.concatenate([s[c['y']] for c,s in zip(caps,sc)])
    qs=np.unique(np.r_[np.quantile(allc,np.r_[np.linspace(0.8,0.999,20),1-np.logspace(-3,-6.5,40)]),np.quantile(alla,np.linspace(0,1,40))])
    out=[]
    for t in qs:
        o=evaluate(caps,sc,t); out.append((o['fe_per_h'],o['det_rate'],o['fa_win']))
    return np.array(out)
CUR={}; OP={}
for tv in VEH:
    caps=caps_of(R,tv,excl_types=SYN); S=pickle.load(open(f'work/scores_main_{tv}.pkl','rb')); S.update(pickle.load(open(f'work/scores_base_{tv}.pkl','rb')))
    for k,_,_ in M:
        CUR[(tv,k)]=curve(caps,S[k])
    src=[v for v in VEH if v!=tv]; thr=transfer_threshold(R,src,0.9995)
    o=evaluate(caps,S['Ours'],thr); OP[tv]=(o['fe_per_h'],o['det_rate'])
    print(tv,flush=True)
pickle.dump((CUR,OP),open('work/curves.pkl','wb'))
fig,axs=plt.subplots(1,5,figsize=(FULL,2.05),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,tv in zip(axs,VEH):
    for (k,lab,mk),c in zip(M,ML):
        a=CUR[(tv,k)]; o=np.argsort(a[:,0]); x=np.maximum(a[o,0],0.1); y=a[o,1]*100
        # keep the upper envelope (best detection at each false-alarm level)
        y=np.maximum.accumulate(y)
        ax.step(x,y,where='post',color=c,lw=1.6 if lab=='CARE' else 1.0,label=lab)
    fx,dy=OP[tv]; ax.plot(max(fx,0.1),dy*100,marker='*',ms=9,color=ML[0],mec='black',mew=0.5,ls='none',zorder=5)
    ax.set_xscale('log'); ax.set_xlim(0.07,700); ax.set_ylim(0,104); ax.set_title(tv)
    ax.set_xticks([0.1,1,10,100]); ax.set_xticklabels(['0','1','10','100']); ax.minorticks_off()
    ax.set_xlabel('False episodes / h')
axs[0].set_ylabel('Attacks detected (%)')
h,l=axs[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h.append(Line2D([],[],marker='*',color=ML[0],mec='black',mew=0.5,ls='none',ms=8)); l.append('CARE, transferred threshold')
fig.legend(h,l,loc='upper center',ncol=6,bbox_to_anchor=(0.5,1.13),handlelength=1.6,columnspacing=1.0,fontsize=6.8)
save(fig,'fig_curves')
