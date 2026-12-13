"""Fig: score timelines for three captures with the transferred threshold"""
import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from style import *; from models import *; from evalib import *
R=pickle.load(open('work/win_all_S60.pkl','rb')); VEH=list(R)
SHOW=[('Silverado','rpm-1','(a) Silverado, RPM spoofing'),('Forester','double-1','(b) Forester, double spoofing'),('ROAD','max_speedometer_attack_1','(c) ROAD, max speedometer (fabrication)')]
fig,axs=plt.subplots(3,1,figsize=(FULL,3.6),gridspec_kw=dict(hspace=0.75))
for ax,(tv,cn,tt) in zip(axs,SHOW):
    caps=caps_of(R,tv,excl_types=SYN); names=[c['name'] for c in caps]; S=pickle.load(open(f'work/scores_main_{tv}.pkl','rb'))
    src=[v for v in VEH if v!=tv]; thr=transfer_threshold(R,src,0.9995)
    i=names.index(cn); c=caps[i]; s=S['Ours'][i]; sf=pickle.load(open(f'work/scores_base_{tv}.pkl','rb'))['Frame classifier (raw ID and payload)'][i]
    t=np.arange(len(s))*0.5
    for st,en in events(c['y']): ax.axvspan(st*0.5,(en+1)*0.5,color='#F21D1D',alpha=0.18,lw=0)
    ax.plot(t,sf,color=ML[1],lw=1.4,alpha=0.55,label='Frame classifier')
    ax.plot(t,s,color=ML[0],lw=0.9,label='CARE')
    ax.axhline(thr,color='black',ls='--',lw=0.7,label=r'CARE threshold $\tau$')
    ax.set_ylim(-0.03,1.08); ax.set_xlim(0,t[-1]); ax.set_title(tt,pad=3); ax.set_ylabel('Score')
axs[-1].set_xlabel('Time in capture (s)')
from matplotlib.patches import Patch
h,l=axs[0].get_legend_handles_labels(); h.append(Patch(color='#F21D1D',alpha=0.18)); l.append('attack')
axs[0].legend(h,l,loc='upper center',ncol=4,bbox_to_anchor=(0.5,1.75),handlelength=1.6,fontsize=6.8)
save(fig,'fig_timeline')
