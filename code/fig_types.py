"""Fig: detection per attack type and vehicle (CARE vs frame classifier) + unseen-type bars"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from style import *
P=pd.read_csv('work/pertype_main.csv'); U=pd.read_csv('work/res_unseen.csv')
VEH=['Impala','Silverado','Traverse','Forester','ROAD']
NICE={'DoS':'DoS','fuzzing':'Fuzzing','systematic':'Systematic','interval':'Interval','rpm':'RPM','rpm-accessory':'RPM (acc.)','speed':'Speed','speed-accessory':'Speed (acc.)',
 'force-neutral':'Force-neutral','standstill':'Standstill','double':'Double','triple':'Triple',
 'correlated_signal':'Correlated signal','correlated_signal_masq':'Correlated signal (M)','max_speedometer':'Max speedometer','max_speedometer_masq':'Max speedometer (M)',
 'max_engine_coolant_temp':'Max coolant temp.','max_engine_coolant_temp_masq':'Max coolant temp. (M)','reverse_light_on':'Reverse light on','reverse_light_on_masq':'Reverse light on (M)',
 'reverse_light_off':'Reverse light off','reverse_light_off_masq':'Reverse light off (M)'}
TY=list(NICE)
fig=plt.figure(figsize=(FULL,3.35)); gs=fig.add_gridspec(1,3,width_ratios=[1.05,1.05,1.35],wspace=0.55)
for i,(meth,tt) in enumerate([('Ours','(a) CARE'),('Frame classifier (raw ID and payload)','(b) Frame classifier')]):
    ax=fig.add_subplot(gs[0,i])
    if meth=='Ours': Q=P[P.method=='Ours']
    else:
        import ast
        Q=None
    if meth!='Ours':
        # frame classifier per type from the stored scores at its 0.5 threshold
        sys.path.insert(0,'code'); from evalib import evaluate; from models import caps_of, SYN
        R=pickle.load(open('work/win_all_S60.pkl','rb')); rows=[]
        for tv in VEH:
            caps=caps_of(R,tv,excl_types=SYN); S=pickle.load(open(f'work/scores_base_{tv}.pkl','rb'))[meth]
            o=evaluate(caps,S,0.5)
            for ty,(d,n) in o['per_type'].items(): rows.append(dict(target=tv,type=ty,detected=d,events=n))
        Q=pd.DataFrame(rows)
    M=np.full((len(TY),len(VEH)),np.nan); A=np.full_like(M,'',dtype=object)
    for r in Q.itertuples():
        if r.type in TY: M[TY.index(r.type),VEH.index(r.target)]=r.detected/r.events; A[TY.index(r.type),VEH.index(r.target)]=f'{r.detected}/{r.events}'
    im=ax.imshow(M,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if A[a,b]: ax.text(b,a,A[a,b],ha='center',va='center',fontsize=5.3,color='white' if M[a,b]>0.6 else 'black')
            else: ax.add_patch(plt.Rectangle((b-0.5,a-0.5),1,1,fill=False,hatch='////',lw=0,color='#BBBBBB'))
    ax.set_xticks(range(len(VEH))); ax.set_xticklabels(VEH,rotation=40,ha='right',fontsize=6.5)
    ax.set_yticks(range(len(TY))); ax.set_yticklabels([NICE[t] for t in TY] if i==0 else [],fontsize=6.3)
    ax.tick_params(top=False,right=False); ax.set_title(tt)
    if meth=='Ours':
        alarm_note=None
ax=fig.add_subplot(gs[0,2])
P2=P[(P.method=='Ours')&(P.target!='ROAD')].copy(); P2['base']=P2.type.str.replace('-accessory','')
seen=P2.groupby('base')[['detected','events']].sum(); un=U.groupby('type')[['detected','events']].sum()
order=['DoS','fuzzing','systematic','interval','rpm','speed','force-neutral','standstill','double','triple']
y=np.arange(len(order)); h=0.38
a1=[seen.loc[t,'detected']/seen.loc[t,'events']*100 for t in order]; a2=[un.loc[t,'detected']/un.loc[t,'events']*100 for t in order]
ax.barh(y-h/2,a1,h,color=HB[0][0],hatch=HB[0][1],edgecolor='black',lw=0.5,label='type in source training')
ax.barh(y+h/2,a2,h,color=HB[1][0],hatch=HB[1][1],edgecolor='black',lw=0.5,label='type removed from training')
ax.set_yticks(y); ax.set_yticklabels([NICE[t] for t in order],fontsize=6.5); ax.invert_yaxis(); ax.set_xlim(0,118)
ax.set_xlabel('Attacks detected (%)'); ax.set_title('(c) Unseen attack types'); ax.tick_params(right=False)
leg(ax,loc='upper center',bbox_to_anchor=(0.45,-0.12),fontsize=6.2,ncol=1)
save(fig,'fig_types')
