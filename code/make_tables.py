import pandas as pd, numpy as np, glob, re
W='work/'; G='paper/gen/'
A=pd.concat([pd.read_csv(W+'res_main.csv')]+[pd.read_csv(f) for f in glob.glob(W+'res_base_*.csv')])
VEH=['Impala','Silverado','Traverse','Forester','ROAD']
ME=[('Ours','\\textbf{CARE}'),('Ours, target-calibrated threshold','CARE, target threshold'),('Frame classifier (raw ID and payload)','Frame classifier'),
    ('Window statistics (absolute)','Window statistics'),('Timing envelope rule','Timing envelope rule'),('Isolation Forest (target normal)','Isolation Forest')]
L=[r'\begin{table*}[t]',r'\centering',r'\caption{Leave-one-vehicle-out results. Det.: attacks detected; FE/h: false-alarm episodes per hour of clean traffic; Alarm: share of clean time in alarm.}',r'\label{tab:main}',r'\footnotesize',r'\setlength{\tabcolsep}{2.6pt}',
   r'\begin{tabular}{l'+'cccc'*3+'}',r'\toprule']
def block(vs):
    out=[' & '+' & '.join([r'\multicolumn{4}{c}{%s}'%v for v in vs])+r' \\',' '.join([r'\cmidrule(lr){%d-%d}'%(2+4*i,5+4*i) for i in range(len(vs))]),
         'Method & '+' & '.join(['AUROC & Det. & FE/h & Alarm']*len(vs))+r' \\',r'\midrule']
    for k,lab in ME:
        cells=[]
        for v in vs:
            if v=='All':
                r=A[A.method==k]; det=int(r.detected.sum()); ev=int(r.events.sum()); fe=r.fe.sum()/r.clean_h.sum(); al=(r.fa_win*r.clean_h).sum()/r.clean_h.sum()*100
                au=r.auroc.mean(); cells+= [f'{au:.3f}',f'{det}/{ev}',f'{fe:.1f}',f'{al:.1f}\\%']
            else:
                r=A[(A.method==k)&(A.target==v)].iloc[0]
                cells+=[f'{r.auroc:.3f}',f'{int(r.detected)}/{int(r.events)}',f'{r.fe_per_h:.1f}',f'{r.fa_win*100:.1f}\\%']
        if k=='Ours': cells=[r'\textbf{'+c+'}' for c in cells]
        out.append(lab+' & '+' & '.join(cells)+r' \\')
    return out
L+=block(VEH[:3])+[r'\midrule']+block(VEH[3:]+['All'])+[r'\bottomrule',r'\end{tabular}',r'\\[2pt]\parbox{\textwidth}{\footnotesize All: AUROC averaged over vehicles; detections, false episodes and alarm time pooled over the 22.1~h of clean test traffic of the five targets.}',r'\end{table*}']
open(G+'tab_main.tex','w').write('\n'.join(L)+'\n')
# macros
o=A[A.method=='Ours']; f=A[A.method=='Frame classifier (raw ID and payload)']; ws=A[A.method=='Window statistics (absolute)']
tr=A[A.method=='Timing envelope rule']; iff=A[A.method=='Isolation Forest (target normal)']; tc=A[A.method=='Ours, target-calibrated threshold']
pool=lambda r:(int(r.detected.sum()),int(r.events.sum()),r.fe.sum()/r.clean_h.sum(),(r.fa_win*r.clean_h).sum()/r.clean_h.sum()*100)
M={}
d,e,fe,al=pool(o); M.update(detours=d,events=e,feours=f'{fe:.1f}',alarmours=f'{al:.2f}',rateours=f'{d/e*100:.0f}')
octt=o[o.target!='ROAD']; d2,e2,fe2,al2=pool(octt); M.update(detctt=d2,evctt=e2,fectt=f'{fe2:.2f}',ratectt=f'{d2/e2*100:.0f}')
ro=o[o.target=='ROAD'].iloc[0]; M.update(detroad=int(ro.detected),evroad=int(ro.events),feroad=f'{ro.fe_per_h:.1f}')
M['aurocctt']=f'{np.floor(octt.auroc.min()*1000)/1000:.3f}'
d,e,fe,al=pool(f); M.update(detframe=d,feframe=f'{fe:.1f}',framealarm=f'{al:.0f}',aurocframe=f'{f.auroc.mean():.2f}')
d,e,fe,al=pool(ws); M.update(detwin=d,fewin=f'{fe:.1f}',aurocwin=f'{ws.auroc.mean():.2f}')
d,e,fe,al=pool(tr); M.update(dettim=d,fetim=f'{fe:.1f}')
d,e,fe,al=pool(iff); M.update(detif=d,feif=f'{fe:.1f}',alarmif=f'{al:.0f}')
d,e,fe,al=pool(tc); M.update(dettc=d,fetc=f'{fe:.1f}')
M['hours']='24.3'; M['cleanh']=f'{o.clean_h.sum():.1f}'
open(G+'macros.tex','w').write('\n'.join([r'\newcommand{\M%s}{%s}'%(k,v) for k,v in M.items()])+'\n')
print(M)
# ---- ablation table
B=pd.read_csv(W+'res_ablation.csv')
rowsab=[('CARE (full)',A[A.method=='Ours'].assign(variant='CARE (full)')),
        ('Target-calibrated threshold',A[A.method=='Ours, target-calibrated threshold'].assign(variant='t'))]
for v in ['Without envelope','Timing and bus features only','Payload features only']: rowsab.append((v,B[B.variant==v]))
L=[r'\begin{table}[t]',r'\centering',r'\caption{Ablation (all five targets pooled).}',r'\label{tab:ablation}',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',
   r'\begin{tabular}{lcccc}',r'\toprule',r'Variant & AUROC & Det. & FE/h & Alarm \\',r'\midrule']
for lab,r in rowsab:
    det=int(r.detected.sum()); ev=int(r.events.sum()); fe=r.fe.sum()/r.clean_h.sum(); al=(r.fa_win*r.clean_h).sum()/r.clean_h.sum()*100
    c=[f'{r.auroc.mean():.3f}',f'{det}/{ev}',f'{fe:.1f}',f'{al:.2f}\\%']
    if lab.startswith('CARE'): c=[r'\textbf{'+x+'}' for x in c]
    L.append(lab+' & '+' & '.join(c)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
open(G+'tab_ablation.tex','w').write('\n'.join(L)+'\n')
ne=B[(B.variant=='Without envelope')&(B.target!='ROAD')]; M['noenvctt']=int(ne.detected.sum())
M['timroad']=int(B[(B.variant=='Timing and bus features only')&(B.target=='ROAD')].detected.iloc[0])
M['tcfactor']=f'{float(M["fetc"])/float(M["feours"]):.0f}'
# ---- unseen
U=pd.read_csv(W+'res_unseen.csv'); P=pd.read_csv(W+'pertype_main.csv'); P=P[(P.method=='Ours')&(P.target!='ROAD')]
M.update(unseendet=int(U.detected.sum()),unseenev=int(U.events.sum()),unseenpct=f'{U.detected.sum()/U.events.sum()*100:.0f}',seendet=int(P.detected.sum()))
# ---- masquerade on ROAD
Pr=pd.read_csv(W+'pertype_main.csv'); Pr=Pr[(Pr.method=='Ours')&(Pr.target=='ROAD')&(Pr.type.str.endswith('_masq'))]
M.update(masqdet=int(Pr.detected.sum()),masqev=int(Pr.events.sum()))
# ---- sources
N=pd.read_csv(W+'res_nsrc.csv'); g=N.groupby('k')
M.update(nsrctwo=f'{g.det_rate.mean()[2]*100:.0f}',nsrcthree=f'{g.det_rate.mean()[3]*100:.0f}',nsrcfour=f'{g.det_rate.mean()[4]*100:.0f}',
         fensrctwo=f'{g.fe_per_h.mean()[2]:.1f}',fensrcfour=f'{g.fe_per_h.mean()[4]:.1f}')
# ---- attribution
T=pd.read_csv(W+'res_attrib2.csv'); M.update(attribpct=f'{T.hit.mean()*100:.0f}',attribsingle=f'{T[T.n_att==1].hit.mean()*100:.0f}')
# ---- runtime
rt=open(W+'runtime.log').read(); fps=float(re.search(r'frames/s (\d+)',rt).group(1)); pu=float(re.search(r'predict us/window ([\d.]+)',rt).group(1)); pb=int(re.search(r'profile bytes (\d+)',rt).group(1))
M.update(framesps=f'{fps/1e6:.1f}',predus=f'{pu:.1f}',profilekb=f'{pb/1024:.0f}',speedup=f'{fps/2350:.0f}')
open(G+'macros.tex','w').write('\n'.join([r'\newcommand{\M%s}{%s}'%(k,v) for k,v in M.items()])+'\n')
print(M)
# ---- threshold rules table (all budgets)
import glob as _g
TV=pd.concat([pd.read_csv(f) for f in _g.glob(W+'thr_variants_*.csv')])
TV['S']=TV.S.astype(int)
g=TV.groupby(['rule','S']).agg(det=('detected','sum'),ev=('events','sum'),fe=('fe','sum'),h=('clean_h','sum')).reset_index(); g['feh']=g.fe/g.h
rules=[('pooled q.9995','Pooled, $q=0.9995$ (CARE)'),('pooled q.999','Pooled, $q=0.999$'),('median of per-source q.9995','Median per source, $q=0.9995$'),('median of per-source q.999','Median per source, $q=0.999$')]
L=[r'\begin{table}[t]',r'\centering',r'\caption{Threshold-transfer rules for four commissioning budgets (detected attacks / false episodes per hour, five targets pooled).}',r'\label{tab:thr}',r'\footnotesize',r'\setlength{\tabcolsep}{2.4pt}',
   r'\begin{tabular}{lcccc}',r'\toprule',r'Rule & 1 min & 2 min & 4 min & 8 min \\',r'\midrule']
for k,lab in rules:
    c=[]
    for S in (15,30,60,120):
        r=g[(g.rule==k)&(g.S==S)].iloc[0]; c.append(f'{int(r.det)} / {r.feh:.1f}')
    L.append(lab+' & '+' & '.join(c)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
open(G+'tab_thr.tex','w').write('\n'.join(L)+'\n')

M.update({'impminiat': '54', 'impunk': '17'})
open(G+'macros.tex','w').write('\n'.join([r'\newcommand{\M%s}{%s}'%(k,v) for k,v in M.items()])+'\n')
