"""Tables for the equal-threshold, multi-seed revision (reads work/fair_s*.csv written by run_fair.py).
gen/tab_main.tex: seed 0 (the reported run), with the frame classifier at both thresholds.
gen/tab_seeds.tex: pooled results over all seeds (mean, SD, range).
gen/macros_fair.tex: numbers quoted in the text."""
import glob, re
import numpy as np, pandas as pd
W = 'work/'; G = 'paper/gen/'
F = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W + 'fair_s[0-9].csv'))])
SEEDS = sorted(F.seed.unique())
VEH = ['Impala', 'Silverado', 'Traverse', 'Forester', 'ROAD']
ME = [('CARE', r'\textbf{CARE}'), ('CARE, target threshold', 'CARE, target threshold'),
      ('Frame classifier, threshold 0.5', 'Frame classifier, threshold 0.5'),
      ('Frame classifier, cross-fitted threshold', 'Frame classifier, cross-fitted thr.'),
      ('Window statistics', 'Window statistics'), ('Timing envelope rule', 'Timing envelope rule'),
      ('Isolation Forest', 'Isolation Forest')]


def pool(r):
    return (int(r.detected.sum()), int(r.events.sum()), r.fe.sum() / r.clean_h.sum(),
            (r.fa_win * r.clean_h).sum() / r.clean_h.sum() * 100, r.auroc.mean())


A = F[F.seed == 0]
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Leave-one-vehicle-out results (seed 0; Table~\ref{tab:seeds} gives all seeds). Det.: attacks detected; FE/h: false-alarm episodes per hour of clean traffic; Alarm: share of clean time in alarm. The learned detectors use the same cross-fitted source threshold; the frame classifier is also shown at its default threshold of 0.5.}',
     r'\label{tab:main}', r'\footnotesize', r'\setlength{\tabcolsep}{2.4pt}', r'\begin{tabular}{l' + 'cccc' * 3 + '}', r'\toprule']


def block(vs):
    out = [' & ' + ' & '.join([r'\multicolumn{4}{c}{%s}' % v for v in vs]) + r' \\',
           ' '.join([r'\cmidrule(lr){%d-%d}' % (2 + 4 * i, 5 + 4 * i) for i in range(len(vs))]),
           'Method & ' + ' & '.join(['AUROC & Det. & FE/h & Alarm'] * len(vs)) + r' \\', r'\midrule']
    for k, lab in ME:
        cells = []
        for v in vs:
            if v == 'All':
                d, e, fe, al, au = pool(A[A.method == k])
                cells += [f'{au:.3f}', f'{d}/{e}', f'{fe:.1f}', f'{al:.1f}\\%']
            else:
                r = A[(A.method == k) & (A.target == v)].iloc[0]
                cells += [f'{r.auroc:.3f}', f'{int(r.detected)}/{int(r.events)}', f'{r.fe_per_h:.1f}', f'{r.fa_win * 100:.1f}\\%']
        if k == 'CARE': cells = [r'\textbf{' + c + '}' for c in cells]
        out.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    return out


L += block(VEH[:3]) + [r'\midrule'] + block(VEH[3:] + ['All']) + [
    r'\bottomrule', r'\end{tabular}',
    r'\\[2pt]\parbox{\textwidth}{\footnotesize All: AUROC averaged over vehicles; detections, false episodes and alarm time pooled over the %.1f~h of clean test traffic of the five targets.}' % A[A.method == 'CARE'].clean_h.sum(),
    r'\end{table*}']
open(G + 'tab_main.tex', 'w').write('\n'.join(L) + '\n')

# ---- all seeds, pooled over the five targets
S = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Pooled results over the five targets for %d random seeds of the learned models: mean, standard deviation and range. The timing envelope rule is deterministic; the frame classifier was run for seed 0 only.}' % len(SEEDS),
     r'\label{tab:seeds}', r'\footnotesize', r'\setlength{\tabcolsep}{2.2pt}',
     r'\begin{tabular}{lccc}', r'\toprule', r'Method & Detected (of %d) & FE/h & Alarm (\%%) \\' % pool(A[A.method == 'CARE'])[1], r'\midrule']
M = {}
for k, lab in ME:
    rs = [pool(F[(F.method == k) & (F.seed == s)]) for s in SEEDS if ((F.method == k) & (F.seed == s)).any()]
    if not rs: continue
    d = np.array([r[0] for r in rs]); fe = np.array([r[2] for r in rs]); al = np.array([r[3] for r in rs])
    def f(x, p, ip=None):
        if len(x) == 1 or x.std() == 0: return f'{x[0]:.{p}f}' if ip is None else f'{int(x[0])}'
        lo, hi = (f'{int(x.min())}', f'{int(x.max())}') if ip else (f'{x.min():.{p}f}', f'{x.max():.{p}f}')
        return f'{x.mean():.{p}f} $\\pm$ {x.std(ddof=1):.{p}f} [{lo}, {hi}]'
    row = [lab, f(d, 1, True), f(fe, 1), f(al, 2)]
    if k == 'CARE': row = [lab] + [r'\textbf{' + c + '}' for c in row[1:]]
    S.append(' & '.join(row) + r' \\')
    tag = re.sub('[^a-z]', '', k.lower())[:12]
    M[f'seed{tag}detmin'], M[f'seed{tag}detmax'] = int(d.min()), int(d.max())
    M[f'seed{tag}detmean'] = f'{d.mean():.1f}'
    M[f'seed{tag}femin'], M[f'seed{tag}femax'] = f'{fe.min():.1f}', f'{fe.max():.1f}'
S += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
open(G + 'tab_seeds.tex', 'w').write('\n'.join(S) + '\n')
fx = pool(A[A.method == 'Frame classifier, cross-fitted threshold'])
c = F[F.method == 'CARE']
for nm, sub in (('all', c), ('ctt', c[c.target != 'ROAD'])):
    g = [pool(sub[sub.seed == s]) for s in SEEDS]
    d = np.array([x[0] for x in g]); fe = np.array([x[2] for x in g])
    M[f'mean{nm}det'] = f'{d.mean():.0f}'; M[f'min{nm}det'] = int(d.min()); M[f'max{nm}det'] = int(d.max())
    M[f'mean{nm}fe'] = f'{fe.mean():.1f}' if nm == 'all' else f'{fe.mean():.2f}'
M.update(nseeds=len(SEEDS), detframecf=fx[0], feframecf=f'{fx[2]:.1f}')
open(G + 'macros_fair.tex', 'w').write('\n'.join([r'\newcommand{\M%s}{%s}' % (k, v) for k, v in M.items()]) + '\n')
print(open(G + 'tab_seeds.tex').read()); print(M)
