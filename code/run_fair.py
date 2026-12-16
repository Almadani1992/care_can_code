"""Equal-threshold, multi-seed re-evaluation for the revision.
Every learned detector (CARE, window statistics, frame classifier) gets the same cross-fitted source threshold
(quantile QT of the clean-window scores of each source vehicle, scored by a model trained on the other sources).
Usage: run_fair.py <seed> [targets...]   -> work/fair_s<seed>.csv, work/fairtype_s<seed>.csv"""
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb, warnings, time; warnings.filterwarnings('ignore')
sys.path.insert(0, 'code')
from evalib import *; from models import *; from raw_feats import *; from feat import W, FEATS
import build_all_loaders as L
from sklearn.ensemble import IsolationForest

SEED = int(sys.argv[1]); QT = 0.9995
R = pickle.load(open('work/win_all_S60.pkl', 'rb')); VEH = list(R)
only = sys.argv[2:] or VEH
RAW = {v: pickle.load(open(f'work/raw_{v}.pkl', 'rb')) for v in VEH}
RA = {v: dict(caps=[dict(c, X=RAW[v][c['name']]['A']) for c in caps_of(R, v, excl_types=SYN)]) for v in VEH}
g = lambda X, y: gbm(X, y, seed=SEED)


def frame_model(vs):
    Xf = np.vstack([RAW[v][n]['frames_train'][0] for v in vs for n in RAW[v]])
    yf = np.concatenate([RAW[v][n]['frames_train'][1] for v in vs for n in RAW[v]])
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2).fit(
        Xf, yf, sample_weight=np.where(yf == 1, 0.5 / yf.mean(), 0.5 / (1 - yf.mean())))


def frame_window_scores(mf, v, names):
    """max frame probability per 0.5-s window, for the named captures of vehicle v (commissioning part removed)"""
    out = {}; S = R[v]['S']
    for n, ty, ld in L.SPEC[v]():
        if n not in names: continue
        a = ld()
        if n in R[v]['commissioning']: a = a[a['ts'] >= a['ts'][0] + S]
        p = mf.predict_proba(frame_feats(a))[:, 1]; w = ((a['ts'] - a['ts'][0]) // W).astype(np.int64)
        sw = np.zeros(int(w.max()) + 1); np.maximum.at(sw, w, p); out[n] = sw
    return out


rows, per = [], []
for tv in only:
    t = time.time(); src = [v for v in VEH if v != tv]; caps = caps_of(R, tv, excl_types=SYN); res = {}
    C = np.vstack([c['X'] for c in R[tv]['caps'] if c['type'] == 'calibration'])
    # CARE
    m = g(np.vstack([stack(R, v)[0] for v in src]), np.concatenate([stack(R, v)[1] for v in src]))
    sc = [m.predict_proba(c['X'])[:, 1] for c in caps]
    res['CARE'] = (evaluate(caps, sc, transfer_threshold(R, src, QT, fit=g)), sc)
    res['CARE, target threshold'] = (evaluate(caps, sc, m.predict_proba(C)[:, 1].max()), sc)
    # window statistics (absolute features), cross-fitted threshold
    ma = g(np.vstack([stack(RA, v)[0] for v in src]), np.concatenate([stack(RA, v)[1] for v in src]))
    sa = [ma.predict_proba(RAW[tv][c['name']]['A'])[:, 1] for c in caps]
    res['Window statistics'] = (evaluate(caps, sa, transfer_threshold(RA, src, QT, fit=g)), sa)
    # frame classifier: fixed 0.5 (as before) and the same cross-fitted threshold as CARE
    names = {c['name'] for c in caps}
    if SEED == 0:  # frame classifier (five frame-level fits per target) only for seed 0
      mf = frame_model(src); sf = frame_window_scores(mf, tv, names)
      s2 = [sf[c['name']] for c in caps]
      pool = []
      for v in src:
        mv = frame_model([u for u in src if u != v])
        cv = caps_of(R, v, excl_types=SYN); sv = frame_window_scores(mv, v, {c['name'] for c in cv})
        for c in cv:
            mk = clean_mask(c['y']); s = sv[c['name']]
            n = min(len(s), len(mk)); s, mk = s[:n], mk[:n]
            if mk.any(): pool.append(s[mk])
      res['Frame classifier, threshold 0.5'] = (evaluate(caps, s2, 0.5), s2)
      res['Frame classifier, cross-fitted threshold'] = (evaluate(caps, s2, np.quantile(np.concatenate(pool), QT)), s2)
    # unsupervised / rule baselines calibrated on the target commissioning data
    f = IsolationForest(n_estimators=200, random_state=SEED).fit(C); s3 = [-f.score_samples(c['X']) for c in caps]
    res['Isolation Forest'] = (evaluate(caps, s3, -f.score_samples(C).max()), s3)
    J = [FEATS.index(k) for k in ('cnt_ratio', 'minIAT_ratio', 'iat_dev', 'unk_frames', 'unk_ids')]
    mx = np.maximum(C[:, J].max(0), 1e-3); s4 = [(c['X'][:, J] / mx).max(1) for c in caps]
    res['Timing envelope rule'] = (evaluate(caps, s4, 1.0), s4)
    for k, (o, s) in res.items():
        rows.append(dict(seed=SEED, target=tv, method=k, **{q: o[q] for q in ('auroc', 'auprc', 'events', 'detected', 'delay_med', 'fe', 'fe_per_h', 'fa_win', 'clean_h')}))
        for ty, (d, nn) in o['per_type'].items(): per.append(dict(seed=SEED, target=tv, method=k, type=ty, detected=d, events=nn))
        print(f"s{SEED} {tv:9s} {k:42s} AUROC={o['auroc']:.3f} det={o['detected']}/{o['events']} FE/h={o['fe_per_h']:.2f} alarm={o['fa_win']:.4f}", flush=True)
    print('  ', round(time.time() - t), 's', flush=True)
    tag = '' if only == VEH else '_' + '_'.join(only)
    pd.DataFrame(rows).to_csv(f'work/fair_s{SEED}{tag}.csv', index=False)
    pd.DataFrame(per).to_csv(f'work/fairtype_s{SEED}{tag}.csv', index=False)
