# CARE: Cross-vehicle intrusion detection on the CAN bus from a few minutes of normal traffic

Code and logged results for the paper

> A. M. Al-madani, X. Ying. *CARE: Cross-vehicle intrusion detection on the CAN bus from a few minutes of normal traffic.* Manuscript, 2026.

CARE protects a new vehicle using only a short commissioning recording of its normal traffic:

1. **Vehicle profile** - every identifier (ID) of the new vehicle is profiled from the commissioning recording: period, jitter,
   Laplace-smoothed bit-flip surprise, seen byte values, constancy, and an envelope of its normal per-window behaviour.
2. **Vehicle-relative windows** - every 0.5-s window is described by how far its IDs exceed their own envelopes
   (15-dimensional vector: maxima of nine per-ID excesses plus six bus features).
3. **Transfer** - a LightGBM classifier trained on labelled attacks of other vehicles is applied in this space; its alarm
   threshold is fixed beforehand by cross-fitting on the source vehicles (pooled 0.9995 quantile of clean source windows).
4. **Explained alarms** - every alarm names the ID responsible.

Evaluation is leave-one-vehicle-out over five vehicles (four of can-train-and-test and the ROAD vehicle).

## Datasets

Both datasets are public and are **not** redistributed here.

| Dataset | Source | Licence | Path |
|---|---|---|---|
| can-train-and-test | DTU figshare 24805533 (v2) | CC BY 4.0 | `raw/ctt.zip` |
| ROAD | Zenodo 10462796 | see provider | `raw/road/` (candump logs) |

`bin_road/meta.json` holds the injection intervals and IDs of the ROAD captures used to label frames.

## Repository layout

| Path | Content |
|---|---|
| `code/csv2bin.c`, `code/candump2bin.c` | Convert can-train-and-test CSV and ROAD candump logs to packed 24-byte frame records |
| `code/convert_ctt.sh` | Conversion of every can-train-and-test capture (deduplicated to 174 captures) into `bin_ctt/<vehicle>/` |
| `code/ctt.py`, `code/feat.py` | Frame record type; vehicle profile, per-ID envelope and window features |
| `code/build_all.py`, `code/build_all_loaders.py`, `code/build_windows.py`, `code/build_road.py` | Window features of every capture for a given commissioning budget |
| `code/build_raw.py`, `code/raw_feats.py` | Vehicle-specific representations used by the baselines |
| `code/models.py`, `code/evalib.py` | Classifier, cross-fitted threshold transfer, event-level metrics |
| `code/run_main.py` | Main leave-one-vehicle-out evaluation |
| `code/run_baselines.py` | Baselines (frame classifier, window statistics, timing rule, Isolation Forest, target-calibrated threshold) |
| `code/run_fair.py`, `code/make_tables_fair.py` | Equal-threshold comparison (all learned detectors use the cross-fitted source threshold) over five seeds; Tables 5 and 6 |
| `code/run_extra.py` | Unseen attack types, number of source vehicles, attribution, runtime |
| `code/run_ablation.py`, `code/thr_variants.py`, `code/run_attrib2.py`, `code/run_budget.sh` | Ablations, threshold rules, attribution, commissioning budget |
| `code/fig_*.py`, `code/make_tables.py`, `code/style.py` | Figures and tables of the paper |
| `code/run_lovo.py`, `code/run_road.py` | Earlier evaluation scripts |
| `work/res_main.csv`, `work/pertype_main.csv` | Logged main results (60-s commissioning budget) |
| `work/res_*.csv`, `work/budget_summary.csv`, `work/thr_variants_*.csv` | Baselines, ablations, unseen types, source vehicles, attribution, budgets |
| `work/fair_s*.csv`, `work/fairtype_s*.csv` | Logged equal-threshold results, one file per seed |
| `work/curves.pkl`, `work/importance.npy` | Operating curves and feature importance |
| `paper/figs/framework_src.tex` | TikZ source of the framework figure |

## Reproduce

Run everything from the repository root.

```
pip install -r requirements.txt
mkdir -p bin && gcc -O2 -o bin/csv2bin code/csv2bin.c && gcc -O2 -o bin/candump2bin code/candump2bin.c
bash code/convert_ctt.sh                     # can-train-and-test -> bin_ctt/
# ROAD: bin/candump2bin < raw/road/<capture>.log > bin_road/<capture>.bin  (names as in bin_road/meta.json)
python code/build_all.py 60                  # window features -> work/win_all_S60.pkl
python code/run_main.py work/win_all_S60.pkl 0.9995 main
python code/run_baselines.py
python code/run_extra.py unseen              # likewise: nsrc, attrib, runtime
python code/run_ablation.py
python code/make_tables.py
for s in 0 1 2 3 4; do python code/run_fair.py $s; done   # seed 0 also fits the frame classifier (about 2 h)
python code/make_tables_fair.py
```

Everything runs on a two-core CPU.

## License

MIT, see LICENSE.
