cd .
for S in 15 30 120; do
  python3 code/build_all.py $S work/win_all_S$S.pkl > /dev/null
  python3 code/run_main.py work/win_all_S$S.pkl 0.9995 S$S > work/budget_S$S.log 2>&1
  rm -f work/scores_S${S}_*.pkl
done
