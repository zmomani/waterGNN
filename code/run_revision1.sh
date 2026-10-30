#!/bin/bash
# Revision step 1: re-score every detection experiment with the capped mute (10_detect_regimes.py,
# --mute-caps) and record the share of each score that comes from leaks carried over from 2018.
# Results are written as results/detection_V1_<set>_<residual>_<condition>.json, where
#   set       tuned (final GNN) or hide (original configuration)
#   residual  normal (adopted) or hidden (the disagreement residual)
#   condition E1, E2, E3, S24, S72, drop6_S48_s{0,1,2}, drop6_CWS_s{0,1,2}
# Finished steps are skipped, so the script can be restarted.
cd "$(dirname "$0")"; R=../results; export OMP_NUM_THREADS=2
S="--ref intermittent_S48_noleak --val intermittent_S48_leaks"; C="--ref continuous_CWS_noleak --val continuous_CWS_leaks"
d(){  # name, then arguments
  n=$1; shift
  [ -f $R/detection_$n.json ] && grep -q '"Ridge"' $R/detection_$n.json || python3 10_detect_regimes.py --name $n "$@" > $R/detect_$n.log 2>&1
  grep -q '"MLP"' $R/detection_$n.json 2>/dev/null || python3 10_detect_regimes.py --name $n "$@" --only MLP >> $R/detect_$n.log 2>&1
}
for set in tuned hide; do for res in normal hidden; do
  P="V1_${set}_${res}"; RS="--residual $res"
  d ${P}_E3  --tag s48_$set $S $RS --test intermittent_S48_leaks
  d ${P}_E1  --tag cws_$set $C $RS --test continuous_CWS_leaks
  d ${P}_E2  --tag cws_$set $C $RS --test intermittent_S48_leaks
  d ${P}_S24 --tag s48_$set $S $RS --test intermittent_S24_leaks
  d ${P}_S72 --tag s48_$set $S $RS --test intermittent_S72_leaks
  for sd in 0 1 2; do
    d ${P}_drop6_S48_s$sd --tag s48_$set $S $RS --test intermittent_S48_leaks --drop 6 --drop-seed $sd
    d ${P}_drop6_CWS_s$sd --tag cws_$set $C $RS --test continuous_CWS_leaks  --drop 6 --drop-seed $sd
  done
done; done
echo REVISION1 DONE
