#!/usr/bin/env bash
# Extra runs for the report: independent seeds and exploration sensitivity.
# Usage (from the project root): bash scripts/run_extra_experiments.sh
set -e
PY=${PY:-"py -3.12"}
mkdir -p results/seeds results/sensitivity
for seed in 8 9; do
  for spec in "ccem_rl cooperative" "cem cooperative" "dqn cooperative"; do
    set -- $spec
    $PY scripts/train_fleet.py --method $1 --mode $2 --seed $seed --name "${1}_${2}_seed${seed}" --out-dir results/seeds
  done
done
for v in 0.3 3.0; do
  $PY scripts/train_fleet.py --method cem --generations 60 --name "cem_sigma${v}" --out-dir results/sensitivity --set sigma_init=$v
done
for v in 0.0 0.3; do
  $PY scripts/train_fleet.py --method cem --generations 60 --name "cem_noise${v}" --out-dir results/sensitivity --set noise_init=$v noise_final=$v
done
for v in 0.1 1.0; do
  $PY scripts/train_fleet.py --method dqn --generations 60 --name "dqn_eps${v}" --out-dir results/sensitivity --set epsilon_start=$v
done
echo ALL DONE
