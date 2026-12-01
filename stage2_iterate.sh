#!/bin/bash

for scenario in ancestry_dependent  locus_varying  nonlinear_link  shared_effects;
do
    for i in 0 1 2 3 4 5 6 7 8 9;
    do 
        python stage2_baselines.py data/shared_effects --scores "results/stage1/${scenario}/rep_0${i}/target_scores.csv" --out outputs/stage2_fitted_scores 
    done 
done
