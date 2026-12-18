#!/usr/bin/env bash
#this is the script for my running program and with specific inputs that we designated
set -euo pipefail

g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
    -I . -I /usr/include/eigen3 -I ../parlaylib/include \
    modified_deepseek.cpp -o final_benchmark_deepseek

for T in 1 2 4 8; do
    echo "============================================================"
    OMP_PLACES=cores OMP_PROC_BIND=close \
    OMP_WAIT_POLICY=PASSIVE \
    PARLAY_NUM_THREADS=$T OMP_NUM_THREADS=$T \
    ./final_benchmark_deepseek
done | tee final_results_deepseek.txt