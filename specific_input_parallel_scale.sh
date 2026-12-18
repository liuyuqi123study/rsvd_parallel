#!/usr/bin/env bash
#this is the script for my running program and with specific inputs that we designated
set -euo pipefail

g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
    -I . -I /usr/include/eigen3 -I ../parlaylib/include \
    specific_input_parallel.cpp -o final_benchmark

for T in 1 2 4 8 do
    echo "============================================================"
    OMP_PLACES=cores OMP_PROC_BIND=close \
    PARLAY_NUM_THREADS=$T OMP_NUM_THREADS=$T \
    ./final_benchmark
done | tee final_results.txt