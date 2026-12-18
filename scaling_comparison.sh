g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
    -I . -I /usr/include/eigen3 -I ../parlaylib/include \
    scaling_comparison.cpp -o omp_baseline_vs_parlay

for T in 1 2 4 8; do
    echo ">>> THREADS = $T <<<"
    OMP_PLACES=cores OMP_PROC_BIND=close PARLAY_NUM_THREADS=$T OMP_NUM_THREADS=$T ./omp_baseline_vs_parlay
done