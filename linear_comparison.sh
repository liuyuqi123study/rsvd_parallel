g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
    -I . -I /usr/include/eigen3 -I ../parlaylib/include \
    linear_comparison.cpp -o linear_vs_omp_vs_parlay

for T in 1 2 4 8; do
    echo "================ THREADS = $T ================"
    OMP_PLACES=cores OMP_PROC_BIND=close PARLAY_NUM_THREADS=$T OMP_NUM_THREADS=$T ./linear_vs_omp_vs_parlay
done > benchmark_results.txt