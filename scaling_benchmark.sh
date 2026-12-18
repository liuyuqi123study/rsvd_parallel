g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
    -I /usr/include/eigen3 -I ../parlaylib/include \
    scaling_benchmark.cpp -o scaling_bench

for T in 1 2 4 8 16 32 64; do
    PARLAY_NUM_THREADS=$T OMP_NUM_THREADS=$T ./scaling_bench
done | tee scaling_parlay.txt