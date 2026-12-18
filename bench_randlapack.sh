# this is the code for randlapack
g++ -std=c++20 -O3 -march=native -fopenmp -pthread \
    -I . -I /usr/include/eigen3 \
    -I $HOME/libs/install/include \
    -I $HOME/libs/random123/include \
    -I "$HOME/libs/install/include/RandLAPACK" \
    -I "$HOME/libs/install/include/RandLAPACK/misc" \
    -I "$HOME/libs/install/include/RandLAPACK/linops" \
    -I "$HOME/libs/install/include/RandLAPACK/drivers" \
    -I "$HOME/libs/install/include/RandLAPACK/comps" \
    bench_randlapack.cpp \
    -L $HOME/libs/install/lib -L $HOME/libs/install/lib64 \
    -llapackpp -lblaspp -lopenblas -lgomp \
    -Wl,-rpath,$HOME/libs/install/lib:$HOME/libs/install/lib64 \
    -o bench_randlapack

for T in 1 ; do
    echo ">>> THREADS = $T <<<"
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T ./bench_randlapack
done