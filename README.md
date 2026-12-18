so we have to first run 
# The baseline on openmp
g++ -O3 -march=native -fopenmp     -I /usr/include/eigen3 -I /usr/include/cblas -I /usr/include/eigen3/Eigen/src/misc  randsvd.cpp -lopenblaso -o test_rsvd

and then we want to run experiments based on the changed nvidia code
# The baseline on BLAS3
g++ -03 -march=native -fopenmp     -I /usr/include/eigen3 -I /usr/include/cblas -I /usr/include/eigen3/Eigen/src/misc  randsvd_nvidia.cpp -lopenblaso -o test_rsvd_nvidia

# The baseline on BLAS3 + CholeskyQR2
g++ -03 -march=native -fopenmp     -I /usr/include/eigen3 -I /usr/include/cblas -I /usr/include/eigen3/Eigen/src/misc  randsvd_qr2.cpp -lopenblaso -o test_rsvd_nvidia_qr2

# The baseline on BLAS3 + CholeskyQR2 +CountSketch with dense input matrices

g++ -O3 -march=native -fopenmp     -I /usr/include/eigen3 -I /usr/include/cblas -I /usr/include/eigen3/Eigen/src/misc  benchmark.cpp -lopenblaso -o test_rsvd_nvidia_qr2_countsketch_baseline

# the baseline on BLAS3 + CholeskyQR2 + CountSketch with dense input matrices and parlaylib

g++ -std=c++17 -O3 -march=native -fopenmp  -pthread \   
 -I /usr/include/eigen3 \
 -I ../parlaylib/include \
 -I /usr/include/cblas \
 -I /usr/include/eigen3/Eigen/src/misc \
  randsvd_parlaylib.cpp \
  -lopenblaso -o test_rsvd_nvidia_qr2_countsketch_parlaylib# rsvd_parallel
