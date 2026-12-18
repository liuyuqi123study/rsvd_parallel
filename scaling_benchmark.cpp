#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/random.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <vector>
//let's see the actual performance with parlaylib
using SparseRowMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using RowMatrixXd  = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

struct StageTimes {
    double sketch_ms = 0.0;
    double spmm_ms   = 0.0;
    double qr_ms     = 0.0;
    double svd_ms    = 0.0;
    double total_ms  = 0.0;
};

// ============================================================================
// 1. BLAS-3 CholeskyQR2
// ============================================================================
Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    Eigen::MatrixXd Q1 = chol1.matrixL().solve(Y.transpose()).transpose();

    Eigen::MatrixXd G2 = Eigen::MatrixXd::Zero(l, l);
    G2.selfadjointView<Eigen::Lower>().rankUpdate(Q1.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol2(G2);
    if (chol2.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    return chol2.matrixL().solve(Q1.transpose()).transpose();
}

// ============================================================================
// 2. Cache-Aligned Row-Major CountSketch & SpMM (Zero False Sharing)
// ============================================================================
Eigen::MatrixXd countSketchParlay(const SparseRowMat& A_csr,
                                  const std::vector<Eigen::Index>& h,
                                  const std::vector<double>& sign,
                                  Eigen::Index l) {
    const Eigen::Index m = A_csr.rows();
    // Row-major accumulator eliminates cross-thread cache-line false sharing
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[h[j]] += sign[j] * it.value();
        }
    }, /*granularity=*/64);

    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd spmmParlay(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_r.noalias() += it.value() * X.row(it.col());
        }
    }, /*granularity=*/64);

    return Eigen::MatrixXd(Y_row);
}

// ============================================================================
// 3. Sparse rSVD with O(l^3) Tiny-SVD Projection (No O(l^2 n) BDCSVD Bottleneck)
// ============================================================================
RSVDResult randomizedSVD_SparseFast(const SparseRowMat& A_csr,
                                    const SparseRowMat& AT_csr,
                                    Eigen::Index target_rank,
                                    Eigen::Index sketch_dim,
                                    int power_iters,
                                    size_t seed,
                                    StageTimes& stats) {
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({sketch_dim, m, n});

    auto t_start = clock::now();

    // Hash tables (tiny O(n) setup)
    parlay::random_generator gen(seed);
    std::vector<Eigen::Index> h(n);
    std::vector<double> sign(n);
    parlay::parallel_for(0, n, [&](Eigen::Index j) {
        auto col_gen = gen[j];
        std::uniform_int_distribution<Eigen::Index> b_dist(0, l - 1);
        std::uniform_int_distribution<int> s_dist(0, 1);
        h[j] = b_dist(col_gen);
        sign[j] = s_dist(col_gen) ? 1.0 : -1.0;
    }, 512);

    // Stage 1: Parallel CountSketch
    auto t0 = clock::now();
    Eigen::MatrixXd Y = countSketchParlay(A_csr, h, sign, l);
    auto t1 = clock::now();
    stats.sketch_ms += ms(t0, t1);

    // Stage 2: CholeskyQR2
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    // Stage 3: Power iterations
    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = spmmParlay(AT_csr, Q);
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = spmmParlay(A_csr, Q_z);
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();

        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    // Stage 4: Fast Small-SVD via B^T = A^T * Q (n x l) -> QR(B^T) = Q_b * R_b -> SVD(R_b^T) is (l x l)!
    auto ts0 = clock::now();
    Eigen::MatrixXd BT = spmmParlay(AT_csr, Q); // n x l (parallel)
    auto ts1 = clock::now();
    stats.spmm_ms += ms(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT); // n x l (BLAS-3)
    Eigen::MatrixXd R_bT = Q_b.transpose() * BT;         // l x l (tiny!)
    Eigen::BDCSVD<Eigen::MatrixXd> svd_small(R_bT.transpose(), Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock::now();
    stats.svd_ms += ms(ts1, ts2);

    const Eigen::Index k = std::min(target_rank, l);
    RSVDResult res{
        (Q * svd_small.matrixU()).leftCols(k),
        svd_small.singularValues().head(k),
        (Q_b * svd_small.matrixV()).leftCols(k)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

// ============================================================================
// 4. Dense OpenMP Baseline (Larger Size to Show Multi-Core GEMM Scaling)
// ============================================================================
RSVDResult randomizedSVD_DenseOMP(const Eigen::MatrixXd& A,
                                  Eigen::Index target_rank,
                                  Eigen::Index oversample,
                                  int power_iters,
                                  unsigned int seed) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega(n, l);
    #pragma omp parallel
    {
        std::mt19937_64 rng(seed + static_cast<unsigned int>(omp_get_thread_num()) * 1337u);
        std::normal_distribution<double> dist(0.0, 1.0);
        #pragma omp for schedule(static)
        for (Eigen::Index j = 0; j < l; ++j)
            for (Eigen::Index i = 0; i < n; ++i)
                Omega(i, j) = dist(rng);
    }

    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

    // Also use tiny l x l SVD here so BDCSVD doesn't bottleneck dense scaling
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        (Q_b * svd_B.matrixV()).leftCols(k)
    };
}

int main() {
    std::cout << "Workers -> Parlay: " << parlay::num_workers()
              << " | OpenMP: " << omp_get_max_threads() << "\n";

    // 1. Dense scaling test (6000 x 4000, k=40)
    const Eigen::Index dm = 6000, dn = 4000, dk = 40;
    Eigen::MatrixXd A_dense = Eigen::MatrixXd::Random(dm, dn);

    volatile auto w_d = randomizedSVD_DenseOMP(A_dense, dk, 10, 2, 1); // warmup
    double dense_ms = 0.0;
    for (int t = 0; t < 3; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        volatile auto r = randomizedSVD_DenseOMP(A_dense, dk, 10, 2, 10 + t);
        dense_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::cout << "Dense (6000x4000, k=40, q=2) Avg Time: "
              << std::fixed << std::setprecision(2) << (dense_ms / 3.0) << " ms\n";

    // 2. Sparse scaling test (100,000 x 80,000, ~5M non-zeros, k=25)
    const Eigen::Index sm = 100000, sn = 80000, sk = 25;
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(5000000);
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<Eigen::Index> r_dist(0, sm - 1), c_dist(0, sn - 1);
    std::normal_distribution<double> v_dist(0.0, 1.0);
    for (int idx = 0; idx < 5000000; ++idx) {
        trips.emplace_back(r_dist(rng), c_dist(rng), v_dist(rng));
    }
    SparseRowMat A_csr(sm, sn);
    A_csr.setFromTriplets(trips.begin(), trips.end());
    A_csr.makeCompressed();
    SparseRowMat AT_csr = A_csr.transpose();

    StageTimes dummy;
    volatile auto w_s = randomizedSVD_SparseFast(A_csr, AT_csr, sk, 2 * sk, 1, 1, dummy); // warmup

    StageTimes avg;
    const int trials = 5;
    for (int t = 0; t < trials; ++t) {
        volatile auto r = randomizedSVD_SparseFast(A_csr, AT_csr, sk, 2 * sk, 1, 100 + t, avg);
    }
    std::cout << "Sparse (100k x 80k, nnz=" << A_csr.nonZeros() << ", k=25, q=1) Avg Total: "
              << (avg.total_ms / trials) << " ms  "
              << "[Sketch: " << (avg.sketch_ms / trials)
              << " | SpMM: " << (avg.spmm_ms / trials)
              << " | CholQR2: " << (avg.qr_ms / trials)
              << " | SmallSVD: " << (avg.svd_ms / trials) << "]\n\n";

    return 0;
}