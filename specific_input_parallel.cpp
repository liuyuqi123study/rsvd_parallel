#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/random.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

//This is the code for our designated inputs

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
// 1. BLAS-3 CholeskyQR2 Orthonormalization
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
// 2. Linear (1T) Kernels & Solvers
// ============================================================================
Eigen::MatrixXd generateGaussianLinear(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    Eigen::MatrixXd Omega(rows, cols);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (Eigen::Index j = 0; j < cols; ++j)
        for (Eigen::Index i = 0; i < rows; ++i)
            Omega(i, j) = dist(rng);
    return Omega;
}

Eigen::MatrixXd countSketchLinear(const SparseRowMat& A_csr, Eigen::Index l, unsigned int seed) {
    const Eigen::Index m = A_csr.rows(), n = A_csr.cols();
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<Eigen::Index> b_dist(0, l - 1);
    std::uniform_int_distribution<int> s_dist(0, 1);

    std::vector<Eigen::Index> h(n);
    std::vector<double> sign(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        h[j] = b_dist(rng);
        sign[j] = s_dist(rng) ? 1.0 : -1.0;
    }

    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    for (Eigen::Index i = 0; i < m; ++i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_ptr[h[it.col()]] += sign[it.col()] * it.value();
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd spmmLinear(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows(), l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_r.noalias() += it.value() * X.row(it.col());
    }
    return Eigen::MatrixXd(Y_row);
}

RSVDResult rsvdDense_Linear(const Eigen::MatrixXd& A, Eigen::Index k, Eigen::Index oversample,
                            int power_iters, unsigned int seed, StageTimes& stats) {
    Eigen::setNbThreads(1);
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A.rows(), n = A.cols(), l = std::min({k + oversample, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Omega = generateGaussianLinear(n, l, seed);
    auto t0 = clock::now();
    stats.sketch_ms += ms(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock::now();
    stats.spmm_ms += ms(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = A * Q_z;
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();
        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock::now();
    stats.svd_ms += ms(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{(Q * svd_B.matrixU()).leftCols(tk), svd_B.singularValues().head(tk), (Q_b * svd_B.matrixV()).leftCols(tk)};
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

RSVDResult rsvdSparse_Linear(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                             Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                             unsigned int seed, StageTimes& stats) {
    Eigen::setNbThreads(1);
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A_csr.rows(), n = A_csr.cols(), l = std::min({sketch_dim, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Y = countSketchLinear(A_csr, l, seed);
    auto t1 = clock::now();
    stats.sketch_ms += ms(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = spmmLinear(AT_csr, Q);
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = spmmLinear(A_csr, Q_z);
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();

        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = spmmLinear(AT_csr, Q);
    auto ts1 = clock::now();
    stats.spmm_ms += ms(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock::now();
    stats.svd_ms += ms(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

// ============================================================================
// 3. OpenMP Kernels & Solvers
// ============================================================================
Eigen::MatrixXd generateGaussianOMP(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    Eigen::MatrixXd Omega(rows, cols);
    #pragma omp parallel
    {
        std::mt19937_64 rng(seed + static_cast<unsigned int>(omp_get_thread_num()) * 1337u);
        std::normal_distribution<double> dist(0.0, 1.0);
        #pragma omp for schedule(static)
        for (Eigen::Index j = 0; j < cols; ++j)
            for (Eigen::Index i = 0; i < rows; ++i)
                Omega(i, j) = dist(rng);
    }
    return Omega;
}

Eigen::MatrixXd countSketchOMP(const SparseRowMat& A_csr, Eigen::Index l, unsigned int seed) {
    const Eigen::Index m = A_csr.rows(), n = A_csr.cols();
    std::vector<Eigen::Index> h(n);
    std::vector<double> sign(n);

    #pragma omp parallel
    {
        std::mt19937_64 rng(seed + static_cast<unsigned int>(omp_get_thread_num()) * 7919u);
        std::uniform_int_distribution<Eigen::Index> b_dist(0, l - 1);
        std::uniform_int_distribution<int> s_dist(0, 1);
        #pragma omp for schedule(static)
        for (Eigen::Index j = 0; j < n; ++j) {
            h[j] = b_dist(rng);
            sign[j] = s_dist(rng) ? 1.0 : -1.0;
        }
    }

    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    #pragma omp parallel for schedule(dynamic, 64)
    for (Eigen::Index i = 0; i < m; ++i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[h[j]] += sign[j] * it.value();
        }
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd spmmOMP(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows(), l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    #pragma omp parallel for schedule(dynamic, 64)
    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_r.noalias() += it.value() * X.row(it.col());
    }
    return Eigen::MatrixXd(Y_row);
}

RSVDResult rsvdDense_OMP(const Eigen::MatrixXd& A, Eigen::Index k, Eigen::Index oversample,
                         int power_iters, unsigned int seed, StageTimes& stats) {
    Eigen::setNbThreads(omp_get_max_threads());
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A.rows(), n = A.cols(), l = std::min({k + oversample, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Omega = generateGaussianOMP(n, l, seed);
    auto t0 = clock::now();
    stats.sketch_ms += ms(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock::now();
    stats.spmm_ms += ms(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = A * Q_z;
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();

        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock::now();
    stats.svd_ms += ms(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

RSVDResult rsvdSparse_OMP(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                          Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                          unsigned int seed, StageTimes& stats) {
    Eigen::setNbThreads(omp_get_max_threads());
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A_csr.rows(), n = A_csr.cols(), l = std::min({sketch_dim, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Y = countSketchOMP(A_csr, l, seed);
    auto t1 = clock::now();
    stats.sketch_ms += ms(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = spmmOMP(AT_csr, Q);
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = spmmOMP(A_csr, Q_z);
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();

        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = spmmOMP(AT_csr, Q);
    auto ts1 = clock::now();
    stats.spmm_ms += ms(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock::now();
    stats.svd_ms += ms(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

// ============================================================================
// 4. ParlayLib Kernels & Solvers (Eigen Isolated to 1 Thread)
// ============================================================================
Eigen::MatrixXd generateGaussianParlay(Eigen::Index rows, Eigen::Index cols, size_t seed) {
    Eigen::MatrixXd Omega(rows, cols);
    parlay::random_generator gen(seed);

    parlay::parallel_for(0, cols, [&](Eigen::Index j) {
        auto col_gen = gen[j];
        std::normal_distribution<double> dist(0.0, 1.0);
        for (Eigen::Index i = 0; i < rows; ++i)
            Omega(i, j) = dist(col_gen);
    });
    return Omega;
}

Eigen::MatrixXd countSketchParlay(const SparseRowMat& A_csr, Eigen::Index l, size_t seed) {
    const Eigen::Index m = A_csr.rows(), n = A_csr.cols();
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

    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[h[j]] += sign[j] * it.value();
        }
    }, 64);
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd spmmParlay(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows(), l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_r.noalias() += it.value() * X.row(it.col());
    }, 64);
    return Eigen::MatrixXd(Y_row);
}

RSVDResult rsvdDense_Parlay(const Eigen::MatrixXd& A, Eigen::Index k, Eigen::Index oversample,
                            int power_iters, size_t seed, StageTimes& stats) {
    Eigen::setNbThreads(1); // Prevent OpenMP pool contention with Parlay workers
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A.rows(), n = A.cols(), l = std::min({k + oversample, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Omega = generateGaussianParlay(n, l, seed);
    auto t0 = clock::now();
    stats.sketch_ms += ms(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock::now();
    stats.spmm_ms += ms(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        auto tp2 = clock::now();
        Y = A * Q_z;
        auto tp3 = clock::now();
        Q = orthonormalizeCholeskyQR2(Y);
        auto tp4 = clock::now();

        stats.spmm_ms += ms(tp0, tp1) + ms(tp2, tp3);
        stats.qr_ms   += ms(tp1, tp2) + ms(tp3, tp4);
    }

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock::now();
    stats.svd_ms += ms(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

RSVDResult rsvdSparse_Parlay(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                             Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                             size_t seed, StageTimes& stats) {
    Eigen::setNbThreads(1);
    using clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const Eigen::Index m = A_csr.rows(), n = A_csr.cols(), l = std::min({sketch_dim, m, n});
    auto t_start = clock::now();

    Eigen::MatrixXd Y = countSketchParlay(A_csr, l, seed);
    auto t1 = clock::now();
    stats.sketch_ms += ms(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);
    auto t2 = clock::now();
    stats.qr_ms += ms(t1, t2);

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

    auto ts0 = clock::now();
    Eigen::MatrixXd BT = spmmParlay(AT_csr, Q);
    auto ts1 = clock::now();
    stats.spmm_ms += ms(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock::now();
    stats.svd_ms += ms(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms(t_start, clock::now());
    return res;
}

// ============================================================================
// 5. Helpers, Warmup & Reporting
// ============================================================================
double computeSparseRelError(const SparseRowMat& A_csr, const RSVDResult& res) {
    double norm_A_sq = A_csr.squaredNorm();
    if (norm_A_sq == 0.0) return 0.0;
    Eigen::MatrixXd AV = spmmParlay(A_csr, res.V);
    double cross = 0.0;
    for (Eigen::Index i = 0; i < res.S.size(); ++i)
        cross += res.S(i) * res.U.col(i).dot(AV.col(i));
    return std::sqrt(std::max(0.0, norm_A_sq - 2.0 * cross + res.S.squaredNorm())) / std::sqrt(norm_A_sq);
}

void warmupPools() {
    Eigen::MatrixXd W = Eigen::MatrixXd::Random(1024, 1024);
    StageTimes dummy;
    volatile auto r1 = rsvdDense_Linear(W, 10, 5, 1, 1, dummy);
    volatile auto r2 = rsvdDense_OMP(W, 10, 5, 1, 1, dummy);
    volatile auto r3 = rsvdDense_Parlay(W, 10, 5, 1, 1, dummy);
}

StageTimes avgTimes(const StageTimes& s, int trials) {
    return {s.sketch_ms / trials, s.spmm_ms / trials, s.qr_ms / trials, s.svd_ms / trials, s.total_ms / trials};
}

void printRow(const std::string& label, const StageTimes& t, double base_ms, double rel_err, double ortho_err) {
    std::cout << std::left << std::setw(28) << label
              << " | Total: " << std::fixed << std::setprecision(2) << std::setw(7) << t.total_ms << " ms"
              << " (" << std::setw(4) << (base_ms / t.total_ms) << "x)"
              << " [Sketch: " << std::setw(6) << t.sketch_ms
              << " | SpMM/GEMM: " << std::setw(7) << t.spmm_ms
              << " | CholQR2: " << std::setw(6) << t.qr_ms
              << " | SmallSVD: " << std::setw(6) << t.svd_ms << "]"
              << " | Err: " << std::scientific << std::setprecision(2) << rel_err
              << " | Ortho: " << ortho_err << "\n";
}

// ============================================================================
// 6. Main Benchmark (Your Exact Anchor Workloads)
// ============================================================================
int main() {
    warmupPools();

    std::cout << "Workers -> Linear: 1 | OpenMP: " << omp_get_max_threads()
              << " | ParlayLib: " << parlay::num_workers() << "\n";
    std::cout << std::string(138, '=') << "\n";

    // --- 1. Dense Benchmark: 6000 x 4000, k=40, oversample=10, q=2 ---
    const Eigen::Index dm = 6000, dn = 4000, dk = 40, d_ov = 10;
    const int d_q = 2, d_trials = 3;
    Eigen::MatrixXd A_dense = Eigen::MatrixXd::Random(dm, dn);
    const double norm_Ad = A_dense.norm();

    StageTimes d_lin_t, d_omp_t, d_par_t;
    RSVDResult d_lin_r, d_omp_r, d_par_r;

    for (int t = 0; t < d_trials; ++t) {
        d_lin_r = rsvdDense_Linear(A_dense, dk, d_ov, d_q, 100 + t, d_lin_t);
        d_omp_r = rsvdDense_OMP(A_dense, dk, d_ov, d_q, 100 + t, d_omp_t);
        d_par_r = rsvdDense_Parlay(A_dense, dk, d_ov, d_q, 100 + t, d_par_t);
    }

    auto dl = avgTimes(d_lin_t, d_trials);
    auto do_t = avgTimes(d_omp_t, d_trials);
    auto dp = avgTimes(d_par_t, d_trials);

    auto dense_err = [&](const RSVDResult& r) {
        return (A_dense - r.U * r.S.asDiagonal() * r.V.transpose()).norm() / norm_Ad;
    };
    auto ortho_err = [&](const RSVDResult& r, Eigen::Index k) {
        return (r.U.transpose() * r.U - Eigen::MatrixXd::Identity(k, k)).norm();
    };

    std::cout << "Dense (6000x4000, k=40, q=2)\n";
    printRow("  Linear (1T)", dl, dl.total_ms, dense_err(d_lin_r), ortho_err(d_lin_r, dk));
    printRow("  OpenMP",      do_t, dl.total_ms, dense_err(d_omp_r), ortho_err(d_omp_r, dk));
    printRow("  ParlayLib",   dp, dl.total_ms, dense_err(d_par_r), ortho_err(d_par_r, dk));
    std::cout << std::string(138, '-') << "\n";

    // --- 2. Sparse Benchmark: 100k x 80k, nnz ~ 5M, k=25, sketch=50, q=1 ---
    const Eigen::Index sm = 100000, sn = 80000, sk = 25, s_l = 50;
    const int s_q = 1, s_trials = 5;

    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(5000000);
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<Eigen::Index> r_dist(0, sm - 1), c_dist(0, sn - 1);
    std::normal_distribution<double> v_dist(0.0, 1.0);
    for (int idx = 0; idx < 5000000; ++idx)
        trips.emplace_back(r_dist(rng), c_dist(rng), v_dist(rng));

    SparseRowMat A_csr(sm, sn);
    A_csr.setFromTriplets(trips.begin(), trips.end());
    A_csr.makeCompressed();
    SparseRowMat AT_csr = A_csr.transpose();

    StageTimes s_lin_t, s_omp_t, s_par_t;
    RSVDResult s_lin_r, s_omp_r, s_par_r;

    for (int t = 0; t < s_trials; ++t) {
        s_lin_r = rsvdSparse_Linear(A_csr, AT_csr, sk, s_l, s_q, 100 + t, s_lin_t);
        s_omp_r = rsvdSparse_OMP(A_csr, AT_csr, sk, s_l, s_q, 100 + t, s_omp_t);
        s_par_r = rsvdSparse_Parlay(A_csr, AT_csr, sk, s_l, s_q, 100 + t, s_par_t);
    }

    auto sl = avgTimes(s_lin_t, s_trials);
    auto so = avgTimes(s_omp_t, s_trials);
    auto sp = avgTimes(s_par_t, s_trials);

    std::cout << "Sparse (100k x 80k, nnz=" << A_csr.nonZeros() << ", k=25, q=1)\n";
    printRow("  Linear (1T)", sl, sl.total_ms, computeSparseRelError(A_csr, s_lin_r), ortho_err(s_lin_r, sk));
    printRow("  OpenMP",      so, sl.total_ms, computeSparseRelError(A_csr, s_omp_r), ortho_err(s_omp_r, sk));
    printRow("  ParlayLib",   sp, sl.total_ms, computeSparseRelError(A_csr, s_par_r), ortho_err(s_par_r, sk));

    return 0;
}