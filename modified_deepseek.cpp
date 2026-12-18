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
    int cholqr_fallbacks = 0;   // FIX #4: track HouseholderQR fallbacks
};

// FIX #3: RAII guard so Eigen::setNbThreads is always restored.
struct ScopedEigenThreads {
    int prev;
    explicit ScopedEigenThreads(int n) : prev(Eigen::nbThreads()) { Eigen::setNbThreads(n); }
    ~ScopedEigenThreads() { Eigen::setNbThreads(prev); }
};

// ============================================================================
// 0. Shared RNG primitives (FIX #2: identical sketch across all backends)
// ============================================================================
Eigen::MatrixXd generateGaussianRef(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    Eigen::MatrixXd Omega(rows, cols);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (Eigen::Index j = 0; j < cols; ++j)
        for (Eigen::Index i = 0; i < rows; ++i)
            Omega(i, j) = dist(rng);
    return Omega;
}

struct CountSketchHash {
    std::vector<Eigen::Index> h;
    std::vector<double> sign;
};

CountSketchHash buildCountSketchHash(Eigen::Index n, Eigen::Index l, unsigned int seed) {
    CountSketchHash hs;
    hs.h.resize(n);
    hs.sign.resize(n);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<Eigen::Index> b_dist(0, l - 1);
    std::uniform_int_distribution<int> s_dist(0, 1);
    for (Eigen::Index j = 0; j < n; ++j) {
        hs.h[j] = b_dist(rng);
        hs.sign[j] = s_dist(rng) ? 1.0 : -1.0;
    }
    return hs;
}

// ============================================================================
// 1. BLAS-3 CholeskyQR2 Orthonormalization (FIX #4: thin-Q, count fallbacks)
// ============================================================================
Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y, int& fallbacks) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        ++fallbacks;
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        // FIX #4: thin Q only — never materialize m x m.
        Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
        return Q;
    }
    Eigen::MatrixXd Q1 = chol1.matrixL().solve(Y.transpose()).transpose();

    Eigen::MatrixXd G2 = Eigen::MatrixXd::Zero(l, l);
    G2.selfadjointView<Eigen::Lower>().rankUpdate(Q1.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol2(G2);
    if (chol2.info() != Eigen::Success) {
        ++fallbacks;
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    return chol2.matrixL().solve(Q1.transpose()).transpose();
}

// ============================================================================
// 2. Sparse SpMM / CountSketch kernels — take shared hash (FIX #2)
// ============================================================================
// FIX #6: X is now RowMajor so X.row(j) is contiguous.
using RowMatrixXdInput = RowMatrixXd;

Eigen::MatrixXd countSketchLinear(const SparseRowMat& A_csr, Eigen::Index l,
                                  const CountSketchHash& hs) {
    const Eigen::Index m = A_csr.rows();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    for (Eigen::Index i = 0; i < m; ++i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[hs.h[j]] += hs.sign[j] * it.value();
        }
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd countSketchOMP(const SparseRowMat& A_csr, Eigen::Index l,
                               const CountSketchHash& hs) {
    const Eigen::Index m = A_csr.rows();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    #pragma omp parallel for schedule(dynamic, 64)
    for (Eigen::Index i = 0; i < m; ++i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[hs.h[j]] += hs.sign[j] * it.value();
        }
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd countSketchParlay(const SparseRowMat& A_csr, Eigen::Index l,
                                  const CountSketchHash& hs) {
    const Eigen::Index m = A_csr.rows();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        double* y_ptr = Y_row.row(i).data();
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[hs.h[j]] += hs.sign[j] * it.value();
        }
    }, 64);
    return Eigen::MatrixXd(Y_row);
}

// FIX #6: X passed as RowMajor so X.row(j) is contiguous.
Eigen::MatrixXd spmmLinear(const SparseRowMat& A_csr, const RowMatrixXdInput& X) {
    const Eigen::Index m = A_csr.rows(), l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_r.noalias() += it.value() * X.row(it.col());
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd spmmOMP(const SparseRowMat& A_csr, const RowMatrixXdInput& X) {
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

Eigen::MatrixXd spmmParlay(const SparseRowMat& A_csr, const RowMatrixXdInput& X) {
    const Eigen::Index m = A_csr.rows(), l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);
    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it)
            y_r.noalias() += it.value() * X.row(it.col());
    }, 64);
    return Eigen::MatrixXd(Y_row);
}

// ============================================================================
// 3. Dense RSVD solvers (FIX #2: take pre-generated Omega)
// ============================================================================
using clock_t_ = std::chrono::steady_clock;
static inline double ms_since(clock_t_::time_point a, clock_t_::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

RSVDResult rsvdDense_Linear(const Eigen::MatrixXd& A, const Eigen::MatrixXd& Omega,
                            Eigen::Index k, int power_iters, StageTimes& stats) {
    ScopedEigenThreads guard(1);   // FIX #3
    const Eigen::Index m = A.rows(), n = A.cols();
    const Eigen::Index l = Omega.cols();
    auto t_start = clock_t_::now();

    auto t0 = clock_t_::now();
    // Omega is provided by caller; no timing inside.
    stats.sketch_ms += ms_since(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock_t_::now();
    stats.spmm_ms += ms_since(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        Y = A * Q_z;
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock_t_::now();
    stats.svd_ms += ms_since(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

RSVDResult rsvdDense_OMP(const Eigen::MatrixXd& A, const Eigen::MatrixXd& Omega,
                         Eigen::Index k, int power_iters, StageTimes& stats) {
    ScopedEigenThreads guard(omp_get_max_threads());   // FIX #3
    const Eigen::Index l = Omega.cols();
    auto t_start = clock_t_::now();

    auto t0 = clock_t_::now();
    stats.sketch_ms += ms_since(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock_t_::now();
    stats.spmm_ms += ms_since(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        Y = A * Q_z;
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock_t_::now();
    stats.svd_ms += ms_since(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

RSVDResult rsvdDense_Parlay(const Eigen::MatrixXd& A, const Eigen::MatrixXd& Omega,
                            Eigen::Index k, int power_iters, StageTimes& stats) {
    ScopedEigenThreads guard(1);   // FIX #3 (restores on exit)
    const Eigen::Index l = Omega.cols();
    auto t_start = clock_t_::now();

    auto t0 = clock_t_::now();
    stats.sketch_ms += ms_since(t_start, t0);

    Eigen::MatrixXd Y = A * Omega;
    auto t1 = clock_t_::now();
    stats.spmm_ms += ms_since(t0, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        Eigen::MatrixXd Z = A.transpose() * Q;
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        Y = A * Q_z;
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts1 = clock_t_::now();
    stats.svd_ms += ms_since(ts0, ts1);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

// ============================================================================
// 4. Sparse RSVD solvers (take shared hash — FIX #2)
// ============================================================================

// Clean sparse signatures: pass sketch_dim explicitly + shared hash.
RSVDResult rsvdSparse_Linear(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                             Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                             const CountSketchHash& hs, StageTimes& stats) {
    ScopedEigenThreads guard(1);
    const Eigen::Index l = sketch_dim;
    auto t_start = clock_t_::now();

    Eigen::MatrixXd Y = countSketchLinear(A_csr, l, hs);
    auto t1 = clock_t_::now();
    stats.sketch_ms += ms_since(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        RowMatrixXd Qrow = Q;   // FIX #6: RowMajor for X input
        Eigen::MatrixXd Z = spmmLinear(AT_csr, Qrow);
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        RowMatrixXd Qzrow = Q_z;
        Y = spmmLinear(A_csr, Qzrow);
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    RowMatrixXd Qrow = Q;
    Eigen::MatrixXd BT = spmmLinear(AT_csr, Qrow);
    auto ts1 = clock_t_::now();
    stats.spmm_ms += ms_since(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock_t_::now();
    stats.svd_ms += ms_since(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

RSVDResult rsvdSparse_OMP(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                          Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                          const CountSketchHash& hs, StageTimes& stats) {
    ScopedEigenThreads guard(omp_get_max_threads());
    const Eigen::Index l = sketch_dim;
    auto t_start = clock_t_::now();

    Eigen::MatrixXd Y = countSketchOMP(A_csr, l, hs);
    auto t1 = clock_t_::now();
    stats.sketch_ms += ms_since(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        RowMatrixXd Qrow = Q;
        Eigen::MatrixXd Z = spmmOMP(AT_csr, Qrow);
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        RowMatrixXd Qzrow = Q_z;
        Y = spmmOMP(A_csr, Qzrow);
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    RowMatrixXd Qrow = Q;
    Eigen::MatrixXd BT = spmmOMP(AT_csr, Qrow);
    auto ts1 = clock_t_::now();
    stats.spmm_ms += ms_since(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock_t_::now();
    stats.svd_ms += ms_since(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

RSVDResult rsvdSparse_Parlay(const SparseRowMat& A_csr, const SparseRowMat& AT_csr,
                             Eigen::Index k, Eigen::Index sketch_dim, int power_iters,
                             const CountSketchHash& hs, StageTimes& stats) {
    ScopedEigenThreads guard(1);
    const Eigen::Index l = sketch_dim;
    auto t_start = clock_t_::now();

    Eigen::MatrixXd Y = countSketchParlay(A_csr, l, hs);
    auto t1 = clock_t_::now();
    stats.sketch_ms += ms_since(t_start, t1);

    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
    auto t2 = clock_t_::now();
    stats.qr_ms += ms_since(t1, t2);

    for (int it = 0; it < power_iters; ++it) {
        auto tp0 = clock_t_::now();
        RowMatrixXd Qrow = Q;
        Eigen::MatrixXd Z = spmmParlay(AT_csr, Qrow);
        auto tp1 = clock_t_::now();
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z, stats.cholqr_fallbacks);
        auto tp2 = clock_t_::now();
        RowMatrixXd Qzrow = Q_z;
        Y = spmmParlay(A_csr, Qzrow);
        auto tp3 = clock_t_::now();
        Q = orthonormalizeCholeskyQR2(Y, stats.cholqr_fallbacks);
        auto tp4 = clock_t_::now();
        stats.spmm_ms += ms_since(tp0, tp1) + ms_since(tp2, tp3);
        stats.qr_ms   += ms_since(tp1, tp2) + ms_since(tp3, tp4);
    }

    auto ts0 = clock_t_::now();
    RowMatrixXd Qrow = Q;
    Eigen::MatrixXd BT = spmmParlay(AT_csr, Qrow);
    auto ts1 = clock_t_::now();
    stats.spmm_ms += ms_since(ts0, ts1);

    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT, stats.cholqr_fallbacks);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);
    auto ts2 = clock_t_::now();
    stats.svd_ms += ms_since(ts1, ts2);

    const Eigen::Index tk = std::min(k, l);
    RSVDResult res{
        (Q * svd_B.matrixU()).leftCols(tk),
        svd_B.singularValues().head(tk),
        (Q_b * svd_B.matrixV()).leftCols(tk)
    };
    stats.total_ms += ms_since(t_start, clock_t_::now());
    return res;
}

// ============================================================================
// 5. Helpers (FIX #10/#11: report U and V ortho; explicit SpMM backend)
// ============================================================================
double computeSparseRelError(const SparseRowMat& A_csr, const RSVDResult& res) {
    double norm_A_sq = A_csr.squaredNorm();
    if (norm_A_sq == 0.0) return 0.0;

    // Use RowMajor V for contiguous access.
    RowMatrixXd Vrow = res.V;
    // NOTE: caller passes A_csr; error computed via linear SpMM for determinism.
    Eigen::MatrixXd AV = spmmLinear(A_csr, Vrow);

    double cross = 0.0;
    for (Eigen::Index i = 0; i < res.S.size(); ++i)
        cross += res.S(i) * res.U.col(i).dot(AV.col(i));
    return std::sqrt(std::max(0.0, norm_A_sq - 2.0 * cross + res.S.squaredNorm())) / std::sqrt(norm_A_sq);
}

double uOrthoErr(const RSVDResult& r, Eigen::Index k) {
    return (r.U.transpose() * r.U - Eigen::MatrixXd::Identity(k, k)).norm();
}
double vOrthoErr(const RSVDResult& r, Eigen::Index k) {
    return (r.V.transpose() * r.V - Eigen::MatrixXd::Identity(k, k)).norm();
}

void warmupPools() {
    // FIX #8: no volatile on Eigen types.
    const Eigen::Index wm = 1024, wn = 1024, wk = 10, wov = 5;
    Eigen::MatrixXd W = Eigen::MatrixXd::Random(wm, wn);
    Eigen::MatrixXd Omega = generateGaussianRef(wn, wk + wov, 7);
    CountSketchHash hs = buildCountSketchHash(wn, wk + wov, 7);
    SparseRowMat Ws = W.sparseView();
    Ws.makeCompressed();
    SparseRowMat WsT = Ws.transpose();

    StageTimes d1, d2, d3, s1, s2, s3;
    [[maybe_unused]] auto r1 = rsvdDense_Linear(W, Omega, wk, 1, d1);
    [[maybe_unused]] auto r2 = rsvdDense_OMP(W, Omega, wk, 1, d2);
    [[maybe_unused]] auto r3 = rsvdDense_Parlay(W, Omega, wk, 1, d3);
    [[maybe_unused]] auto r4 = rsvdSparse_Linear(Ws, WsT, wk, wk + wov, 1, hs, s1);
    [[maybe_unused]] auto r5 = rsvdSparse_OMP(Ws, WsT, wk, wk + wov, 1, hs, s2);
    [[maybe_unused]] auto r6 = rsvdSparse_Parlay(Ws, WsT, wk, wk + wov, 1, hs, s3);
}

StageTimes avgTimes(const StageTimes& s, int trials) {
    StageTimes out;
    out.sketch_ms = s.sketch_ms / trials;
    out.spmm_ms   = s.spmm_ms / trials;
    out.qr_ms     = s.qr_ms / trials;
    out.svd_ms    = s.svd_ms / trials;
    out.total_ms  = s.total_ms / trials;
    out.cholqr_fallbacks = s.cholqr_fallbacks;
    return out;
}

void printRow(const std::string& label, const StageTimes& t, double base_ms,
              double rel_err, double u_ortho, double v_ortho) {
    std::cout << std::left << std::setw(28) << label
              << " | Total: " << std::fixed << std::setprecision(2)
              << std::setw(7) << t.total_ms << " ms"
              << " (" << std::setw(6) << (base_ms / t.total_ms) << "x)"
              << " [Sketch: " << std::setw(6) << t.sketch_ms
              << " | SpMM/GEMM: " << std::setw(7) << t.spmm_ms
              << " | CholQR2: " << std::setw(6) << t.qr_ms
              << " | SmallSVD: " << std::setw(6) << t.svd_ms << "]"
              << " | Err: " << std::scientific << std::setprecision(2) << rel_err
              << " | U-Orth: " << u_ortho
              << " | V-Orth: " << v_ortho
              << " | Fallbacks: " << std::dec << t.cholqr_fallbacks
              << "\n";
}

// ============================================================================
// 6. Main Benchmark
// ============================================================================
int main() {
    warmupPools();

    std::cout << "Workers -> Linear: 1 | OpenMP: " << omp_get_max_threads()
              << " | ParlayLib: " << parlay::num_workers() << "\n";
    std::cout << std::string(160, '=') << "\n";

    // --- 1. Dense Benchmark ---
    const Eigen::Index dm = 6000, dn = 4000, dk = 40, d_ov = 10;
    const int d_q = 2, d_trials = 3;
    Eigen::MatrixXd A_dense = Eigen::MatrixXd::Random(dm, dn);
    const double norm_Ad = A_dense.norm();
    const Eigen::Index dl_dim = std::min<Eigen::Index>(dk + d_ov, std::min(dm, dn));

    // FIX #2: one Omega shared by all backends.
    Eigen::MatrixXd Omega_dense = generateGaussianRef(dn, dl_dim, 12345);

    StageTimes d_lin_t, d_omp_t, d_par_t;
    RSVDResult d_lin_r, d_omp_r, d_par_r;

    for (int t = 0; t < d_trials; ++t) {
        d_lin_r = rsvdDense_Linear(A_dense, Omega_dense, dk, d_q, d_lin_t);
        d_omp_r = rsvdDense_OMP   (A_dense, Omega_dense, dk, d_q, d_omp_t);
        d_par_r = rsvdDense_Parlay(A_dense, Omega_dense, dk, d_q, d_par_t);
    }

    auto dl = avgTimes(d_lin_t, d_trials);
    auto do_t = avgTimes(d_omp_t, d_trials);
    auto dp = avgTimes(d_par_t, d_trials);

    auto dense_err = [&](const RSVDResult& r) {
        return (A_dense - r.U * r.S.asDiagonal() * r.V.transpose()).norm() / norm_Ad;
    };

    std::cout << "Dense (6000x4000, k=40, q=2)\n";
    printRow("  Linear (1T)", dl,   dl.total_ms, dense_err(d_lin_r),
             uOrthoErr(d_lin_r, dk), vOrthoErr(d_lin_r, dk));
    printRow("  OpenMP",      do_t, dl.total_ms, dense_err(d_omp_r),
             uOrthoErr(d_omp_r, dk), vOrthoErr(d_par_r, dk));
    std::cout << std::string(160, '-') << "\n";

    // --- 2. Sparse Benchmark ---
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
    A_csr.prune(0.0, 0.0);
    SparseRowMat AT_csr = A_csr.transpose();

    // FIX #2: one hash shared by all backends.
    CountSketchHash sparse_hs = buildCountSketchHash(sn, s_l, 54321);

    StageTimes s_lin_t, s_omp_t, s_par_t;
    RSVDResult s_lin_r, s_omp_r, s_par_r;

    for (int t = 0; t < s_trials; ++t) {
        s_lin_r = rsvdSparse_Linear(A_csr, AT_csr, sk, s_l, s_q, sparse_hs, s_lin_t);
        s_omp_r = rsvdSparse_OMP   (A_csr, AT_csr, sk, s_l, s_q, sparse_hs, s_omp_t);
        s_par_r = rsvdSparse_Parlay(A_csr, AT_csr, sk, s_l, s_q, sparse_hs, s_par_t);
    }

    auto sl = avgTimes(s_lin_t, s_trials);
    auto so = avgTimes(s_omp_t, s_trials);
    auto sp = avgTimes(s_par_t, s_trials);

    std::cout << "Sparse (100k x 80k, nnz=" << A_csr.nonZeros() << ", k=25, q=1)\n";
    printRow("  Linear (1T)", sl, sl.total_ms, computeSparseRelError(A_csr, s_lin_r),
             uOrthoErr(s_lin_r, sk), vOrthoErr(s_lin_r, sk));
    printRow("  OpenMP",      so, sl.total_ms, computeSparseRelError(A_csr, s_omp_r),
             uOrthoErr(s_omp_r, sk), vOrthoErr(s_omp_r, sk));
    printRow("  ParlayLib",   sp, sl.total_ms, computeSparseRelError(A_csr, s_par_r),
             uOrthoErr(s_par_r, sk), vOrthoErr(s_par_r, sk));

    return 0;
}