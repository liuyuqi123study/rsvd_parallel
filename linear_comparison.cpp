#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/random.h>

#include "sparse_generator.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

struct TestMetrics {
    double exact_rel_error;
    double mean_rel_error;
    double max_rel_error;
    double max_ortho_error;
    double avg_ms;
};

// ============================================================================
// 1. Shared BLAS-3 CholeskyQR2 Orthonormalization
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
// 2. SEQUENTIAL (LINEAR) BASELINE: Strictly 1-Thread Kernels
// ============================================================================
Eigen::MatrixXd generateGaussianLinear(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    Eigen::MatrixXd Omega(rows, cols);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (Eigen::Index j = 0; j < cols; ++j) {
        for (Eigen::Index i = 0; i < rows; ++i) {
            Omega(i, j) = dist(rng);
        }
    }
    return Omega;
}

Eigen::MatrixXd spmmLinear(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_r.noalias() += it.value() * X.row(it.col());
        }
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd countSketchLinear(const SparseRowMat& A_csr, Eigen::Index l, unsigned int seed) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();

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
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            y_ptr[h[j]] += sign[j] * it.value();
        }
    }
    return Eigen::MatrixXd(Y_row);
}

// Linear Dense Gaussian rSVD
RSVDResult baselineDenseLinear(const Eigen::MatrixXd& A,
                               Eigen::Index target_rank,
                               Eigen::Index oversample = 10,
                               int power_iters = 2,
                               unsigned int seed = 42) {
    const int prev_eigen_threads = Eigen::nbThreads();
    Eigen::setNbThreads(1); // Force Eigen dense GEMM/SYRK onto 1 thread

    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianLinear(n, l, seed);
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd BT = A.transpose() * Q;
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);

    Eigen::setNbThreads(prev_eigen_threads); // Restore thread setting

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        (Q_b * svd_B.matrixV()).leftCols(k)
    };
}

// Linear Sparse CountSketch rSVD (1-thread baseline for sparse)
RSVDResult baselineSparseLinear(const SparseRowMat& A_csr,
                                const SparseRowMat& AT_csr,
                                Eigen::Index target_rank,
                                Eigen::Index sketch_dim = 0,
                                int power_iters = 1,
                                unsigned int seed = 42) {
    const int prev_eigen_threads = Eigen::nbThreads();
    Eigen::setNbThreads(1);

    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({(sketch_dim > 0) ? sketch_dim : 2 * target_rank + 10, m, n});

    Eigen::MatrixXd Y = countSketchLinear(A_csr, l, seed);
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = spmmLinear(AT_csr, Q);
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = spmmLinear(A_csr, Q_z);
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd BT = spmmLinear(AT_csr, Q);
    Eigen::MatrixXd Q_b = orthonormalizeCholeskyQR2(BT);
    Eigen::MatrixXd B_small = (Q_b.transpose() * BT).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B_small, Eigen::ComputeThinU | Eigen::ComputeThinV);

    Eigen::setNbThreads(prev_eigen_threads);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        (Q_b * svd_B.matrixV()).leftCols(k)
    };
}

// ============================================================================
// 3. OPENMP PARALLEL SOLVERS
// ============================================================================
Eigen::MatrixXd generateGaussianOMP(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    Eigen::MatrixXd Omega(rows, cols);
    #pragma omp parallel
    {
        std::mt19937_64 rng(seed + static_cast<unsigned int>(omp_get_thread_num()) * 1337u);
        std::normal_distribution<double> dist(0.0, 1.0);
        #pragma omp for schedule(static)
        for (Eigen::Index j = 0; j < cols; ++j) {
            for (Eigen::Index i = 0; i < rows; ++i) {
                Omega(i, j) = dist(rng);
            }
        }
    }
    return Omega;
}

Eigen::MatrixXd spmmOMP(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    #pragma omp parallel for schedule(dynamic, 64)
    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_r.noalias() += it.value() * X.row(it.col());
        }
    }
    return Eigen::MatrixXd(Y_row);
}

Eigen::MatrixXd countSketchOMP(const SparseRowMat& A_csr, Eigen::Index l, unsigned int seed) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();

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

RSVDResult randomizedSVD_DenseOMP(const Eigen::MatrixXd& A,
                                  Eigen::Index target_rank,
                                  Eigen::Index oversample = 10,
                                  int power_iters = 2,
                                  unsigned int seed = 42) {
    Eigen::setNbThreads(omp_get_max_threads());
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianOMP(n, l, seed);
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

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

RSVDResult randomizedSVD_SparseOMP(const SparseRowMat& A_csr,
                                   const SparseRowMat& AT_csr,
                                   Eigen::Index target_rank,
                                   Eigen::Index sketch_dim = 0,
                                   int power_iters = 1,
                                   unsigned int seed = 42) {
    Eigen::setNbThreads(omp_get_max_threads());
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({(sketch_dim > 0) ? sketch_dim : 2 * target_rank + 10, m, n});

    Eigen::MatrixXd Y = countSketchOMP(A_csr, l, seed);
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = spmmOMP(AT_csr, Q);
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = spmmOMP(A_csr, Q_z);
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd BT = spmmOMP(AT_csr, Q);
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

// ============================================================================
// 4. PARLAYLIB PARALLEL SOLVERS
// ============================================================================
Eigen::MatrixXd generateGaussianParlay(Eigen::Index rows, Eigen::Index cols, size_t seed) {
    Eigen::MatrixXd Omega(rows, cols);
    parlay::random_generator gen(seed);

    parlay::parallel_for(0, cols, [&](Eigen::Index j) {
        auto col_gen = gen[j];
        std::normal_distribution<double> dist(0.0, 1.0);
        for (Eigen::Index i = 0; i < rows; ++i) {
            Omega(i, j) = dist(col_gen);
        }
    });
    return Omega;
}

Eigen::MatrixXd countSketchParlay(const SparseRowMat& A_csr, Eigen::Index l, size_t seed) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();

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
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    RowMatrixXd Y_row = RowMatrixXd::Zero(m, l);

    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        auto y_r = Y_row.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_r.noalias() += it.value() * X.row(it.col());
        }
    }, 64);
    return Eigen::MatrixXd(Y_row);
}

RSVDResult randomizedSVD_DenseParlay(const Eigen::MatrixXd& A,
                                     Eigen::Index target_rank,
                                     Eigen::Index oversample = 10,
                                     int power_iters = 2,
                                     size_t seed = 42) {
    Eigen::setNbThreads(1);
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianParlay(n, l, seed);
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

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

RSVDResult randomizedSVD_SparseParlay(const SparseRowMat& A_csr,
                                      const SparseRowMat& AT_csr,
                                      Eigen::Index target_rank,
                                      Eigen::Index sketch_dim = 0,
                                      int power_iters = 1,
                                      size_t seed = 42) {
    Eigen::setNbThreads(1);
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({(sketch_dim > 0) ? sketch_dim : 2 * target_rank + 10, m, n});

    Eigen::MatrixXd Y = countSketchParlay(A_csr, l, seed);
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = spmmParlay(AT_csr, Q);
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = spmmParlay(A_csr, Q_z);
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd BT = spmmParlay(AT_csr, Q);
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

// ============================================================================
// 5. Helpers & Benchmark Runners
// ============================================================================
Eigen::MatrixXd buildMatrixWithSpectrum(Eigen::Index m, Eigen::Index n,
                                        const Eigen::VectorXd& singular_values,
                                        size_t seed = 100) {
    const Eigen::Index r = singular_values.size();
    assert(r <= std::min(m, n));
    Eigen::MatrixXd U = orthonormalizeCholeskyQR2(generateGaussianParlay(m, r, seed));
    Eigen::MatrixXd V = orthonormalizeCholeskyQR2(generateGaussianParlay(n, r, seed + 1));
    return U * singular_values.asDiagonal() * V.transpose();
}

double computeSparseRelativeError(const SparseRowMat& A_csr,
                                  const Eigen::MatrixXd& U,
                                  const Eigen::VectorXd& S,
                                  const Eigen::MatrixXd& V) {
    double norm_A_sq = A_csr.squaredNorm();
    if (norm_A_sq == 0.0) return 0.0;
    Eigen::MatrixXd AV = spmmParlay(A_csr, V);
    double cross_term = 0.0;
    for (Eigen::Index i = 0; i < S.size(); ++i) {
        cross_term += S(i) * U.col(i).dot(AV.col(i));
    }
    return std::sqrt(std::max(0.0, norm_A_sq - 2.0 * cross_term + S.squaredNorm())) / std::sqrt(norm_A_sq);
}

void verifyInvariants(const RSVDResult& res, Eigen::Index expected_k, double ortho_tol = 1e-12) {
    assert(res.U.cols() == expected_k && res.V.cols() == expected_k && res.S.size() == expected_k);
    assert(res.U.allFinite() && res.V.allFinite() && res.S.allFinite());
    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(expected_k, expected_k);
    assert((res.U.transpose() * res.U - I).norm() < ortho_tol);
    assert((res.V.transpose() * res.V - I).norm() < ortho_tol);
}

template <typename SolverFn>
TestMetrics runDenseTrials(const Eigen::MatrixXd& A, double norm_A, double exact_err,
                           Eigen::Index k, int num_trials, SolverFn&& solver) {
    volatile auto warm = solver(999);
    std::vector<double> rel_errors;
    double max_ortho = 0.0, total_ms = 0.0;

    for (int t = 0; t < num_trials; ++t) {
        auto start = std::chrono::steady_clock::now();
        RSVDResult res = solver(1000 + t);
        auto end = std::chrono::steady_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
        verifyInvariants(res, k);

        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(k, k);
        max_ortho = std::max(max_ortho, (res.U.transpose() * res.U - I).norm());

        Eigen::MatrixXd A_approx = res.U * res.S.asDiagonal() * res.V.transpose();
        rel_errors.push_back((norm_A > 0.0) ? (A - A_approx).norm() / norm_A : A_approx.norm());
    }
    double mean_err = std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0) / num_trials;
    double max_err = *std::max_element(rel_errors.begin(), rel_errors.end());
    return {exact_err, mean_err, max_err, max_ortho, total_ms / num_trials};
}

void benchmarkDenseCase(const std::string& label, const Eigen::MatrixXd& A,
                        Eigen::Index k, Eigen::Index oversample, int power_iters, int num_trials = 5) {
    const double norm_A = A.norm();
    Eigen::BDCSVD<Eigen::MatrixXd> exact_svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::MatrixXd A_exact_k = exact_svd.matrixU().leftCols(k) *
                                exact_svd.singularValues().head(k).asDiagonal() *
                                exact_svd.matrixV().leftCols(k).transpose();
    double exact_err = (norm_A > 0.0) ? (A - A_exact_k).norm() / norm_A : 0.0;

    TestMetrics lin = runDenseTrials(A, norm_A, exact_err, k, num_trials, [&](unsigned int s) {
        return baselineDenseLinear(A, k, oversample, power_iters, s);
    });
    TestMetrics omp_m = runDenseTrials(A, norm_A, exact_err, k, num_trials, [&](unsigned int s) {
        return randomizedSVD_DenseOMP(A, k, oversample, power_iters, s);
    });
    TestMetrics par_m = runDenseTrials(A, norm_A, exact_err, k, num_trials, [&](unsigned int s) {
        return randomizedSVD_DenseParlay(A, k, oversample, power_iters, s);
    });

    auto print_line = [&](const std::string& name, const TestMetrics& m) {
        double speedup = lin.avg_ms / m.avg_ms;
        std::cout << std::left << std::setw(36) << name
                  << " | Exact: " << std::scientific << std::setprecision(2) << m.exact_rel_error
                  << " | Mean: " << m.mean_rel_error
                  << " | Max: " << m.max_rel_error
                  << " | Ortho: " << m.max_ortho_error
                  << " | Time: " << std::fixed << std::setprecision(2) << std::setw(6) << m.avg_ms << " ms"
                  << " (" << std::setprecision(2) << speedup << "x)\n";
    };

    print_line(label + " [Linear (1T)]", lin);
    print_line(label + " [OpenMP]", omp_m);
    print_line(label + " [ParlayLib]", par_m);
    std::cout << std::string(134, '-') << "\n";
}

template <typename SparseSolverFn>
TestMetrics runSparseTrials(const SparseRowMat& A_csr, Eigen::Index k, int num_trials, SparseSolverFn&& solver) {
    volatile auto warm = solver(999);
    std::vector<double> rel_errors;
    double max_ortho = 0.0, total_ms = 0.0;

    for (int t = 0; t < num_trials; ++t) {
        auto start = std::chrono::steady_clock::now();
        RSVDResult res = solver(1000 + t);
        auto end = std::chrono::steady_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
        verifyInvariants(res, k);

        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(k, k);
        max_ortho = std::max(max_ortho, (res.U.transpose() * res.U - I).norm());
        rel_errors.push_back(computeSparseRelativeError(A_csr, res.U, res.S, res.V));
    }
    double mean_err = std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0) / num_trials;
    double max_err = *std::max_element(rel_errors.begin(), rel_errors.end());
    return {0.0, mean_err, max_err, max_ortho, total_ms / num_trials};
}

void warmupPools() {
    // Allocate a moderately sized matrix to fault in memory pages and spin up
    // both the OpenMP thread team and ParlayLib's work-stealing workers once.
    Eigen::MatrixXd W = Eigen::MatrixXd::Random(1024, 1024);

    // 1. Warm up single-threaded Eigen + CholeskyQR2
    volatile auto r_lin = baselineDenseLinear(W, 10, 5, 1, 1);

    // 2. Warm up OpenMP thread pool + Eigen OpenMP BLAS
    volatile auto r_omp = randomizedSVD_DenseOMP(W, 10, 5, 1, 1);

    // 3. Warm up ParlayLib worker pool + Eigen 1-thread CholeskyQR2
    volatile auto r_par = randomizedSVD_DenseParlay(W, 10, 5, 1, 1);
}
int main() {
    warmupPools();
    std::cout << "======================================================================================================================================\n";
    std::cout << "Active Workers -> Linear: 1 | OpenMP: " << omp_get_max_threads()
              << " | ParlayLib: " << parlay::num_workers() << "\n";
    std::cout << "======================================================================================================================================\n\n";

    // Part A: Dense Spectral Benchmarks
    const Eigen::Index m = 2500;
    const Eigen::Index n = 1500;
    const Eigen::Index r = 100;
    const Eigen::Index k = 20;

    std::cout << "Part A: Dense Multi-Seed Spectral Benchmarks (m=" << m << ", n=" << n << ", k=" << k << ")\n";
    std::cout << std::string(134, '=') << "\n";

    Eigen::VectorXd s_exact = Eigen::VectorXd::Zero(r);
    s_exact.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    benchmarkDenseCase("1. Exact Rank-20", buildMatrixWithSpectrum(m, n, s_exact), k, 10, 2);

    Eigen::VectorXd s_step = Eigen::VectorXd::Constant(r, 1e-3);
    s_step.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    benchmarkDenseCase("2. Noisy Step (gap 1e3)", buildMatrixWithSpectrum(m, n, s_step), k, 10, 2);

    Eigen::VectorXd s_exp(r);
    for (Eigen::Index i = 0; i < r; ++i) s_exp(i) = std::pow(10.0, -double(i) / 4.0);
    benchmarkDenseCase("3. Exponential Decay", buildMatrixWithSpectrum(m, n, s_exp), k, 10, 2);

    Eigen::VectorXd s_poly(r);
    for (Eigen::Index i = 0; i < r; ++i) s_poly(i) = 1.0 / double(i + 1);
    benchmarkDenseCase("4. Slow Poly Decay (1/i)", buildMatrixWithSpectrum(m, n, s_poly), k, 15, 3);

    Eigen::VectorXd s_ill(r);
    for (Eigen::Index i = 0; i < r; ++i) s_ill(i) = std::pow(10.0, -10.0 * double(i) / double(r - 1));
    benchmarkDenseCase("5. Ill-Conditioned (1e10)", buildMatrixWithSpectrum(m, n, s_ill), k, 10, 2);

    // Part B: Sparse Matrix Benchmark (Linear vs. OpenMP vs. ParlayLib)
    std::cout << "\nPart B: Sparse Latent-Topic Matrix Benchmark (80,000 x 60,000)\n";
    std::cout << std::string(134, '=') << "\n";

    SparseRowMat A_sparse = generateSparseLatentTopicMatrix(
        /*m=*/80000, /*n=*/60000, /*true_rank=*/25, /*nnz_per_factor=*/150, /*noise_density=*/5e-4
    );
    SparseRowMat AT_sparse = A_sparse.transpose();

    std::cout << "Matrix: " << A_sparse.rows() << " x " << A_sparse.cols()
              << " | Non-zeros: " << A_sparse.nonZeros() << "\n\n";

    const Eigen::Index sparse_k = 20;
    const int sparse_trials = 5;

    TestMetrics sp_lin = runSparseTrials(A_sparse, sparse_k, sparse_trials, [&](unsigned int s) {
        return baselineSparseLinear(A_sparse, AT_sparse, sparse_k, /*sketch_dim=*/40, /*power_iters=*/1, s);
    });
    TestMetrics sp_omp = runSparseTrials(A_sparse, sparse_k, sparse_trials, [&](unsigned int s) {
        return randomizedSVD_SparseOMP(A_sparse, AT_sparse, sparse_k, /*sketch_dim=*/40, /*power_iters=*/1, s);
    });
    TestMetrics sp_par = runSparseTrials(A_sparse, sparse_k, sparse_trials, [&](unsigned int s) {
        return randomizedSVD_SparseParlay(A_sparse, AT_sparse, sparse_k, /*sketch_dim=*/40, /*power_iters=*/1, s);
    });

    auto print_sparse = [&](const std::string& name, const TestMetrics& m) {
        double speedup = sp_lin.avg_ms / m.avg_ms;
        std::cout << std::left << std::setw(40) << name
                  << " | Mean Err: " << std::scientific << std::setprecision(2) << m.mean_rel_error
                  << " | Max Err: " << m.max_rel_error
                  << " | Ortho: " << m.max_ortho_error
                  << " | Time: " << std::fixed << std::setprecision(2) << std::setw(6) << m.avg_ms << " ms"
                  << " (" << std::setprecision(2) << speedup << "x)\n";
    };

    print_sparse("Sparse CountSketch + CholQR2 [Linear]", sp_lin);
    print_sparse("Sparse CountSketch + CholQR2 [OpenMP]", sp_omp);
    print_sparse("Sparse CountSketch + CholQR2 [Parlay]", sp_par);

    return 0;
}