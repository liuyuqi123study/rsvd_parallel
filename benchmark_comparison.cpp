#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/random.h>
#include <parlay/sequence.h>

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
#include <string>
#include <utility>
#include <vector>

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

struct TestMetrics {
    double mean_rel_error;
    double max_rel_error;
    double exact_rel_error;
    double max_ortho_error;
    double avg_ms;
};

// ============================================================================
// 1. Shared BLAS-3 CholeskyQR2 Orthonormalization
// ============================================================================

Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    // Pass 1: Gram matrix G1 = Y^T * Y
    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    Eigen::MatrixXd Q1 = chol1.matrixL().solve(Y.transpose()).transpose();

    // Pass 2: Re-orthonormalize Q1 to machine precision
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
// 2. OpenMP Baseline Methods (Dense & Sparse)
// ============================================================================

Eigen::MatrixXd generateGaussianMatrixOMP(Eigen::Index rows, Eigen::Index cols, unsigned int seed = 42) {
    Eigen::MatrixXd Omega(rows, cols);
    #pragma omp parallel
    {
        std::mt19937_64 local_gen(seed + static_cast<unsigned int>(omp_get_thread_num()) * 1337u);
        std::normal_distribution<double> local_dist(0.0, 1.0);
        #pragma omp for schedule(static)
        for (Eigen::Index j = 0; j < cols; ++j) {
            for (Eigen::Index i = 0; i < rows; ++i) {
                Omega(i, j) = local_dist(local_gen);
            }
        }
    }
    return Omega;
}

Eigen::MatrixXd spmmOMP(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(m, l);

    #pragma omp parallel for schedule(dynamic, 64)
    for (Eigen::Index i = 0; i < m; ++i) {
        auto y_row = Y.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_row.noalias() += it.value() * X.row(it.col());
        }
    }
    return Y;
}

RSVDResult randomizedSVD_DenseOMP(const Eigen::MatrixXd& A,
                                  Eigen::Index target_rank,
                                  Eigen::Index oversample = 10,
                                  int power_iters = 2,
                                  unsigned int seed = 42) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianMatrixOMP(n, l, seed);
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd B = Q.transpose() * A;
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        svd_B.matrixV().leftCols(k)
    };
}

// OpenMP Gaussian baseline on Sparse CSR matrices (O(nnz(A) * l) work)
RSVDResult randomizedSVD_SparseGaussianOMP(const SparseRowMat& A_csr,
                                           Eigen::Index target_rank,
                                           Eigen::Index oversample = 10,
                                           int power_iters = 1,
                                           unsigned int seed = 42) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    SparseRowMat AT_csr = A_csr.transpose();

    Eigen::MatrixXd Omega = generateGaussianMatrixOMP(n, l, seed);
    Eigen::MatrixXd Y = spmmOMP(A_csr, Omega);
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = spmmOMP(AT_csr, Q);
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = spmmOMP(A_csr, Q_z);
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd B = spmmOMP(AT_csr, Q).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        svd_B.matrixV().leftCols(k)
    };
}

// ============================================================================
// 3. ParlayLib Randomized Methods (Dense Gaussian & Sparse CountSketch)
// ============================================================================

Eigen::MatrixXd generateGaussianMatrixParlay(Eigen::Index rows, Eigen::Index cols, size_t seed = 42) {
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

Eigen::MatrixXd countSketchRowMajorParlay(const SparseRowMat& A_csr,
                                          Eigen::Index sketch_dim,
                                          size_t seed = 42) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({sketch_dim, m, n});

    parlay::random_generator gen(seed);

    auto h = parlay::tabulate(n, [&](Eigen::Index j) {
        auto col_gen = gen[j];
        std::uniform_int_distribution<Eigen::Index> bucket_dist(0, l - 1);
        return bucket_dist(col_gen);
    });
    auto sign = parlay::tabulate(n, [&](Eigen::Index j) {
        auto col_gen = gen[j];
        std::uniform_int_distribution<Eigen::Index> bucket_dist(0, l - 1);
        std::uniform_int_distribution<int> sign_dist(0, 1);
        (void)bucket_dist(col_gen);
        return sign_dist(col_gen) ? 1.0 : -1.0;
    });

    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(m, l);
    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            const Eigen::Index j = it.col();
            Y(i, h[j]) += sign[j] * it.value();
        }
    });
    return Y;
}

Eigen::MatrixXd spmmParlay(const SparseRowMat& A_csr, const Eigen::MatrixXd& X) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index l = X.cols();
    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(m, l);

    parlay::parallel_for(0, m, [&](Eigen::Index i) {
        auto y_row = Y.row(i);
        for (SparseRowMat::InnerIterator it(A_csr, i); it; ++it) {
            y_row.noalias() += it.value() * X.row(it.col());
        }
    });
    return Y;
}

RSVDResult randomizedSVD_DenseParlay(const Eigen::MatrixXd& A,
                                     Eigen::Index target_rank,
                                     Eigen::Index oversample = 10,
                                     int power_iters = 2,
                                     unsigned int seed = 42) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianMatrixParlay(n, l, seed);
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = A * Q_z;
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd B = Q.transpose() * A;
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        svd_B.matrixV().leftCols(k)
    };
}

RSVDResult randomizedSVD_SparseParlay(const SparseRowMat& A_csr,
                                      Eigen::Index target_rank,
                                      Eigen::Index sketch_dim = 0,
                                      int power_iters = 1,
                                      size_t seed = 42) {
    const Eigen::Index m = A_csr.rows();
    const Eigen::Index n = A_csr.cols();
    const Eigen::Index l = std::min({(sketch_dim > 0) ? sketch_dim : 2 * target_rank + 10, m, n});

    SparseRowMat AT_csr = A_csr.transpose();

    Eigen::MatrixXd Y = countSketchRowMajorParlay(A_csr, l, seed);
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = spmmParlay(AT_csr, Q);
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);
        Y = spmmParlay(A_csr, Q_z);
        Q = orthonormalizeCholeskyQR2(Y);
    }

    Eigen::MatrixXd B = spmmParlay(AT_csr, Q).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::Index k = std::min(target_rank, l);
    return {
        (Q * svd_B.matrixU()).leftCols(k),
        svd_B.singularValues().head(k),
        svd_B.matrixV().leftCols(k)
    };
}

// ============================================================================
// 4. Spectrum Builders, Invariant Checks & Sparse Error Metrics
// ============================================================================

Eigen::MatrixXd buildMatrixWithSpectrum(Eigen::Index m, Eigen::Index n,
                                        const Eigen::VectorXd& singular_values,
                                        unsigned int seed = 100) {
    const Eigen::Index r = singular_values.size();
    assert(r <= std::min(m, n));

    Eigen::MatrixXd U = orthonormalizeCholeskyQR2(generateGaussianMatrixParlay(m, r, seed));
    Eigen::MatrixXd V = orthonormalizeCholeskyQR2(generateGaussianMatrixParlay(n, r, seed + 1));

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
    double residual_sq = std::max(0.0, norm_A_sq - 2.0 * cross_term + S.squaredNorm());
    return std::sqrt(residual_sq) / std::sqrt(norm_A_sq);
}

void verifyInvariants(const RSVDResult& res, Eigen::Index expected_k, double ortho_tol = 1e-12) {
    assert(res.U.cols() == expected_k);
    assert(res.V.cols() == expected_k);
    assert(res.S.size() == expected_k);

    assert(res.U.allFinite() && "U contains NaN or Inf");
    assert(res.V.allFinite() && "V contains NaN or Inf");
    assert(res.S.allFinite() && "S contains NaN or Inf");

    for (Eigen::Index i = 0; i < expected_k; ++i) {
        assert(res.S(i) >= 0.0 && "Negative singular value");
        if (i > 0) {
            assert(res.S(i - 1) >= res.S(i) - 1e-13 && "Singular values not sorted");
        }
    }

    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(expected_k, expected_k);
    double u_ortho = (res.U.transpose() * res.U - I).norm();
    double v_ortho = (res.V.transpose() * res.V - I).norm();
    assert(u_ortho < ortho_tol && "U lost orthogonality");
    assert(v_ortho < ortho_tol && "V lost orthogonality");
}

// ============================================================================
// 5. Head-to-Head Benchmark Runners (OpenMP Baseline vs. ParlayLib)
// ============================================================================

template <typename RSVDFunc>
TestMetrics evaluateDenseSolver(const Eigen::MatrixXd& A,
                                double norm_A,
                                double exact_rel_err,
                                Eigen::Index k,
                                int num_trials,
                                RSVDFunc&& solver) {
    // Warmup run
    volatile auto warm = solver(999);

    std::vector<double> rel_errors;
    rel_errors.reserve(num_trials);
    double max_ortho = 0.0;
    double total_ms = 0.0;

    for (int t = 0; t < num_trials; ++t) {
        auto start = std::chrono::high_resolution_clock::now();
        RSVDResult res = solver(1000 + t);
        auto end = std::chrono::high_resolution_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
        verifyInvariants(res, k);

        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(k, k);
        max_ortho = std::max(max_ortho, (res.U.transpose() * res.U - I).norm());

        Eigen::MatrixXd A_approx = res.U * res.S.asDiagonal() * res.V.transpose();
        double rel_err = (norm_A > 0.0) ? (A - A_approx).norm() / norm_A : A_approx.norm();
        rel_errors.push_back(rel_err);
    }

    double mean_err = std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0) / num_trials;
    double max_err = *std::max_element(rel_errors.begin(), rel_errors.end());
    return {mean_err, max_err, exact_rel_err, max_ortho, total_ms / num_trials};
}

void compareDenseSpectrum(const std::string& name,
                          const Eigen::MatrixXd& A,
                          Eigen::Index k,
                          Eigen::Index oversample,
                          int power_iters,
                          int num_trials = 10) {
    const double norm_A = A.norm();
    Eigen::BDCSVD<Eigen::MatrixXd> exact_svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::MatrixXd A_exact_k = exact_svd.matrixU().leftCols(k) *
                                exact_svd.singularValues().head(k).asDiagonal() *
                                exact_svd.matrixV().leftCols(k).transpose();
    double exact_rel_err = (norm_A > 0.0) ? (A - A_exact_k).norm() / norm_A : 0.0;

    TestMetrics omp_m = evaluateDenseSolver(A, norm_A, exact_rel_err, k, num_trials, [&](unsigned int seed) {
        return randomizedSVD_DenseOMP(A, k, oversample, power_iters, seed);
    });

    TestMetrics parlay_m = evaluateDenseSolver(A, norm_A, exact_rel_err, k, num_trials, [&](unsigned int seed) {
        return randomizedSVD_DenseParlay(A, k, oversample, power_iters, seed);
    });

    auto print_row = [&](const std::string& label, const TestMetrics& m, double speedup) {
        std::cout << std::left << std::setw(34) << label
                  << " | Exact: " << std::scientific << std::setprecision(2) << m.exact_rel_error
                  << " | Mean: " << m.mean_rel_error
                  << " | Max: " << m.max_rel_error
                  << " | Ortho: " << m.max_ortho_error
                  << " | Time: " << std::fixed << std::setprecision(2) << std::setw(6) << m.avg_ms << " ms";
        if (speedup > 0.0) {
            std::cout << " (" << std::setprecision(2) << speedup << "x)";
        }
        std::cout << "\n";
    };

    print_row(name + " [OpenMP Base]", omp_m, 0.0);
    print_row(name + " [ParlayLib]", parlay_m, omp_m.avg_ms / parlay_m.avg_ms);
    std::cout << std::string(122, '-') << "\n";
}

template <typename SparseRSVDFunc>
TestMetrics evaluateSparseSolver(const SparseRowMat& A_csr,
                                 Eigen::Index k,
                                 int num_trials,
                                 SparseRSVDFunc&& solver) {
    // Warmup run
    volatile auto warm = solver(999);

    std::vector<double> rel_errors;
    rel_errors.reserve(num_trials);
    double max_ortho = 0.0;
    double total_ms = 0.0;

    for (int t = 0; t < num_trials; ++t) {
        auto start = std::chrono::high_resolution_clock::now();
        RSVDResult res = solver(1000 + t);
        auto end = std::chrono::high_resolution_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
        verifyInvariants(res, k);

        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(k, k);
        max_ortho = std::max(max_ortho, (res.U.transpose() * res.U - I).norm());
        rel_errors.push_back(computeSparseRelativeError(A_csr, res.U, res.S, res.V));
    }

    double mean_err = std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0) / num_trials;
    double max_err = *std::max_element(rel_errors.begin(), rel_errors.end());
    return {mean_err, max_err, 0.0, max_ortho, total_ms / num_trials};
}

int main() {
    std::cout << "==========================================================================================================================\n";
    std::cout << "Threads -> OpenMP: " << omp_get_max_threads()
              << " | ParlayLib: " << parlay::num_workers() << "\n";
    std::cout << "==========================================================================================================================\n\n";

    // Part A: Dense Spectral Benchmarks (OpenMP Baseline vs. ParlayLib)
    const Eigen::Index m = 1500;
    const Eigen::Index n = 1000;
    const Eigen::Index r = 100;
    const Eigen::Index k = 15;

    std::cout << "Part A: Dense Multi-Seed Spectral Benchmarks (m=" << m << ", n=" << n << ", k=" << k << ")\n";
    std::cout << std::string(122, '=') << "\n";

    Eigen::VectorXd s_exact = Eigen::VectorXd::Zero(r);
    s_exact.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    compareDenseSpectrum("1. Exact Rank-15", buildMatrixWithSpectrum(m, n, s_exact), k, 10, 2);

    Eigen::VectorXd s_step = Eigen::VectorXd::Constant(r, 1e-3);
    s_step.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    compareDenseSpectrum("2. Noisy Step (1e3)", buildMatrixWithSpectrum(m, n, s_step), k, 10, 2);

    Eigen::VectorXd s_exp(r);
    for (Eigen::Index i = 0; i < r; ++i) s_exp(i) = std::pow(10.0, -double(i) / 4.0);
    compareDenseSpectrum("3. Exp Decay", buildMatrixWithSpectrum(m, n, s_exp), k, 10, 2);

    Eigen::VectorXd s_poly(r);
    for (Eigen::Index i = 0; i < r; ++i) s_poly(i) = 1.0 / double(i + 1);
    compareDenseSpectrum("4. Poly Decay (1/i)", buildMatrixWithSpectrum(m, n, s_poly), k, 15, 3);

    Eigen::VectorXd s_ill(r);
    for (Eigen::Index i = 0; i < r; ++i) s_ill(i) = std::pow(10.0, -10.0 * double(i) / double(r - 1));
    compareDenseSpectrum("5. Ill-Cond (1e10)", buildMatrixWithSpectrum(m, n, s_ill), k, 10, 2);

    // Part B: Sparse Matrix Benchmark (OpenMP Gaussian Baseline vs. ParlayLib CountSketch)
    std::cout << "\nPart B: Sparse Latent-Topic Matrix Benchmark (50,000 x 30,000)\n";
    std::cout << std::string(122, '=') << "\n";

    SparseRowMat A_sparse = generateSparseLatentTopicMatrix(
        /*m=*/50000, /*n=*/30000, /*true_rank=*/20, /*nnz_per_factor=*/50, /*noise_density=*/5e-5
    );
    std::cout << "Matrix: " << A_sparse.rows() << " x " << A_sparse.cols()
              << " | Non-zeros: " << A_sparse.nonZeros() << "\n\n";

    const Eigen::Index sparse_k = 15;
    const int sparse_trials = 5;

    TestMetrics omp_sparse = evaluateSparseSolver(A_sparse, sparse_k, sparse_trials, [&](unsigned int seed) {
        return randomizedSVD_SparseGaussianOMP(A_sparse, sparse_k, /*oversample=*/10, /*power_iters=*/1, seed);
    });

    TestMetrics parlay_sparse = evaluateSparseSolver(A_sparse, sparse_k, sparse_trials, [&](unsigned int seed) {
        return randomizedSVD_SparseParlay(A_sparse, sparse_k, /*sketch_dim=*/45, /*power_iters=*/1, seed);
    });

    std::cout << std::left << std::setw(38) << "Sparse Gaussian + CholQR2 [OpenMP]"
              << " | Mean Err: " << std::scientific << std::setprecision(2) << omp_sparse.mean_rel_error
              << " | Max Err: " << omp_sparse.max_rel_error
              << " | Ortho: " << omp_sparse.max_ortho_error
              << " | Time: " << std::fixed << std::setprecision(2) << omp_sparse.avg_ms << " ms\n";

    std::cout << std::left << std::setw(38) << "Sparse CountSketch + CholQR2 [Parlay]"
              << " | Mean Err: " << std::scientific << std::setprecision(2) << parlay_sparse.mean_rel_error
              << " | Max Err: " << parlay_sparse.max_rel_error
              << " | Ortho: " << parlay_sparse.max_ortho_error
              << " | Time: " << std::fixed << std::setprecision(2) << parlay_sparse.avg_ms << " ms"
              << " (" << std::setprecision(2) << (omp_sparse.avg_ms / parlay_sparse.avg_ms) << "x vs OpenMP)\n";

    return 0;
}