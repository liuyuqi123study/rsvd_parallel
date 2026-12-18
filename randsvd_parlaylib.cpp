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
#include <random>
#include <string>
#include <utility>
#include <vector>
'''
This is the file for paralleled dense matrix randomized algorithms, we measure the time and error.
'''
struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

// ============================================================================
// 1. Parallel Sketching & SpMM Kernels (ParlayLib)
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

// ============================================================================
// 2. BLAS-3 CholeskyQR2 Orthonormalization
// ============================================================================

Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    // Pass 1
    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());
    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    Eigen::MatrixXd Q1 = chol1.matrixL().solve(Y.transpose()).transpose();

    // Pass 2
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
// 3. Dense & Sparse Randomized SVD Drivers
// ============================================================================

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
// 4. Synthetic Dense Spectrum & Validation Helpers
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

struct TestMetrics {
    double mean_rel_error;
    double max_rel_error;
    double exact_rel_error;
    double max_ortho_error;
    double avg_ms;
};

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

TestMetrics runMultiSeedBenchmark(const std::string& name,
                                  const Eigen::MatrixXd& A,
                                  Eigen::Index k,
                                  Eigen::Index oversample,
                                  int power_iters,
                                  int num_trials = 15) {
    const double norm_A = A.norm();
    Eigen::BDCSVD<Eigen::MatrixXd> exact_svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::MatrixXd A_exact_k = exact_svd.matrixU().leftCols(k) *
                                exact_svd.singularValues().head(k).asDiagonal() *
                                exact_svd.matrixV().leftCols(k).transpose();
    double exact_rel_err = (norm_A > 0.0) ? (A - A_exact_k).norm() / norm_A : 0.0;

    std::vector<double> rel_errors;
    double max_ortho = 0.0;
    double total_ms = 0.0;

    for (int t = 0; t < num_trials; ++t) {
        auto start = std::chrono::high_resolution_clock::now();
        RSVDResult res = randomizedSVD_DenseParlay(A, k, oversample, power_iters, 1000 + t);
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

    std::cout << std::left << std::setw(28) << name
              << " | Exact Err: " << std::scientific << std::setprecision(2) << exact_rel_err
              << " | Mean Err: " << mean_err
              << " | Max Err: " << max_err
              << " | Ortho: " << max_ortho
              << " | Time: " << std::fixed << std::setprecision(2) << (total_ms / num_trials) << " ms\n";

    return {mean_err, max_err, exact_rel_err, max_ortho, total_ms / num_trials};
}

void runEdgeCaseTests() {
    std::cout << "Running deterministic & adversarial edge cases...\n";

    Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(200, 100);
    auto res_zero = randomizedSVD_DenseParlay(Z, 10, 5, 1);
    verifyInvariants(res_zero, 10);
    assert(res_zero.S.norm() == 0.0);

    // Rank-1 matrix
    Eigen::VectorXd s_rank1 = Eigen::VectorXd::Zero(50);
    s_rank1(0) = 42.0;
    Eigen::MatrixXd A_rank1 = buildMatrixWithSpectrum(300, 150, s_rank1);
    auto res_r1 = randomizedSVD_DenseParlay(A_rank1, 15, 10, 2);
    verifyInvariants(res_r1, 15);
    assert(std::abs(res_r1.S(0) - 42.0) < 1e-12);

    // Special aspect ratios
    Eigen::VectorXd s_aspect = Eigen::VectorXd::LinSpaced(20, 10.0, 1.0);
    Eigen::MatrixXd A_tall = buildMatrixWithSpectrum(2000, 40, s_aspect);
    Eigen::MatrixXd A_wide = buildMatrixWithSpectrum(40, 2000, s_aspect);
    verifyInvariants(randomizedSVD_DenseParlay(A_tall, 10, 10, 1), 10);
    verifyInvariants(randomizedSVD_DenseParlay(A_wide, 10, 10, 1), 10);

    // Sparse heavy-hitter matrix for CountSketch
    SparseRowMat A_sparse(1000, 5000);
    std::vector<Eigen::Triplet<double>> triplets;
    for (int col = 0; col < 5; ++col) {
        for (int row = 0; row < 50; ++row) {
            triplets.emplace_back((row * 17 + col) % 1000, col * 900, 100.0 / (col + 1));
        }
    }
    for (int idx = 0; idx < 2000; ++idx) {
        triplets.emplace_back((idx * 31) % 1000, (idx * 73) % 5000, 0.01);
    }
    A_sparse.setFromTriplets(triplets.begin(), triplets.end());
    A_sparse.makeCompressed();

    auto res_cs = randomizedSVD_SparseParlay(A_sparse, 5, 40, 1);
    verifyInvariants(res_cs, 5);
    double cs_rel_err = computeSparseRelativeError(A_sparse, res_cs.U, res_cs.S, res_cs.V);
    assert(cs_rel_err < 1e-3 && "CountSketch failed to capture heavy-hitter columns");

    std::cout << "All edge cases passed! (CountSketch heavy-hitter rel error: "
              << std::scientific << cs_rel_err << ")\n\n";
}

// ============================================================================
// 5. Main Entry Point
// ============================================================================

int main() {
    runEdgeCaseTests();

    const Eigen::Index m = 800;
    const Eigen::Index n = 600;
    const Eigen::Index r = 100;
    const Eigen::Index k = 15;

    std::cout << "Running multi-seed spectral benchmarks (m=" << m << ", n=" << n << ", k=" << k << "):\n";
    std::cout << std::string(105, '-') << "\n";

    Eigen::VectorXd s_exact = Eigen::VectorXd::Zero(r);
    s_exact.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    runMultiSeedBenchmark("1. Exact Rank-15", buildMatrixWithSpectrum(m, n, s_exact), k, 10, 2);

    Eigen::VectorXd s_step = Eigen::VectorXd::Constant(r, 1e-3);
    s_step.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    runMultiSeedBenchmark("2. Noisy Step (gap 1e3)", buildMatrixWithSpectrum(m, n, s_step), k, 10, 2);

    Eigen::VectorXd s_exp(r);
    for (Eigen::Index i = 0; i < r; ++i) s_exp(i) = std::pow(10.0, -double(i) / 4.0);
    runMultiSeedBenchmark("3. Exponential Decay", buildMatrixWithSpectrum(m, n, s_exp), k, 10, 2);

    Eigen::VectorXd s_poly(r);
    for (Eigen::Index i = 0; i < r; ++i) s_poly(i) = 1.0 / double(i + 1);
    runMultiSeedBenchmark("4. Slow Poly Decay (1/i)", buildMatrixWithSpectrum(m, n, s_poly), k, 15, 3);

    Eigen::VectorXd s_ill(r);
    for (Eigen::Index i = 0; i < r; ++i) s_ill(i) = std::pow(10.0, -10.0 * double(i) / double(r - 1));
    runMultiSeedBenchmark("5. Ill-Conditioned (1e10)", buildMatrixWithSpectrum(m, n, s_ill), k, 10, 2);

    // Sparse benchmark using generateSparseLatentTopicMatrix from sparse_generator.hpp
    std::cout << "\nGenerating 50,000 x 30,000 sparse latent-topic matrix...\n";
    SparseRowMat A_sparse = generateSparseLatentTopicMatrix(
        /*m=*/50000, /*n=*/30000, /*true_rank=*/20, /*nnz_per_factor=*/50, /*noise_density=*/5e-5
    );

    std::cout << "Generated sparse matrix: " << A_sparse.rows() << " x " << A_sparse.cols()
              << " with " << A_sparse.nonZeros() << " non-zeros\n";

    auto t0 = std::chrono::steady_clock::now();
    RSVDResult res = randomizedSVD_SparseParlay(A_sparse, /*target_rank=*/15, /*sketch_dim=*/45, /*power_iters=*/1);
    auto t1 = std::chrono::steady_clock::now();

    double sparse_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double rel_err = computeSparseRelativeError(A_sparse, res.U, res.S, res.V);
    double ortho_err = (res.U.transpose() * res.U - Eigen::MatrixXd::Identity(15, 15)).norm();

    std::cout << "Sparse Runtime:        " << std::fixed << std::setprecision(2) << sparse_ms << " ms\n";
    std::cout << "Sparse Relative Error: " << std::scientific << std::setprecision(4) << rel_err << "\n";
    std::cout << "Orthogonality Error:   " << ortho_err << "\n";

    return 0;
}