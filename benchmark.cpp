#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// 1. Core rSVD Implementations (BLAS-3 CholeskyQR2 + CountSketch)
// ============================================================================

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

Eigen::MatrixXd generateGaussianMatrix(Eigen::Index rows, Eigen::Index cols, unsigned int seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    Eigen::MatrixXd Omega(rows, cols);
    for (Eigen::Index j = 0; j < cols; ++j) {
        for (Eigen::Index i = 0; i < rows; ++i) {
            Omega(i, j) = dist(gen);
        }
    }
    return Omega;
}

Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    // Pass 1: Precondition Y via Gram matrix G1 = Y^T * Y (BLAS-3 DSYRK)
    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());

    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    Eigen::MatrixXd Q1 = chol1.matrixU().solve<Eigen::OnTheRight>(Y);

    // Pass 2: Re-orthonormalize Q1 to machine precision
    Eigen::MatrixXd G2 = Eigen::MatrixXd::Zero(l, l);
    G2.selfadjointView<Eigen::Lower>().rankUpdate(Q1.transpose());

    Eigen::LLT<Eigen::MatrixXd> chol2(G2);
    if (chol2.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }
    return chol2.matrixU().solve<Eigen::OnTheRight>(Q1);
}

RSVDResult randomizedSVD_Dense(const Eigen::MatrixXd& A,
                               Eigen::Index target_rank,
                               Eigen::Index oversample = 10,
                               int power_iters = 2,
                               unsigned int seed = 42) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    Eigen::MatrixXd Omega = generateGaussianMatrix(n, l, seed);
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

// randomizedSVD via CountSketch for sparse matrices
RSVDResult randomizedSVD_CountSketch(const Eigen::SparseMatrix<double>& A,
                                     Eigen::Index target_rank,
                                     Eigen::Index sketch_dim,
                                     int power_iters = 1,
                                     unsigned int seed = 42) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({sketch_dim, m, n});

    // O(nnz(A)) CountSketch initial projection Y = A * S
    std::mt19937_64 gen(seed);
    std::uniform_int_distribution<Eigen::Index> bucket_dist(0, l - 1);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    std::vector<Eigen::Index> h(n);
    std::vector<double> sign(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        h[j] = bucket_dist(gen);
        sign[j] = sign_dist(gen) ? 1.0 : -1.0;
    }

    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(m, l);
    for (Eigen::Index j = 0; j < A.outerSize(); ++j) {
        const Eigen::Index target_col = h[j];
        const double s = sign[j];
        for (Eigen::SparseMatrix<double>::InnerIterator it(A, j); it; ++it) {
            Y(it.row(), target_col) += s * it.value();
        }
    }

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

Eigen::MatrixXd buildMatrixWithSpectrum(Eigen::Index m, Eigen::Index n,
                                        const Eigen::VectorXd& singular_values,
                                        unsigned int seed = 100) {
    const Eigen::Index r = singular_values.size();
    assert(r <= std::min(m, n));

    // Generate random orthonormal U (m x r) and V (n x r)
    Eigen::MatrixXd U = orthonormalizeCholeskyQR2(generateGaussianMatrix(m, r, seed));
    Eigen::MatrixXd V = orthonormalizeCholeskyQR2(generateGaussianMatrix(n, r, seed + 1));

    return U * singular_values.asDiagonal() * V.transpose();
}

// ============================================================================
// 3. Test & Validation Suite
// ============================================================================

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

    // 1. Check for NaNs / Infs
    assert(res.U.allFinite() && "U contains NaN or Inf");
    assert(res.V.allFinite() && "V contains NaN or Inf");
    assert(res.S.allFinite() && "S contains NaN or Inf");

    // 2. Check singular value non-negativity and descending monotonicity
    for (Eigen::Index i = 0; i < expected_k; ++i) {
        assert(res.S(i) >= 0.0 && "Negative singular value");
        if (i > 0) {
            assert(res.S(i - 1) >= res.S(i) - 1e-13 && "Singular values not sorted");
        }
    }

    // 3. Check orthogonality: ||U^T U - I||_F and ||V^T V - I||_F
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

    // Compute exact truncated SVD baseline for Eckart-Young comparison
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
        RSVDResult res = randomizedSVD_Dense(A, k, oversample, power_iters, /*seed=*/1000 + t);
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

    // Edge Case 1: Zero Matrix (tests Cholesky fallback & division-by-zero safety)
    Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(200, 100);
    auto res_zero = randomizedSVD_Dense(Z, 10, 5, 1);
    verifyInvariants(res_zero, 10);
    assert(res_zero.S.norm() == 0.0);

    // Edge Case 2: Exact Rank-1 Matrix with k = 15 (tests rank-deficiency fallback in CholeskyQR2)
    Eigen::VectorXd s_rank1 = Eigen::VectorXd::Zero(50);
    s_rank1(0) = 42.0;
    Eigen::MatrixXd A_rank1 = buildMatrixWithSpectrum(300, 150, s_rank1);
    auto res_r1 = randomizedSVD_Dense(A_rank1, 15, 10, 2);
    verifyInvariants(res_r1, 15);
    assert(std::abs(res_r1.S(0) - 42.0) < 1e-12);

    // Edge Case 3: Extreme Aspect Ratios (Tall-and-Skinny & Short-and-Fat)
    Eigen::VectorXd s_aspect = Eigen::VectorXd::LinSpaced(20, 10.0, 1.0);
    Eigen::MatrixXd A_tall = buildMatrixWithSpectrum(2000, 40, s_aspect);
    Eigen::MatrixXd A_wide = buildMatrixWithSpectrum(40, 2000, s_aspect);
    verifyInvariants(randomizedSVD_Dense(A_tall, 10, 10, 1), 10);
    verifyInvariants(randomizedSVD_Dense(A_wide, 10, 10, 1), 10);

    // Edge Case 4: Sparse Heavy-Hitter Matrix for CountSketch
    Eigen::SparseMatrix<double> A_sparse(1000, 5000);
    std::vector<Eigen::Triplet<double>> triplets;
    // Plant 5 heavy-hitter columns with large norms
    for (int col = 0; col < 5; ++col) {
        for (int row = 0; row < 50; ++row) {
            triplets.emplace_back((row * 17 + col) % 1000, col * 900, 100.0 / (col + 1));
        }
    }
    // Add light sparse background noise
    for (int idx = 0; idx < 2000; ++idx) {
        triplets.emplace_back((idx * 31) % 1000, (idx * 73) % 5000, 0.01);
    }
    A_sparse.setFromTriplets(triplets.begin(), triplets.end());

    auto res_cs = randomizedSVD_CountSketch(A_sparse, /*target_rank=*/5, /*sketch_dim=*/40, /*power_iters=*/1);
    verifyInvariants(res_cs, 5);
    Eigen::MatrixXd A_sparse_dense = Eigen::MatrixXd(A_sparse);
    Eigen::MatrixXd A_cs_approx = res_cs.U * res_cs.S.asDiagonal() * res_cs.V.transpose();
    double cs_rel_err = (A_sparse_dense - A_cs_approx).norm() / A_sparse_dense.norm();
    assert(cs_rel_err < 1e-3 && "CountSketch failed to capture heavy-hitter columns");

    std::cout << "All edge cases passed! (CountSketch heavy-hitter rel error: "
              << std::scientific << cs_rel_err << ")\n\n";
}

int main() {
    runEdgeCaseTests();

    const Eigen::Index m = 800;
    const Eigen::Index n = 600;
    const Eigen::Index r = 100;
    const Eigen::Index k = 15;

    std::cout << "Running multi-seed spectral benchmarks (m=" << m << ", n=" << n << ", k=" << k << "):\n";
    std::cout << std::string(105, '-') << "\n";

    // Profile 1: Exact Low-Rank (rank = 15, trailing = 0)
    Eigen::VectorXd s_exact = Eigen::VectorXd::Zero(r);
    s_exact.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    runMultiSeedBenchmark("1. Exact Rank-15", buildMatrixWithSpectrum(m, n, s_exact), k, 10, 2);

    // Profile 2: Noisy Step Decay (top 15 in [10, 1], tail = 1e-3)
    Eigen::VectorXd s_step = Eigen::VectorXd::Constant(r, 1e-3);
    s_step.head(k) = Eigen::VectorXd::LinSpaced(k, 10.0, 1.0);
    runMultiSeedBenchmark("2. Noisy Step (gap 1e3)", buildMatrixWithSpectrum(m, n, s_step), k, 10, 2);

    // Profile 3: Fast Exponential Decay (sigma_i = 10^(-i/4))
    Eigen::VectorXd s_exp(r);
    for (Eigen::Index i = 0; i < r; ++i) s_exp(i) = std::pow(10.0, -double(i) / 4.0);
    runMultiSeedBenchmark("3. Exponential Decay", buildMatrixWithSpectrum(m, n, s_exp), k, 10, 2);

    // Profile 4: Slow Polynomial Decay (sigma_i = (i + 1)^(-1))
    Eigen::VectorXd s_poly(r);
    for (Eigen::Index i = 0; i < r; ++i) s_poly(i) = 1.0 / double(i + 1);
    runMultiSeedBenchmark("4. Slow Poly Decay (1/i)", buildMatrixWithSpectrum(m, n, s_poly), k, 15, 3);

    // Profile 5: Ill-Conditioned Spectrum (kappa = 1e10, stresses CholeskyQR2 fallback)
    Eigen::VectorXd s_ill(r);
    for (Eigen::Index i = 0; i < r; ++i) s_ill(i) = std::pow(10.0, -10.0 * double(i) / double(r - 1));
    runMultiSeedBenchmark("5. Ill-Conditioned (1e10)", buildMatrixWithSpectrum(m, n, s_ill), k, 10, 2);

    return 0;
}