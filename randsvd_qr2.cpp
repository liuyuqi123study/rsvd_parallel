#include <Eigen/Dense>
#include <iostream>
#include <random>
#include <cmath>

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

/**
 * Orthonormalizes a tall-skinny matrix Y (m x l, m >= l) using CholeskyQR2.
 * Falls back to HouseholderQR if Y^T * Y is numerically singular (kappa(Y) > ~1e8).
 */
Eigen::MatrixXd orthonormalizeCholeskyQR2(const Eigen::MatrixXd& Y) {
    const Eigen::Index m = Y.rows();
    const Eigen::Index l = Y.cols();

    // --- Pass 1: Precondition Y ---
    // Compute symmetric Gram matrix G1 = Y^T * Y (BLAS-3 SYRK/GEMM)
    Eigen::MatrixXd G1 = Eigen::MatrixXd::Zero(l, l);
    G1.selfadjointView<Eigen::Lower>().rankUpdate(Y.transpose());

    Eigen::LLT<Eigen::MatrixXd> chol1(G1);
    if (chol1.info() != Eigen::Success) {
        // Fallback for rank-deficient or severely ill-conditioned matrices
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }

    // Solve Q1 * R1 = Y  =>  Q1 = Y * R1^{-1} (BLAS-3 TRSM)
    Eigen::MatrixXd Q1 = chol1.matrixU().solve(Y.transpose()).transpose();

    // --- Pass 2: Re-orthonormalize Q1 to machine precision ---
    Eigen::MatrixXd G2 = Eigen::MatrixXd::Zero(l, l);
    G2.selfadjointView<Eigen::Lower>().rankUpdate(Q1.transpose());

    Eigen::LLT<Eigen::MatrixXd> chol2(G2);
    if (chol2.info() != Eigen::Success) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
        return qr.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }

    // Solve Q2 * R2 = Q1  =>  Q2 = Q1 * R2^{-1} (BLAS-3 TRSM)
    return chol2.matrixU().solve(Q1.transpose()).transpose();
}

Eigen::MatrixXd generateGaussianMatrix(Eigen::Index rows, Eigen::Index cols, unsigned int seed = 42) {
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

/**
 * BLAS-3 Randomized SVD using CholeskyQR2 for orthonormalization.
 */
RSVDResult randomizedSVD_CholQR2(const Eigen::MatrixXd& A,
                                   Eigen::Index target_rank,
                                   Eigen::Index oversample = 10,
                                   int power_iters = 2) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    // 1. Random test matrix Omega (n x l)
    Eigen::MatrixXd Omega = generateGaussianMatrix(n, l);

    // 2. Initial sample matrix Y = A * Omega (BLAS-3 GEMM) & CholeskyQR2
    Eigen::MatrixXd Y = A * Omega;
    Eigen::MatrixXd Q = orthonormalizeCholeskyQR2(Y);

    // 3. Power iterations using BLAS-3 GEMM + CholeskyQR2
    for (int i = 0; i < power_iters; ++i) {
        Eigen::MatrixXd Z = A.transpose() * Q;       // BLAS-3 GEMM
        Eigen::MatrixXd Q_z = orthonormalizeCholeskyQR2(Z);

        Y = A * Q_z;                                 // BLAS-3 GEMM
        Q = orthonormalizeCholeskyQR2(Y);
    }

    // 4. Project A onto low-dimensional subspace: B = Q^T * A (BLAS-3 GEMM)
    Eigen::MatrixXd B = Q.transpose() * A;

    // 5. Small SVD on B (l x n)
    Eigen::BDCSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    // 6. Recover U = Q * U_tilde (BLAS-3 GEMM) and truncate
    const Eigen::Index k = std::min(target_rank, l);
    Eigen::MatrixXd U = (Q * svd_B.matrixU()).leftCols(k);
    Eigen::VectorXd S = svd_B.singularValues().head(k);
    Eigen::MatrixXd V = svd_B.matrixV().leftCols(k);

    return {U, S, V};
}

int main() {
    const Eigen::Index m = 4000;
    const Eigen::Index n = 2000;
    const Eigen::Index rank = 20;

    // Construct a well-conditioned rank-20 test matrix
    Eigen::MatrixXd U_true = generateGaussianMatrix(m, rank, 1);
    Eigen::MatrixXd V_true = generateGaussianMatrix(n, rank, 2);
    Eigen::MatrixXd A = U_true * V_true.transpose();

    RSVDResult res = randomizedSVD_CholQR2(A, rank, /*oversample=*/10, /*power_iters=*/2);

    // Check orthogonality of U and reconstruction accuracy
    double ortho_error = (res.U.transpose() * res.U - Eigen::MatrixXd::Identity(rank, rank)).norm();
    Eigen::MatrixXd A_approx = res.U * res.S.asDiagonal() * res.V.transpose();
    double rel_error = (A - A_approx).norm() / A.norm();

    std::cout << "Orthogonality error ||U^T U - I||_F: " << ortho_error << "\n";
    std::cout << "Relative reconstruction error:      " << rel_error << "\n";

    return 0;
}