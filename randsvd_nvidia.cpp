#include <Eigen/Dense>
#include <iostream>
#include <random>
#include <tuple>

struct RSVDResult {
    Eigen::MatrixXd U;
    Eigen::VectorXd S;
    Eigen::MatrixXd V;
};

/**
 * Generates a standard normal random matrix of size (rows x cols)
 * using a fast Mersenne Twister PRNG.
 */
Eigen::MatrixXd generateGaussianMatrix(Eigen::Index rows, Eigen::Index cols, unsigned int seed = 42) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    Eigen::MatrixXd Omega(rows, cols);
    // Fill column-by-column to match Eigen's default column-major memory layout
    for (Eigen::Index j = 0; j < cols; ++j) {
        for (Eigen::Index i = 0; i < rows; ++i) {
            Omega(i, j) = dist(gen);
        }
    }
    return Omega;
}

/**
 * Computes the truncated Randomized SVD of matrix A (m x n)
 * using BLAS-3 matrix-matrix multiplications.
 *
 * @param A           Input matrix (m x n)
 * @param target_rank Desired rank k
 * @param oversample  Oversampling parameter p (typically 5 to 10)
 * @param power_iters Number of subspace power iterations q (typically 1 to 2)
 */
RSVDResult randomizedSVD(const Eigen::MatrixXd& A,
                         Eigen::Index target_rank,
                         Eigen::Index oversample = 10,
                         int power_iters = 2) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index l = std::min({target_rank + oversample, m, n});

    // 1. Generate random Gaussian test matrix Omega (n x l)
    Eigen::MatrixXd Omega = generateGaussianMatrix(n, l);

    // 2. Form sample matrix Y = A * Omega (BLAS-3 GEMM)
    Eigen::MatrixXd Y = A * Omega;

    // Orthonormalize Y via Thin QR decomposition
    Eigen::HouseholderQR<Eigen::MatrixXd> qr_Y(Y);
    Eigen::MatrixXd Q = qr_Y.householderQ() * Eigen::MatrixXd::Identity(m, l);

    // 3. Power iterations to improve singular value decay separation (all BLAS-3 GEMMs)
    for (int i = 0; i < power_iters; ++i) {
        // Z = A^T * Q
        Eigen::MatrixXd Z = A.transpose() * Q;
        Eigen::HouseholderQR<Eigen::MatrixXd> qr_Z(Z);
        Eigen::MatrixXd Q_z = qr_Z.householderQ() * Eigen::MatrixXd::Identity(n, l);

        // Y = A * Q_z
        Y = A * Q_z;
        Eigen::HouseholderQR<Eigen::MatrixXd> qr_Y_iter(Y);
        Q = qr_Y_iter.householderQ() * Eigen::MatrixXd::Identity(m, l);
    }

    // 4. Project A onto the low-dimensional subspace: B = Q^T * A (l x n, BLAS-3 GEMM)
    Eigen::MatrixXd B = Q.transpose() * A;

    // 5. Compute deterministic Thin SVD on the small matrix B (l x n)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_B(B, Eigen::ComputeThinU | Eigen::ComputeThinV);

    // 6. Recover left singular vectors U = Q * U_tilde (BLAS-3 GEMM) and truncate to target_rank
    const Eigen::Index k = std::min(target_rank, l);
    Eigen::MatrixXd U = (Q * svd_B.matrixU()).leftCols(k);
    Eigen::VectorXd S = svd_B.singularValues().head(k);
    Eigen::MatrixXd V = svd_B.matrixV().leftCols(k);

    return {U, S, V};
}

int main() {
    // Example: 2000 x 1000 matrix with true rank 15
    const Eigen::Index m = 2000;
    const Eigen::Index n = 1000;
    const Eigen::Index true_rank = 15;

    Eigen::MatrixXd U_true = generateGaussianMatrix(m, true_rank, 1);
    Eigen::MatrixXd V_true = generateGaussianMatrix(n, true_rank, 2);
    Eigen::MatrixXd A = U_true * V_true.transpose();

    // Compute rank-15 rSVD
    RSVDResult res = randomizedSVD(A, /*target_rank=*/15, /*oversample=*/10, /*power_iters=*/2);

    // Verify reconstruction error
    Eigen::MatrixXd A_approx = res.U * res.S.asDiagonal() * res.V.transpose();
    double rel_error = (A - A_approx).norm() / A.norm();

    std::cout << "Top 5 singular values:\n" << res.S.head(5).transpose() << "\n\n";
    std::cout << "Relative Frobenius reconstruction error: " << rel_error << "\n";

    return 0;
}