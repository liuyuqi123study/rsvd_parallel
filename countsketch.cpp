#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <random>
#include <vector>

/**
 * Computes Y = A * S in O(nnz(A)) time where S is an (n x l) CountSketch matrix.
 */
Eigen::MatrixXd countSketchSparse(const Eigen::SparseMatrix<double>& A,
                                  Eigen::Index l,
                                  unsigned int seed = 42) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();

    std::mt19937_64 gen(seed);
    std::uniform_int_distribution<Eigen::Index> bucket_dist(0, l - 1);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    // Precompute hash bucket and sign for each column of A
    std::vector<Eigen::Index> h(n);
    std::vector<double> sign(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        h[j] = bucket_dist(gen);
        sign[j] = sign_dist(gen) ? 1.0 : -1.0;
    }

    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(m, l);

    // Iterate over non-zeros (assumes column-major SparseMatrix)
    for (Eigen::Index j = 0; j < A.outerSize(); ++j) {
        const Eigen::Index target_col = h[j];
        const double s = sign[j];
        for (Eigen::SparseMatrix<double>::InnerIterator it(A, j); it; ++it) {
            Y(it.row(), target_col) += s * it.value();
        }
    }
    return Y;
}