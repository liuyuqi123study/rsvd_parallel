#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <parlay/parallel.h>
#include <parlay/random.h>
#include <parlay/sequence.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using SparseRowMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;

/**
 * Case 1: Sparse Low-Rank + Noise (Topic / Term-Document / Recommender Model)
 * Constructs A = U_sparse * Sigma * V_sparse^T + E_sparse, where U and V have sparse,
 * localized support (e.g., latent topics or user/item clusters), plus background noise.
 */
SparseRowMat generateSparseLatentTopicMatrix(Eigen::Index m, Eigen::Index n,
                                            Eigen::Index true_rank,
                                            Eigen::Index nnz_per_factor = 40,
                                            double noise_density = 1e-4,
                                            double noise_level = 1e-2,
                                            size_t seed = 42) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<Eigen::Index> row_dist(0, m - 1);
    std::uniform_int_distribution<Eigen::Index> col_dist(0, n - 1);
    std::normal_distribution<double> val_dist(0.0, 1.0);

    std::vector<Eigen::Triplet<double>> triplets;
    size_t est_nnz = static_cast<size_t>(true_rank) * nnz_per_factor * nnz_per_factor +
                     static_cast<size_t>(m * n * noise_density);
    triplets.reserve(est_nnz);

    // 1. Add sparse rank-1 outer products with decaying singular values
    for (Eigen::Index r = 0; r < true_rank; ++r) {
        double sigma = 100.0 * std::pow(0.85, r); // Smooth exponential decay

        std::vector<std::pair<Eigen::Index, double>> u_entries(nnz_per_factor);
        std::vector<std::pair<Eigen::Index, double>> v_entries(nnz_per_factor);

        double u_norm = 0.0, v_norm = 0.0;
        for (Eigen::Index idx = 0; idx < nnz_per_factor; ++idx) {
            double u_val = val_dist(rng);
            double v_val = val_dist(rng);
            u_entries[idx] = {row_dist(rng), u_val};
            v_entries[idx] = {col_dist(rng), v_val};
            u_norm += u_val * u_val;
            v_norm += v_val * v_val;
        }
        double scale = sigma / (std::sqrt(u_norm) * std::sqrt(v_norm));

        for (const auto& [i, u_val] : u_entries) {
            for (const auto& [j, v_val] : v_entries) {
                triplets.emplace_back(i, j, scale * u_val * v_val);
            }
        }
    }

    // 2. Add sparse background noise
    Eigen::Index num_noise = static_cast<Eigen::Index>(m * n * noise_density);
    for (Eigen::Index idx = 0; idx < num_noise; ++idx) {
        triplets.emplace_back(row_dist(rng), col_dist(rng), noise_level * val_dist(rng));
    }

    SparseRowMat A(m, n);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();
    return A;
}

/**
 * Case 2: Power-Law / Skewed Degree Graph Adjacency Matrix (Adversarial for CountSketch)
 * Simulates social/web graphs where a few "hub" columns have thousands of non-zeros
 * while most columns have only a few. Tests hash-collision resilience in CountSketch.
 */
SparseRowMat generatePowerLawGraphMatrix(Eigen::Index m, Eigen::Index n,
                                         Eigen::Index num_hubs = 15,
                                         Eigen::Index hub_degree = 500,
                                         Eigen::Index avg_bg_degree = 5,
                                         size_t seed = 123) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<Eigen::Index> row_dist(0, m - 1);
    std::uniform_int_distribution<Eigen::Index> col_dist(0, n - 1);
    std::normal_distribution<double> val_dist(0.0, 1.0);

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(num_hubs * hub_degree + n * avg_bg_degree);

    // Heavy-hitter hub columns (spread across column indices)
    Eigen::Index stride = std::max<Eigen::Index>(1, n / (num_hubs + 1));
    for (Eigen::Index h = 0; h < num_hubs; ++h) {
        Eigen::Index hub_col = (h + 1) * stride;
        double weight = 25.0 / std::sqrt(double(h + 1));
        for (Eigen::Index e = 0; e < hub_degree; ++e) {
            triplets.emplace_back(row_dist(rng), hub_col, weight * (1.0 + 0.2 * val_dist(rng)));
        }
    }

    // Light sparse background edges
    for (Eigen::Index idx = 0; idx < n * avg_bg_degree; ++idx) {
        triplets.emplace_back(row_dist(rng), col_dist(rng), 0.05 * val_dist(rng));
    }

    SparseRowMat A(m, n);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();
    return A;
}

/**
 * Case 3: Banded / 2D Laplacian Stencil Matrix (PDE / Scientific Computing Workload)
 * Produces a structured pentadiagonal-style sparse matrix with slow singular value decay,
 * ideal for benchmarking power iterations (q = 1, 2, 3) and SpMM thread scaling.
 */
SparseRowMat generate2DLaplacianMatrix(Eigen::Index grid_dim) {
    const Eigen::Index N = grid_dim * grid_dim;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(5 * N);

    for (Eigen::Index r = 0; r < grid_dim; ++r) {
        for (Eigen::Index c = 0; c < grid_dim; ++c) {
            Eigen::Index idx = r * grid_dim + c;
            triplets.emplace_back(idx, idx, 4.0);
            if (r > 0)            triplets.emplace_back(idx, idx - grid_dim, -1.0);
            if (r + 1 < grid_dim) triplets.emplace_back(idx, idx + grid_dim, -1.0);
            if (c > 0)            triplets.emplace_back(idx, idx - 1, -1.0);
            if (c + 1 < grid_dim) triplets.emplace_back(idx, idx + 1, -1.0);
        }
    }

    SparseRowMat A(N, N);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();
    return A;
}