#include <RandLAPACK.hh>
#include <Random123/philox.h>
#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

struct BenchMetrics {
    double rel_err;
    double u_ortho;
    double v_ortho;
    double avg_ms;
    int64_t k_out;   // actual rank returned by the solver
};


using UMap  = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                             Eigen::ColMajor>>;
using VTMap = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                             Eigen::RowMajor>>;


BenchMetrics runRandLAPACK_RSVD(const Eigen::MatrixXd& A_eig,
                                int64_t k,
                                int64_t oversample,
                                int64_t power_iters,
                                double tol,
                                int trials = 5) {
    const int64_t m = A_eig.rows();
    const int64_t n = A_eig.cols();
    const double norm_A = A_eig.norm();

    // Sketch width = k + oversample (RandLAPACK block_sz is the *block* width;
    // verify against your version's RSVD ctor. Many versions take the total
    // sketch width or block width + p. Here we pass block_sz = k and rely on
    // RS's p parameter for oversampling.)
    const int64_t block_sz = k;

    std::vector<double> A_buf(A_eig.data(), A_eig.data() + m * n);
    std::vector<double> U(m * (k + oversample), 0.0);
    std::vector<double> S(k + oversample, 0.0);
    std::vector<double> VT((k + oversample) * n, 0.0);

    using RNG = r123::Philox4x64;
    RandLAPACK::CholQRQ<double> stab_obj(/*cond_check=*/false, /*verbosity=*/0);
    // p = oversample, q = power_iters
    RandLAPACK::RS<double, RNG> rs_obj(stab_obj,
                                       /*p=*/oversample,
                                       /*q=*/power_iters,
                                       /*verb=*/false,
                                       /*cond=*/false);
    RandLAPACK::RF<double, RNG> rf_obj(rs_obj, stab_obj, /*verb=*/false, /*cond=*/false);
    RandLAPACK::QB<double, RNG> qb_obj(rf_obj, stab_obj,
                                       /*cond_check=*/false, /*orth_check=*/false);
    RandLAPACK::RSVD<double, RNG> rsvd_solver(qb_obj, block_sz);

    double* U_ptr  = U.data();
    double* S_ptr  = S.data();
    double* VT_ptr = VT.data();

    // ---- Warmup on a *copy* so it cannot corrupt trial 0's input ------------
    {
        std::vector<double> A_warm(A_eig.data(), A_eig.data() + m * n);
        int64_t k_warm = k + oversample;
        RandBLAS::RNGState<RNG> warm_state(42);
        rsvd_solver.call(m, n, A_warm.data(), k_warm, tol,
                         U_ptr, S_ptr, VT_ptr, warm_state);
    }

    double total_ms = 0.0;
    double sum_rel_err = 0.0, sum_u_ortho = 0.0, sum_v_ortho = 0.0;
    int64_t last_k_out = k;

    for (int t = 0; t < trials; ++t) {
        std::copy(A_eig.data(), A_eig.data() + m * n, A_buf.begin());

        // Zero outputs so stale warmup data can't leak into a shorter k_out.
        std::fill(U.begin(),  U.end(),  0.0);
        std::fill(S.begin(),  S.end(),  0.0);
        std::fill(VT.begin(), VT.end(), 0.0);

        U_ptr  = U.data();
        S_ptr  = S.data();
        VT_ptr = VT.data();
        int64_t k_out = k + oversample;   // solver may reduce this adaptively

        RandBLAS::RNGState<RNG> trial_state(1000 + t);

        auto t0 = std::chrono::steady_clock::now();
        rsvd_solver.call(m, n, A_buf.data(), k_out, tol,
                         U_ptr, S_ptr, VT_ptr, trial_state);
        auto t1 = std::chrono::steady_clock::now();

        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        last_k_out = k_out;

        // ---- Correct-layout maps --------------------------------------------
        UMap  U_map(U_ptr,  m, k_out);
        Eigen::Map<const Eigen::VectorXd> S_map(S_ptr, k_out);
        VTMap VT_map(VT_ptr, k_out, n);

        // Sanity check: A_approx should be approximately rank-k_out and its
        // Frobenius norm should be <= norm_A (up to roundoff). If this prints
        // large values, the layout assumption is wrong for your RLAPACK build.
        Eigen::MatrixXd A_approx = U_map * S_map.asDiagonal() * VT_map;
        double approx_norm = A_approx.norm();
        if (approx_norm > 2.0 * norm_A + 1e-9) {
            std::cerr << "[warn] A_approx norm=" << approx_norm
                      << " >> norm_A=" << norm_A
                      << " — check U/VT storage layout.\n";
        }

        double rel_err = (norm_A > 0.0) ? (A_eig - A_approx).norm() / norm_A : 0.0;

        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(k_out, k_out);
        double u_ortho = (U_map.transpose() * U_map - I).norm();
        double v_ortho = (VT_map * VT_map.transpose() - I).norm();

        sum_rel_err  += rel_err;
        sum_u_ortho  += u_ortho;
        sum_v_ortho  += v_ortho;
    }

    return {sum_rel_err / trials,
            sum_u_ortho / trials,
            sum_v_ortho / trials,
            total_ms / trials,
            last_k_out};
}


int main() {
    // ---- Pin threads so timings are reproducible ---------------------------
    const int nthreads = omp_get_max_threads();
    omp_set_num_threads(nthreads);
    Eigen::setNbThreads(nthreads);   // keep Eigen ops on the same thread pool

    std::cout << "====================================================================================\n";
    std::cout << "RandLAPACK Reference Baseline | OpenMP Threads: " << nthreads << "\n";
    std::cout << "====================================================================================\n";

    const int64_t m = 6000;
    const int64_t n = 4000;
    const int64_t k = 40;
    const int64_t oversample = 10;
    const int64_t power_iters = 2;
    const int trials = 5;

    // Deterministic dense test matrix
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    Eigen::MatrixXd A_dense(m, n);
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i)
            A_dense(i, j) = dist(rng);

    BenchMetrics res = runRandLAPACK_RSVD(A_dense,
                                          /*k=*/k,
                                          /*oversample=*/oversample,
                                          /*power_iters=*/power_iters,
                                          /*tol=*/1e-12,
                                          /*trials=*/trials);

    std::cout << std::left << std::setw(40)
              << ("Dense (6000x4000, k=" + std::to_string(k) +
                  ", p=" + std::to_string(oversample) +
                  ", q=" + std::to_string(power_iters) + ")")
              << " | Avg Time: " << std::fixed << std::setprecision(2)
              << std::setw(7) << res.avg_ms << " ms"
              << " | k_out: " << res.k_out
              << " | Rel Err: " << std::scientific << std::setprecision(2) << res.rel_err
              << " | U-Ortho: " << res.u_ortho
              << " | V-Ortho: " << res.v_ortho << "\n";

    return 0;
}