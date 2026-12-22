// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// =============================================================================
//  perf/kernel.cpp — the algebraic kernel of an element assembly
// =============================================================================
//
//  perf/hotpath.cpp shows that on a Hex27 cell the geometric block (shape-function
//  derivatives, Jacobian, determinant, B) is only about 12 % of a tangent
//  assembly and the product  K += w |J| B^T C B  is the remaining 88 %, running
//  at roughly 2 GFLOP/s.  This benchmark asks why and what recovers the gap.
//
//  Variants, all computing the same 81x81 element tangent from 27 integration
//  points with a 6x6 material tangent:
//
//    A  dynamic B (6 x Dynamic), expression  B^T C B          — the path of the elements
//    B  fixed-size B (6 x 81), same expression
//    C  fixed-size B, temporary CB hoisted, noalias
//    D  node-block accumulation, exploiting that B has 9 nonzeros
//       out of 18 per node block and that K is symmetric
//    E  symmetric rank update on the Cholesky factor of C
//
//  Build: cmake --build --preset release --target fall_n_perf_kernel
//  Run:   build-release/fall_n_perf_kernel [repetitions]
// =============================================================================

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <chrono>
#include <cstdio>
#include <print>
#include <random>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int num_nodes = 27;           // nodes per cell
constexpr int num_dofs = 3 * num_nodes; // 81
constexpr int num_points = 27;          // integration points

using Bdyn = Eigen::Matrix<double, 6, Eigen::Dynamic>;
using Bfix = Eigen::Matrix<double, 6, num_dofs>;
using Kfix = Eigen::Matrix<double, num_dofs, num_dofs>;
using C6 = Eigen::Matrix<double, 6, 6>;

template <typename F>
double time_it(int reps, F&& f)
{
    const auto t0 = Clock::now();
    for (int i = 0; i < reps; ++i)
        f();
    const auto t1 = Clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

//  A B matrix with the sparsity a 3D displacement element really has:
//  per node I the block is [[gx,0,0],[0,gy,0],[0,0,gz],[0,gz,gy],[gz,0,gx],[gy,gx,0]].
void fill_B(Eigen::Ref<Eigen::Matrix<double, 6, Eigen::Dynamic>> B,
            const std::vector<std::array<double, 3>>& grad)
{
    B.setZero();
    for (int I = 0; I < num_nodes; ++I) {
        const double gx = grad[static_cast<std::size_t>(I)][0];
        const double gy = grad[static_cast<std::size_t>(I)][1];
        const double gz = grad[static_cast<std::size_t>(I)][2];
        const int k = 3 * I;
        B(0, k) = gx;
        B(1, k + 1) = gy;
        B(2, k + 2) = gz;
        B(3, k + 1) = gz;
        B(3, k + 2) = gy;
        B(4, k) = gz;
        B(4, k + 2) = gx;
        B(5, k) = gy;
        B(5, k + 1) = gx;
    }
}

} // namespace

int main(int argc, char** argv)
{
    const int reps = argc > 1 ? std::atoi(argv[1]) : 3000;

    std::mt19937 rng{42};
    std::uniform_real_distribution<double> dis{-10.0, 10.0};

    std::vector<std::vector<std::array<double, 3>>> grads(num_points);
    std::vector<double> wJ(num_points);
    for (int gp = 0; gp < num_points; ++gp) {
        grads[static_cast<std::size_t>(gp)].resize(num_nodes);
        for (int I = 0; I < num_nodes; ++I)
            grads[static_cast<std::size_t>(gp)][static_cast<std::size_t>(I)] = {dis(rng), dis(rng),
                                                                                dis(rng)};
        wJ[static_cast<std::size_t>(gp)] = 1.0e-6 * (1.0 + 0.01 * gp);
    }

    std::vector<Bdyn> Bd(num_points, Bdyn(6, num_dofs));
    std::vector<Bfix> Bf(num_points);
    for (int gp = 0; gp < num_points; ++gp) {
        fill_B(Bd[static_cast<std::size_t>(gp)], grads[static_cast<std::size_t>(gp)]);
        Bf[static_cast<std::size_t>(gp)] = Bd[static_cast<std::size_t>(gp)];
    }

    C6 C = C6::Zero();
    { // a realistic symmetric positive-definite isotropic tangent
        const double E = 3.0e4, nu = 0.2;
        const double lam = E * nu / ((1 + nu) * (1 - 2 * nu));
        const double mu = E / (2 * (1 + nu));
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                C(i, j) = lam;
            C(i, i) += 2 * mu;
            C(3 + i, 3 + i) = mu;
        }
    }
    const Eigen::LLT<C6> llt(C);
    const C6 L = llt.matrixL();

    double sink = 0.0;

    // ── A: dynamic B, plain expression (today's path) ───────────────────────
    Eigen::MatrixXd Ka(num_dofs, num_dofs);
    const double tA = time_it(reps, [&] {
        Ka.setZero();
        for (int gp = 0; gp < num_points; ++gp)
            Ka += wJ[static_cast<std::size_t>(gp)] * (Bd[static_cast<std::size_t>(gp)].transpose() *
                                                      C * Bd[static_cast<std::size_t>(gp)]);
        sink += Ka(0, 0);
    });

    // ── B: fixed-size B, same expression ───────────────────────────────────
    Kfix Kb;
    const double tB = time_it(reps, [&] {
        Kb.setZero();
        for (int gp = 0; gp < num_points; ++gp)
            Kb += wJ[static_cast<std::size_t>(gp)] * (Bf[static_cast<std::size_t>(gp)].transpose() *
                                                      C * Bf[static_cast<std::size_t>(gp)]);
        sink += Kb(0, 0);
    });

    // ── C: fixed-size, hoisted C*B, noalias ────────────────────────────────
    Kfix Kc;
    Bfix CB;
    const double tC = time_it(reps, [&] {
        Kc.setZero();
        for (int gp = 0; gp < num_points; ++gp) {
            CB.noalias() = C * Bf[static_cast<std::size_t>(gp)];
            Kc.noalias() += wJ[static_cast<std::size_t>(gp)] *
                            (Bf[static_cast<std::size_t>(gp)].transpose() * CB);
        }
        sink += Kc(0, 0);
    });

    // ── D: node-block accumulation exploiting the B sparsity and symmetry ──
    Kfix Kd;
    const double tD = time_it(reps, [&] {
        Kd.setZero();
        for (int gp = 0; gp < num_points; ++gp) {
            const auto& g = grads[static_cast<std::size_t>(gp)];
            const double w = wJ[static_cast<std::size_t>(gp)];
            //  CB_I = C * B_I  (6x3), built from the nine nonzeros of B_I
            std::array<Eigen::Matrix<double, 6, 3>, num_nodes> CB_blocks;
            for (int I = 0; I < num_nodes; ++I) {
                const double gx = g[static_cast<std::size_t>(I)][0];
                const double gy = g[static_cast<std::size_t>(I)][1];
                const double gz = g[static_cast<std::size_t>(I)][2];
                auto& M = CB_blocks[static_cast<std::size_t>(I)];
                for (int r = 0; r < 6; ++r) {
                    M(r, 0) = C(r, 0) * gx + C(r, 4) * gz + C(r, 5) * gy;
                    M(r, 1) = C(r, 1) * gy + C(r, 3) * gz + C(r, 5) * gx;
                    M(r, 2) = C(r, 2) * gz + C(r, 3) * gy + C(r, 4) * gx;
                }
            }
            for (int I = 0; I < num_nodes; ++I) {
                const double gx = g[static_cast<std::size_t>(I)][0];
                const double gy = g[static_cast<std::size_t>(I)][1];
                const double gz = g[static_cast<std::size_t>(I)][2];
                for (int J = I; J < num_nodes; ++J) {
                    const auto& M = CB_blocks[static_cast<std::size_t>(J)];
                    Eigen::Matrix<double, 3, 3> blk;
                    for (int c = 0; c < 3; ++c) {
                        blk(0, c) = gx * M(0, c) + gz * M(4, c) + gy * M(5, c);
                        blk(1, c) = gy * M(1, c) + gz * M(3, c) + gx * M(5, c);
                        blk(2, c) = gz * M(2, c) + gy * M(3, c) + gx * M(4, c);
                    }
                    Kd.block<3, 3>(3 * I, 3 * J) += w * blk;
                }
            }
        }
        //  mirror the lower triangle
        for (int I = 0; I < num_nodes; ++I)
            for (int J = I + 1; J < num_nodes; ++J)
                Kd.block<3, 3>(3 * J, 3 * I) = Kd.block<3, 3>(3 * I, 3 * J).transpose();
        sink += Kd(0, 0);
    });

    // ── E: symmetric rank update on the Cholesky factor of C ───────────────
    Kfix Ke;
    Bfix LB;
    const double tE = time_it(reps, [&] {
        Ke.setZero();
        for (int gp = 0; gp < num_points; ++gp) {
            LB.noalias() = L.transpose() * Bf[static_cast<std::size_t>(gp)];
            Ke.selfadjointView<Eigen::Lower>().rankUpdate(LB.transpose(),
                                                          wJ[static_cast<std::size_t>(gp)]);
        }
        Ke.triangularView<Eigen::Upper>() = Ke.transpose();
        sink += Ke(0, 0);
    });

    //  correctness: every variant must reproduce A
    const double eA = (Kb - Ka).norm() / Ka.norm();
    const double eC = (Kc - Ka).norm() / Ka.norm();
    const double eD = (Kd - Ka).norm() / Ka.norm();
    const double eE = (Ke - Ka).norm() / Ka.norm();

    const double us = 1.0e6 / static_cast<double>(reps);
    //  flops of the dense form: per gp, 6*6*81 (C*B) + 81*6*81 (B^T (CB))
    const double flops =
        static_cast<double>(num_points) * (6.0 * 6 * num_dofs + 1.0 * num_dofs * 6 * num_dofs);
    std::println("element tangent, {} integration points, {} dof, dense flops {:.0f}", num_points,
                 num_dofs, flops);
    std::println("");
    std::println("  variant                                    us     GFLOP/s   rel.err");
    std::println("  A dynamic B, B^T C B (today)         {:9.2f}  {:9.2f}   {:.1e}", tA * us,
                 flops * reps / tA * 1e-9, 0.0);
    std::println("  B fixed-size B                       {:9.2f}  {:9.2f}   {:.1e}", tB * us,
                 flops * reps / tB * 1e-9, eA);
    std::println("  C fixed-size, hoisted C*B, noalias   {:9.2f}  {:9.2f}   {:.1e}", tC * us,
                 flops * reps / tC * 1e-9, eC);
    std::println("  D node blocks, sparsity + symmetry   {:9.2f}  {:9.2f}   {:.1e}", tD * us,
                 flops * reps / tD * 1e-9, eD);
    std::println("  E symmetric rank update              {:9.2f}  {:9.2f}   {:.1e}", tE * us,
                 flops * reps / tE * 1e-9, eE);
    std::println("");
    std::println("  best speed-up over today             {:9.2f} x",
                 tA / std::min({tB, tC, tD, tE}));
    std::println("(sink {:.3e})", sink);
    return 0;
}
