// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// =============================================================================
//  perf/hotpath.cpp — where the time of a local-model solve goes
// =============================================================================
//
//  A two-scale analysis spends most of its solver time inside the local
//  models.  Inside a local model the cost is one assembly of the residual and
//  one of the tangent per Newton iteration, over every element and every
//  integration point.  This benchmark isolates the four ingredients of that
//  inner loop on a single Hex27 element with 3x3x3 Gauss-Legendre integration,
//  the cell of the reduced-column and building local models:
//
//    (1) shape-function derivative evaluation      dH_dx
//    (2) Jacobian, its determinant and the B matrix (the geometric block)
//    (3) the constitutive response and tangent
//    (4) the algebraic kernel  B^T C B  and its accumulation
//
//  For a small-strain analysis on a fixed mesh, (1) and (2) are CONSTANT over
//  the whole analysis and are nevertheless recomputed at every Gauss point of
//  every element at every Newton iteration.  The benchmark measures what that
//  costs and what caching them would save.
//
//  Build:  cmake --build --preset release --target fall_n_perf_hotpath
//  Run:    build-release/fall_n_perf_hotpath [repetitions]
// =============================================================================

#include <fall_n/geom/Vertex.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

#include <Eigen/Dense>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <vector>

using namespace fall_n;

namespace {

using Clock = std::chrono::steady_clock;

template <typename F>
double time_it(int reps, F&& f)
{
    const auto t0 = Clock::now();
    for (int i = 0; i < reps; ++i) {
        f();
    }
    const auto t1 = Clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

} // namespace

int main(int argc, char** argv)
{
    const int reps = argc > 1 ? std::atoi(argv[1]) : 2000;

    // ── One Hex27 cell of the size the local models use (about 60 mm) ───────
    constexpr std::size_t DIM = 3;
    using Hex27 = mesh::Lagrange<3, 3, 3, 3>;
    using Quadrature = gauss::Legendre<3, 3, 3>;

    constexpr double h = 0.06;
    std::vector<geom::Vertex<DIM>> nodes;
    nodes.reserve(27);
    std::size_t id = 0;
    for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                nodes.emplace_back(id++, std::array<double, 3>{0.5 * h * static_cast<double>(i),
                                                               0.5 * h * static_cast<double>(j),
                                                               0.5 * h * static_cast<double>(k)});
            }
        }
    }

    Hex27 cell{};
    for (std::size_t n = 0; n < 27; ++n) {
        cell.bind_point(n, &nodes[n]);
    }
    mesh::Cell<DIM> geo{Hex27{cell}, Quadrature{}};

    const std::size_t ngp = geo.num_points();
    const std::size_t nn = geo.num_nodes();
    const std::size_t ndof = DIM * nn;

    std::println("Hex27 cell: {} nodes, {} integration points, {} dof", nn, ngp, ndof);

    // ── (1) dH_dx alone ────────────────────────────────────────────────────
    double sink = 0.0;
    const double t_dh = time_it(reps, [&] {
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto xi = geo.xi(gp);
            for (std::size_t I = 0; I < nn; ++I) {
                for (std::size_t j = 0; j < DIM; ++j) {
                    sink += geo.shape_derivative(I, j, xi);
                }
            }
        }
    });

    // ── (2) Jacobian + determinant + B, as the element loop does it ────────
    const double t_geom = time_it(reps, [&] {
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto xi = geo.xi(gp);
            sink += geo.measure_density(xi);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = xi[k];
            auto B = kin::SmallStrain::b_matrix<DIM>(&geo, nn, DIM, Xi);
            sink += B(0, 0);
        }
    });

    // ── (3) the algebraic kernel with a cached B and a dense 6x6 tangent ────
    std::vector<Eigen::Matrix<double, 6, Eigen::Dynamic>> B_cache;
    std::vector<double> wJ_cache;
    B_cache.reserve(ngp);
    wJ_cache.reserve(ngp);
    for (std::size_t gp = 0; gp < ngp; ++gp) {
        const auto xi = geo.xi(gp);
        std::array<double, DIM> Xi{};
        for (std::size_t k = 0; k < DIM; ++k)
            Xi[k] = xi[k];
        B_cache.push_back(kin::SmallStrain::b_matrix<DIM>(&geo, nn, DIM, Xi));
        wJ_cache.push_back(geo.weight(gp) * geo.measure_density(xi));
    }
    Eigen::Matrix<double, 6, 6> C = Eigen::Matrix<double, 6, 6>::Identity() * 3.0e4;
    Eigen::MatrixXd K_e(ndof, ndof);
    const double t_kernel = time_it(reps, [&] {
        K_e.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            K_e += wJ_cache[gp] * (B_cache[gp].transpose() * C * B_cache[gp]);
        }
        sink += K_e(0, 0);
    });

    // ── (4) full geometric path plus kernel, i.e. what the element does now ─
    const double t_full = time_it(reps, [&] {
        Eigen::MatrixXd K(ndof, ndof);
        K.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto xi = geo.xi(gp);
            const double w = geo.weight(gp);
            const double Jdet = geo.measure_density(xi);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = xi[k];
            auto B = kin::SmallStrain::b_matrix<DIM>(&geo, nn, DIM, Xi);
            K += w * Jdet * (B.transpose() * C * B);
        }
        sink += K(0, 0);
    });

    const double us = 1.0e6 / static_cast<double>(reps);
    std::println("");
    std::println("per element assembly (all {} integration points), microseconds:", ngp);
    std::println("  (1) dH_dx only, {} calls          : {:9.2f}", ngp * nn * DIM, t_dh * us);
    std::println("  (2) Jacobian + detJ + B           : {:9.2f}", t_geom * us);
    std::println("  (3) cached B, kernel B^T C B      : {:9.2f}", t_kernel * us);
    std::println("  (4) geometry + kernel (as now)    : {:9.2f}", t_full * us);
    std::println("");
    std::println("  geometric share of the assembly   : {:6.1f} %",
                 100.0 * (t_full - t_kernel) / t_full);
    std::println("  speed-up if geometry is cached    : {:6.2f} x", t_full / t_kernel);
    std::println("");
    std::println("(sink {:.3e} — printed so the compiler cannot elide the work)", sink);
    return 0;
}
