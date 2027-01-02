// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// =============================================================================
//  perf/alloc.cpp — heap allocation traffic of the element hot path
// =============================================================================
//
//  How much the assembly path allocates per element, per integration point and
//  per Newton iteration.  Both allocation routes are intercepted, because they
//  are different routes:
//
//    * operator new / delete          — std::vector, std::unique_ptr, the
//                                       type-erased Material<> pimpl
//    * malloc / free (linker --wrap)  — Eigen's dynamic matrix storage, which
//                                       goes through internal::aligned_malloc
//                                       and never touches operator new
//
//  Measured on the Hex27 cell with 3x3x3 Gauss-Legendre and cyclic crack-band
//  concrete — the cell of the reduced-column and building local models.
//
//  Also compares four ways of writing the same element tangent and reports,
//  for each, the maximum absolute difference against the current path.  A zero
//  difference means the change is bit-for-bit; anything else changes numerics.
//
//  Build: cmake --build --preset release --target fall_n_perf_alloc
//  Run:   build-release/fall_n_perf_alloc [repetitions]
// =============================================================================

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/math/Tensor2.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

#include <Eigen/Dense>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <print>
#include <vector>

using namespace fall_n;

// ── counting allocators ──────────────────────────────────────────────────────

extern "C" void* __real_malloc(std::size_t);
extern "C" void __real_free(void*);
extern "C" void* __real_calloc(std::size_t, std::size_t);
extern "C" void* __real_realloc(void*, std::size_t);

namespace {
struct AllocStats {
    std::size_t operator_calls{0};
    std::size_t operator_bytes{0};
    std::size_t malloc_calls{0};
    std::size_t malloc_bytes{0};
    std::size_t frees{0};
    bool on{false};
};
AllocStats g_stats;
} // namespace

extern "C" void* __wrap_malloc(std::size_t n)
{
    if (g_stats.on) {
        ++g_stats.malloc_calls;
        g_stats.malloc_bytes += n;
    }
    return __real_malloc(n);
}
extern "C" void __wrap_free(void* p)
{
    if (g_stats.on && p)
        ++g_stats.frees;
    __real_free(p);
}
extern "C" void* __wrap_calloc(std::size_t a, std::size_t b)
{
    if (g_stats.on) {
        ++g_stats.malloc_calls;
        g_stats.malloc_bytes += a * b;
    }
    return __real_calloc(a, b);
}
extern "C" void* __wrap_realloc(void* p, std::size_t n)
{
    if (g_stats.on) {
        ++g_stats.malloc_calls;
        g_stats.malloc_bytes += n;
    }
    return __real_realloc(p, n);
}

void* operator new(std::size_t n)
{
    if (g_stats.on) {
        ++g_stats.operator_calls;
        g_stats.operator_bytes += n;
    }
    void* p = __real_malloc(n ? n : 1);
    if (!p)
        throw std::bad_alloc{};
    return p;
}
void* operator new[](std::size_t n)
{
    return ::operator new(n);
}
void operator delete(void* p) noexcept
{
    if (g_stats.on && p)
        ++g_stats.frees;
    __real_free(p);
}
void operator delete[](void* p) noexcept
{
    ::operator delete(p);
}
void operator delete(void* p, std::size_t) noexcept
{
    ::operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
    ::operator delete(p);
}

namespace {

using Clock = std::chrono::steady_clock;

void reset()
{
    g_stats = AllocStats{};
    g_stats.on = true;
}

struct Snap {
    std::size_t count;
    std::size_t bytes;
};

Snap report(const char* label)
{
    g_stats.on = false;
    const std::size_t c = g_stats.operator_calls + g_stats.malloc_calls;
    const std::size_t b = g_stats.operator_bytes + g_stats.malloc_bytes;
    std::println("  {:<46} {:6} allocs ({:4} new + {:4} malloc), {:9} bytes", label, c,
                 g_stats.operator_calls, g_stats.malloc_calls, b);
    return {c, b};
}

} // namespace

int main(int argc, char** argv)
{
    const int reps = argc > 1 ? std::atoi(argv[1]) : 1000;

    constexpr std::size_t DIM = 3;
    using Hex27 = mesh::Lagrange<3, 3, 3, 3>;
    using Quadrature = gauss::Legendre<3, 3, 3>;

    constexpr double h = 60.0; // mm — the local models work in mm/MPa
    std::vector<geom::Vertex<DIM>> nodes;
    nodes.reserve(27);
    std::size_t id = 0;
    for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t i = 0; i < 3; ++i)
                nodes.emplace_back(id++, std::array<double, 3>{0.5 * h * static_cast<double>(i),
                                                               0.5 * h * static_cast<double>(j),
                                                               0.5 * h * static_cast<double>(k)});

    Hex27 cell{};
    for (std::size_t n = 0; n < 27; ++n)
        cell.bind_point(n, &nodes[n]);
    mesh::Cell<DIM> geo{Hex27{cell}, Quadrature{}};
    geo.setup_integration_points(0);

    const std::size_t ngp = geo.num_points();
    const std::size_t nn = geo.num_nodes();
    const std::size_t ndof = DIM * nn;

    std::println("Hex27 cell: {} nodes, {} integration points, {} dof", nn, ngp, ndof);
    std::println("");

    Material<mat::Solid3D> material{mat::CyclicCrackBand3D{
        {.fc = 30.0, .E = 30000.0, .nu = 0.2, .ft = 3.0, .Gf = 0.06, .band_width = 60.0}}};

    using SolidElement = elem::Continuum<mat::Solid3D, kin::SmallStrain>;
    SolidElement elem{&geo, material};

    Eigen::VectorXd u_e(static_cast<Eigen::Index>(ndof));
    for (Eigen::Index i = 0; i < u_e.size(); ++i)
        u_e(i) = 1.0e-4 * static_cast<double>((i % 7) - 3);

    auto K_warm = elem.K_T(u_e);
    auto f_warm = elem.internal_force(u_e);

    std::println("Heap traffic on the assembly path (measured):");

    std::array<double, DIM> Xi0{};
    {
        const auto xi = geo.xi(0);
        for (std::size_t k = 0; k < DIM; ++k)
            Xi0[k] = xi[k];
    }
    mesh::Cell<DIM>::gradient_type dN_dX(static_cast<Eigen::Index>(nn),
                                         static_cast<Eigen::Index>(DIM));

    {
        reset();
        auto g = kin::material_gradients<DIM>(&geo, nn, Xi0);
        report("physical_gradients, one Gauss point");
        if (g(0, 0) == 12345.0)
            std::println("");
    }
    {
        reset();
        (void)geo.gradients(0, dN_dX);
        report("Cell::gradients in the memory of the caller, one Gauss point");
        if (dN_dX(0, 0) == 12345.0)
            std::println("");
    }
    {
        reset();
        auto B = kin::SmallStrain::b_matrix<DIM>(dN_dX, DIM);
        report("compute_B, one Gauss point");
        if (B(0, 0) == 12345.0)
            std::println("");
    }
    {
        reset();
        auto kin = kin::SmallStrain::evaluate<DIM>(dN_dX, DIM, u_e);
        report("SmallStrain::evaluate, one Gauss point");
        if (kin.detF == 12345.0)
            std::println("");
    }
    {
        reset();
        auto ct = elem.points().initial_tangent(0);
        report("material tangent call, one Gauss point");
        if (ct(0, 0) == 12345.0)
            std::println("");
    }

    reset();
    auto K_e = elem.K_T(u_e);
    const auto tan = report("compute_tangent_stiffness_matrix, 27 gp");

    reset();
    auto f_e = elem.internal_force(u_e);
    const auto res = report("compute_internal_force_vector, 27 gp");

    reset();
    {
        SolidElement copy = elem;
        if (copy.num_nodes() == 12345)
            std::println("");
    }
    const auto cp = report("copy of one ContinuumElement (checkpoint)");

    reset();
    {
        Element<3> fe{elem};
        Element<3> fe2{fe};
        if (fe2.num_nodes() == 12345)
            std::println("");
    }
    report("copy of one FEM_Element (type-erased checkpoint)");

    const auto point = material.point();
    reset();
    {
        const auto pcopy = point;
        if (pcopy.takes_variables() && false)
            std::println("");
    }
    report("copy of one material point (one Gauss point)");

    // Does the "persistent scratch" in NLAnalysis::FormJacobian actually reuse
    // storage?  elem_K[e] = elem.compute_tangent_stiffness_matrix(u_e) is a
    // move-assignment from a prvalue: Eigen swaps buffers, so the callee still
    // allocates and the scratch entry's old buffer is freed.
    std::vector<Eigen::MatrixXd> scratchK(1);
    std::vector<Eigen::VectorXd> scratchU(1);
    scratchK[0] = Eigen::MatrixXd::Zero(81, 81);
    scratchU[0] = Eigen::VectorXd::Zero(81);
    auto make_K = [&]() { return Eigen::MatrixXd(Eigen::MatrixXd::Zero(81, 81)); };
    scratchK[0] = make_K();
    std::println("");
    std::println("Does the NLAnalysis element scratch really reuse storage?");
    reset();
    scratchK[0] = make_K();
    report("elem_K[e] = <prvalue MatrixXd(81,81)>");
    reset();
    scratchK[0].setZero();
    report("elem_K[e].setZero() into the warm buffer");

    // =========================================================================
    //  Four spellings of the same element tangent
    // =========================================================================
    using Bfix = Eigen::Matrix<double, 6, 81>;
    using Kfix = Eigen::Matrix<double, 81, 81>;
    using Bdyn = Eigen::Matrix<double, 6, Eigen::Dynamic>;

    Kfix K_fix_same;               // fixed B, expression untouched
    Kfix K_fix_hoist;              // fixed B, hoisted C*B with noalias
    Eigen::MatrixXd K_map(81, 81); // dynamic B over a reused buffer, expression untouched
    Bfix B_fixed;
    Bfix CB;
    Bdyn B_reused(6, 81);
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad_buf(27, 3);

    auto fill_grad = [&](const std::array<double, DIM>& Xi) {
        for (std::size_t I = 0; I < nn; ++I)
            for (std::size_t j = 0; j < DIM; ++j)
                grad_buf(static_cast<Eigen::Index>(I), static_cast<Eigen::Index>(j)) =
                    geo.shape_derivative(I, j, Xi);
        auto J = geo.jacobian(Xi);
        return (grad_buf * J.inverse()).eval();
    };

    auto fill_B = [&](auto& B, const auto& gphys) {
        B.setZero();
        for (std::size_t I = 0; I < nn; ++I) {
            const auto Ii = static_cast<Eigen::Index>(I);
            const auto ki = static_cast<Eigen::Index>(3 * I);
            B(0, ki) = gphys(Ii, 0);
            B(1, ki + 1) = gphys(Ii, 1);
            B(2, ki + 2) = gphys(Ii, 2);
            B(3, ki + 1) = gphys(Ii, 2);
            B(3, ki + 2) = gphys(Ii, 1);
            B(4, ki) = gphys(Ii, 2);
            B(4, ki + 2) = gphys(Ii, 0);
            B(5, ki) = gphys(Ii, 1);
            B(5, ki + 1) = gphys(Ii, 0);
        }
    };

    auto material_C = [&](std::size_t gp, const auto& B) {
        kin::Evaluation<DIM> kin;
        kin.B = B;
        kin.strain = B * u_e;
        kin.F = math::Tensor2<DIM>::identity();
        kin.detF = 1.0;
        auto ckin = kin::make_measures<kin::SmallStrain>(kin);
        return elem.points().tangent(gp, ckin);
    };

    // (B) fixed-size B, expression exactly as the element writes it today
    auto assemble_fix_same = [&]() {
        K_fix_same.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto ref_pt = geo.xi(gp);
            const double w = geo.weight(gp);
            const double Jdet = geo.measure_density(ref_pt);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = ref_pt[k];
            auto gphys = fill_grad(Xi);
            fill_B(B_fixed, gphys);
            auto C_t = material_C(gp, B_fixed);
            K_fix_same += w * Jdet * 1.0 * (B_fixed.transpose() * C_t * B_fixed);
        }
    };

    // (C) fixed-size B, hoisted C*B with noalias
    auto assemble_fix_hoist = [&]() {
        K_fix_hoist.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto ref_pt = geo.xi(gp);
            const double w = geo.weight(gp);
            const double Jdet = geo.measure_density(ref_pt);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = ref_pt[k];
            auto gphys = fill_grad(Xi);
            fill_B(B_fixed, gphys);
            auto C_t = material_C(gp, B_fixed);
            CB.noalias() = C_t * B_fixed;
            K_fix_hoist.noalias() += (w * Jdet) * (B_fixed.transpose() * CB);
        }
    };

    // (D) dynamic B reused across Gauss points, expression untouched.
    //     This is the pure "stop allocating" change: same types, same
    //     expression, same evaluation order — only the storage is reused.
    auto assemble_map_same = [&]() {
        K_map.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto ref_pt = geo.xi(gp);
            const double w = geo.weight(gp);
            const double Jdet = geo.measure_density(ref_pt);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = ref_pt[k];
            auto gphys = fill_grad(Xi);
            fill_B(B_reused, gphys);
            auto C_t = material_C(gp, B_reused);
            K_map += w * Jdet * 1.0 * (B_reused.transpose() * C_t * B_reused);
        }
    };

    // (E) reused dynamic B AND a reused 81x81 accumulator, expression otherwise
    //     untouched: the inner product still evaluates into K_tmp exactly as
    //     Eigen does today, but into storage that is allocated once.
    Eigen::MatrixXd K_noTmp(81, 81);
    Eigen::MatrixXd K_tmp(81, 81);
    auto assemble_no_tmp = [&]() {
        K_noTmp.setZero();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto ref_pt = geo.xi(gp);
            const double w = geo.weight(gp);
            const double Jdet = geo.measure_density(ref_pt);
            std::array<double, DIM> Xi{};
            for (std::size_t k = 0; k < DIM; ++k)
                Xi[k] = ref_pt[k];
            auto gphys = fill_grad(Xi);
            fill_B(B_reused, gphys);
            auto C_t = material_C(gp, B_reused);
            K_tmp.noalias() = B_reused.transpose() * C_t * B_reused;
            K_noTmp += w * Jdet * 1.0 * K_tmp;
        }
    };

    assemble_fix_same();
    assemble_fix_hoist();
    assemble_map_same();
    assemble_no_tmp();

    std::println("");
    std::println("Heap traffic of the rewrites (same 27-point loop):");
    reset();
    assemble_fix_same();
    report("(B) fixed-size B, expression untouched");
    reset();
    assemble_fix_hoist();
    report("(C) fixed-size B, hoisted C*B + noalias");
    reset();
    assemble_map_same();
    report("(D) reused dynamic B, expression untouched");
    reset();
    assemble_no_tmp();
    report("(E) (D) + reused 81x81 accumulator");

    const double scale = K_e.cwiseAbs().maxCoeff();
    auto diff = [&](const auto& K) { return (K_e - K).cwiseAbs().maxCoeff(); };

    std::println("");
    std::println("Difference against the current path (max |K_now - K_variant|), max |K| = {:.4e}:",
                 scale);
    std::println("  (B) fixed-size B, expression untouched   : {:.6e}  (rel {:.3e})",
                 diff(K_fix_same), diff(K_fix_same) / scale);
    std::println("  (C) fixed-size B, hoisted C*B + noalias  : {:.6e}  (rel {:.3e})",
                 diff(K_fix_hoist), diff(K_fix_hoist) / scale);
    std::println("  (D) reused dynamic B, expression untouched: {:.6e}  (rel {:.3e})", diff(K_map),
                 diff(K_map) / scale);
    std::println("  (E) (D) + reused 81x81 accumulator        : {:.6e}  (rel {:.3e})",
                 diff(K_noTmp), diff(K_noTmp) / scale);

    // ── timings ─────────────────────────────────────────────────────────────
    double sink = 0.0;
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        auto K = elem.K_T(u_e);
        sink += K(0, 0);
    }
    const auto t1 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        assemble_fix_same();
        sink += K_fix_same(0, 0);
    }
    const auto t2 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        assemble_fix_hoist();
        sink += K_fix_hoist(0, 0);
    }
    const auto t3 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        assemble_map_same();
        sink += K_map(0, 0);
    }
    const auto t4 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        assemble_no_tmp();
        sink += K_noTmp(0, 0);
    }
    const auto t5 = Clock::now();

    const double us = 1.0e6 / static_cast<double>(reps);
    const double t_cur = std::chrono::duration<double>(t1 - t0).count() * us;
    const double t_bs = std::chrono::duration<double>(t2 - t1).count() * us;
    const double t_ch = std::chrono::duration<double>(t3 - t2).count() * us;
    const double t_map = std::chrono::duration<double>(t4 - t3).count() * us;

    std::println("");
    std::println("One tangent assembly of this cell, microseconds:");
    std::println("  (A) current path                          : {:9.2f}", t_cur);
    std::println("  (B) fixed-size B, expression untouched    : {:9.2f}   ({:.2f} x)", t_bs,
                 t_cur / t_bs);
    std::println("  (C) fixed-size B, hoisted C*B + noalias   : {:9.2f}   ({:.2f} x)", t_ch,
                 t_cur / t_ch);
    std::println("  (D) reused dynamic B, expression untouched: {:9.2f}   ({:.2f} x)", t_map,
                 t_cur / t_map);
    const double t_ntp = std::chrono::duration<double>(t5 - t4).count() * us;
    std::println("  (E) (D) + reused 81x81 accumulator        : {:9.2f}   ({:.2f} x)", t_ntp,
                 t_cur / t_ntp);

    constexpr std::size_t NEL = 54;
    std::println("");
    std::println("Scaled to the 3x3x6 local domain ({} elements, 1458 Gauss points):", NEL);
    std::println("  one tangent assembly : {:8} allocations, {:10} bytes", tan.count * NEL,
                 tan.bytes * NEL);
    std::println("  one residual assembly: {:8} allocations, {:10} bytes", res.count * NEL,
                 res.bytes * NEL);
    std::println("  one checkpoint copy  : {:8} allocations, {:10} bytes", cp.count * NEL,
                 cp.bytes * NEL);
    std::println("");
    std::println("(sink {:.3e})", sink);
    return 0;
}
