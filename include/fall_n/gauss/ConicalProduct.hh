#pragma once

/// \file
/// Stroud conical product rule on the unit simplex in one to three dimensions.
///
/// detail::make_jacobi builds Gauss–Jacobi rules by the Golub–Welsch algorithm,
/// gauss::gauss_jacobi_01 maps them to [0, 1], gauss::make_conical combines one rule per
/// direction through the collapsed-coordinate (Duffy) map, and gauss::ConicalProduct stores
/// the result as a gauss::Rule. The weights are positive for every number of points.

#include <Eigen/Dense>
#include <array>
#include <vector>
#include <cmath>
#include <cassert>
#include <utility>
#include <span>

namespace fall_n::gauss::detail {


/// Nodes and weights of a Gauss–Jacobi rule on [−1, 1], the result of make_jacobi.
///
/// The rule approximates ∫₋₁¹ f(x) (1 − x)^α (1 + x)^β dx by Σ_i w_i f(x_i).
struct JacobiRule {
    std::vector<double> nodes;    ///< Nodes x_i in (−1, 1), ascending.
    std::vector<double> weights;  ///< Weights w_i, which include the weight function.
};


/// n-point Gauss–Jacobi rule on [−1, 1] for the weight (1 − x)^α (1 + x)^β, by Golub–Welsch.
///
/// The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix T of the monic
/// Jacobi polynomials, computed with Eigen's SelfAdjointEigenSolver, which sorts them in
/// ascending order. The weight of node i is w_i = μ₀ v_{0i}², where v_{0i} is the first
/// component of the i-th unit eigenvector and
/// μ₀ = ∫₋₁¹ (1 − x)^α (1 + x)^β dx = 2^{α+β+1} Γ(α+1) Γ(β+1) / Γ(α+β+2).
/// For n = 1 the rule is the node (β − α)/(α + β + 2) with weight μ₀. The rule integrates
/// f(x) (1 − x)^α (1 + x)^β exactly for every polynomial f of degree at most 2n − 1.
///
/// \param n      number of points
/// \param alpha  exponent α of (1 − x)
/// \param beta   exponent β of (1 + x)
/// \pre    n ≥ 1, α > −1 and β > −1, checked by assert in builds without NDEBUG.
/// \pre    α + β ≠ −1 for n ≥ 2 (assumed, not checked). There the recurrence coefficient
///         b_1 evaluates as 0/0 and the result is NaN.
/// \return the nodes in ascending order and their weights
inline auto make_jacobi(int n, double alpha, double beta)
    -> JacobiRule
{
    assert(n >= 1);
    assert(alpha > -1.0 && beta > -1.0);

    double ab = alpha + beta;

    // μ₀ = ∫_{-1}^{1} (1−x)^α (1+x)^β dx = 2^{α+β+1} B(α+1, β+1)
    double mu0 = std::pow(2.0, ab + 1.0)
               * std::tgamma(alpha + 1.0) * std::tgamma(beta + 1.0)
               / std::tgamma(ab + 2.0);

    if (n == 1) {
        // Single-point rule: node = (β−α)/(α+β+2), weight = μ₀
        double x0 = (beta - alpha) / (ab + 2.0);
        return {{x0}, {mu0}};
    }

    // Symmetric tridiagonal Jacobi matrix T. The monic Jacobi polynomials satisfy
    //   p̂_{k+1}(x) = (x − a_k) p̂_k(x) − b_k p̂_{k−1}(x),
    // and T(k, k) = a_k, T(k, k+1) = T(k+1, k) = √b_{k+1}, with
    //   a_k = (β² − α²) / ((2k+α+β)(2k+α+β+2)),
    //   b_k = 4k(k+α)(k+β)(k+α+β) / ((2k+α+β)²(2k+α+β+1)(2k+α+β−1)).

    Eigen::VectorXd diag(n);
    Eigen::VectorXd offdiag(n - 1);

    for (int k = 0; k < n; ++k) {
        double kk = static_cast<double>(k);
        double denom1 = 2.0 * kk + ab;
        double denom2 = denom1 + 2.0;

        // Handle the special case 2k+α+β = 0 (only at k=0 when α+β=0)
        if (std::abs(denom1 * denom2) < 1.0e-30) {
            diag[k] = (beta - alpha) / (ab + 2.0);
        } else {
            diag[k] = (beta * beta - alpha * alpha) / (denom1 * denom2);
        }

        if (k > 0) {
            double num = 4.0 * kk * (kk + alpha) * (kk + beta) * (kk + ab);
            double d   = denom1 * denom1 * (denom1 + 1.0) * (denom1 - 1.0);
            offdiag[k - 1] = std::sqrt(num / d);
        }
    }

    // The eigenvalues of T are the nodes. The first components of its unit eigenvectors
    // give the weights.
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(n, n);
    for (int k = 0; k < n; ++k) {
        T(k, k) = diag[k];
    }
    for (int k = 0; k < n - 1; ++k) {
        T(k, k + 1) = offdiag[k];
        T(k + 1, k) = offdiag[k];
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(T);

    JacobiRule rule;
    rule.nodes.resize(n);
    rule.weights.resize(n);

    for (int i = 0; i < n; ++i) {
        rule.nodes[i]   = solver.eigenvalues()(i);
        double v0       = solver.eigenvectors()(0, i);
        rule.weights[i] = mu0 * v0 * v0;
    }

    return rule;
}


}  // namespace fall_n::gauss::detail

namespace fall_n::gauss {

/// n-point Gauss–Jacobi rule on [0, 1] for the weight (1 − t)^β, with β = beta_power.
///
/// It maps the rule of detail::make_jacobi(n, β, 0) for the weight (1 − x)^β on [−1, 1]
/// with x = 2t − 1:
///   ∫₀¹ f(t) (1 − t)^β dt = 2^{−(β+1)} ∫₋₁¹ f((1 + x)/2) (1 − x)^β dx,
/// so t_i = (1 + x_i)/2 and the weights are w_i 2^{−(β+1)}. The nodes are ascending in
/// (0, 1), the weights are positive and sum to 1/(β + 1), and the rule integrates
/// f(t) (1 − t)^β exactly for every polynomial f of degree at most 2n − 1. With β = 0 it
/// is the Gauss–Legendre rule on [0, 1].
///
/// \param n           number of points
/// \param beta_power  exponent β of (1 − t)
/// \pre    n ≥ 1 and β > −1, checked by assert in detail::make_jacobi in builds without
///         NDEBUG
/// \return the pair (nodes, weights)
inline auto gauss_jacobi_01(int n, double beta_power)
    -> std::pair<std::vector<double>, std::vector<double>>
{
    auto rule = detail::make_jacobi(n, beta_power, 0.0);  // weight (1−x)^β on [−1,1]

    double scale = 1.0 / std::pow(2.0, beta_power + 1.0);

    std::vector<double> nodes_01(n), weights_01(n);
    for (int i = 0; i < n; ++i) {
        nodes_01[i]   = (1.0 + rule.nodes[i]) / 2.0;
        weights_01[i] = rule.weights[i] * scale;
    }

    return {nodes_01, weights_01};
}


/// Points and weights of a quadrature rule on the unit Dim-simplex, sized at run time.
///
/// make_conical returns it. ConicalProduct copies it into fixed-size static storage.
///
/// \tparam Dim  dimension of the simplex
template <std::size_t Dim>
struct DynamicRule {
    std::vector<std::array<double, Dim>> points;     ///< Points ξ_i in the simplex.
    std::vector<double>                  weights;    ///< Weights w_i, in point order.
    std::size_t                          num_points; ///< Number of points.
};


/// Stroud conical product rule on the unit Dim-simplex with n points per direction.
///
/// Direction k = 0, …, Dim − 1 uses gauss_jacobi_01(n, Dim − 1 − k), so the last direction
/// is Gauss–Legendre on [0, 1]. Direction nodes (t_0, …, t_{Dim−1}) map to the point
///   ξ_0 = t_0,  ξ_k = t_k ∏_{j<k} (1 − t_j),
/// the collapsed-coordinate (Duffy) map from [0, 1]^Dim onto the simplex. Its Jacobian
/// ∏_{k=0}^{Dim−2} (1 − t_k)^{Dim−1−k} is the product of the Jacobi weight functions, so the
/// point weight is the product of the direction weights.
///
/// The rule has n^Dim points inside the simplex, positive weights that sum to 1/Dim!, and
/// integrates exactly every polynomial of total degree at most 2n − 1. Point
/// flat = (⋯(i_0 n + i_1) n + ⋯) n + i_{Dim−1} has the direction indices (i_0, …, i_{Dim−1}),
/// so the last direction runs fastest. The nodes are computed at run time.
///
/// \tparam Dim       dimension of the simplex, 1..3, checked at compile time
/// \param n_per_dir  number of points n per direction
/// \pre    n_per_dir ≥ 1, checked by assert in builds without NDEBUG
/// \return the n^Dim points and their weights
template <std::size_t Dim>
inline auto make_conical(int n_per_dir) -> DynamicRule<Dim>
{
    static_assert(Dim >= 1 && Dim <= 3,
        "Stroud conical product implemented for Dim = 1, 2, 3.");
    assert(n_per_dir >= 1);

    // One-dimensional Gauss–Jacobi rule of each direction k, for the weight
    // (1 − t)^{Dim−1−k} on [0, 1]. The last direction (k = Dim − 1) has exponent 0 and is
    // Gauss–Legendre.

    struct Rule1D { std::vector<double> nodes, weights; };

    std::array<Rule1D, Dim> rules;
    for (std::size_t k = 0; k < Dim; ++k) {
        double beta = static_cast<double>(Dim - 1 - k);
        auto [nodes, weights] = gauss_jacobi_01(n_per_dir, beta);
        rules[k] = {std::move(nodes), std::move(weights)};
    }

    // Tensor product in collapsed coordinates.
    std::size_t total = 1;
    for (std::size_t k = 0; k < Dim; ++k) total *= static_cast<std::size_t>(n_per_dir);

    DynamicRule<Dim> result;
    result.num_points = total;
    result.points.resize(total);
    result.weights.resize(total);

    for (std::size_t flat = 0; flat < total; ++flat) {
        // Direction indices [i_0, …, i_{Dim−1}] of the flat index, the last one fastest.
        std::array<std::size_t, Dim> idx{};
        {
            std::size_t tmp = flat;
            for (std::size_t k = Dim; k > 0; --k) {
                idx[k - 1] = tmp % static_cast<std::size_t>(n_per_dir);
                tmp /= static_cast<std::size_t>(n_per_dir);
            }
        }

        // Simplex coordinates by the collapsed-coordinate map:
        //   ξ_0 = t_0
        //   ξ_k = t_k · ∏_{j<k} (1 − t_j)
        double weight = 1.0;
        double running_product = 1.0;   // = ∏_{j<k} (1 − t_j)

        for (std::size_t k = 0; k < Dim; ++k) {
            double tk = rules[k].nodes[idx[k]];
            result.points[flat][k] = running_product * tk;
            weight *= rules[k].weights[idx[k]];
            running_product *= (1.0 - tk);
        }

        result.weights[flat] = weight;
    }

    return result;
}


/// Stroud conical product rule on the unit simplex with NPerDir points per direction.
///
/// It holds the rule of make_conical<TopDim>(NPerDir) in fixed-size static storage and
/// models gauss::Rule, with num_points known at compile time. The rule has NPerDir^TopDim
/// points inside the simplex, in the order of make_conical, and integrates exactly every
/// polynomial of total degree at most 2 NPerDir − 1. With NPerDir = 1 the single point is
/// the centroid. The weights exclude any element Jacobian and sum to 1/TopDim!.
///
/// The weights are positive for every NPerDir. Some fixed simplex rules have a negative
/// weight, for example the centroid weights of detail::make_simplex_rule_2d_4 and
/// detail::make_simplex_rule_3d_5. Positive quadrature weights do not make the lumped
/// projection weights of quadratic simplex elements positive. The vertex shape functions of
/// a ten-node tetrahedron integrate to −1/120 under any rule exact to degree 2.
///
/// The points are computed at run time, so xi, weight and the call operator are not
/// constexpr.
///
/// \tparam TopDim   dimension of the simplex, 1..3, checked at compile time by make_conical
/// \tparam NPerDir  number of points per direction, at least 1, checked by assert in
///                  make_conical in builds without NDEBUG
template <std::size_t TopDim, std::size_t NPerDir>
class ConicalProduct
{
public:
    /// Number of points, NPerDir^TopDim.
    static constexpr std::size_t num_points = []{
        std::size_t val = 1;
        for (std::size_t k = 0; k < TopDim; ++k) val *= NPerDir;
        return val;
    }();

private:

    using point_type          = std::array<double, TopDim>; ///< Coordinates ξ of one point.
    using xi_type = std::span<const double>; ///< View of ξ for one point, TopDim entries.

    /// Fixed-size copy of the points and weights of make_conical<TopDim>(NPerDir).
    struct RuleData {
        std::array<point_type,  num_points> points{}; ///< Points ξ_i, in the order of make_conical.
        std::array<double, num_points> weights{};     ///< Weights w_i, in the order of points.
    };

    /// The rule, built once at run time during the dynamic initialization of static data.
    static inline const RuleData rule_ = []{
        auto cpr = make_conical<TopDim>(static_cast<int>(NPerDir));
        RuleData r{};
        for (std::size_t i = 0; i < num_points; ++i) {
            r.points[i]  = cpr.points[i];
            r.weights[i] = cpr.weights[i];
        }
        return r;
    }();

public:

    /// Reference coordinates ξ_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    /// \return a view of TopDim coordinates into static storage, valid for the whole program
    static auto xi(std::size_t i) noexcept
        -> xi_type
    {
        return xi_type{rule_.points[i].data(), TopDim};
    }

    /// Weight w_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    static double weight(std::size_t i) noexcept {
        return rule_.weights[i];
    }

    /// Applies the rule to f and returns Σ_i w_i f(ξ_i), without any element Jacobian.
    ///
    /// For an arithmetic return type of f the terms are accumulated in a double from 0.0.
    /// For any other return type the sum starts from (f(ξ_0) w_0).eval() and adds the other
    /// terms with +=, so the type must provide eval(), as Eigen expressions do.
    ///
    /// \param f  integrand, invocable with a std::span<const double>
    /// \pre   f does not throw (assumed). The operator is noexcept.
    /// \return the weighted sum over all num_points points
    decltype(auto) operator()(std::invocable<xi_type> auto&& f) const noexcept {
        using ReturnType = std::invoke_result_t<decltype(f), xi_type>;

        if constexpr (std::is_arithmetic_v<std::decay_t<ReturnType>>) {
            double result = 0.0;
            for (std::size_t i = 0; i < num_points; ++i) {
                result += rule_.weights[i]
                        * f(xi_type{rule_.points[i].data(), TopDim});
            }
            return result;
        }
        else {
            // Eigen matrices or other algebraic types
            auto result = (f(xi_type{rule_.points[0].data(), TopDim})
                          * rule_.weights[0]).eval();
            for (std::size_t i = 1; i < num_points; ++i) {
                result += f(xi_type{rule_.points[i].data(), TopDim})
                        * rule_.weights[i];
            }
            return result;
        }
    }

    /// Creates the rule. It has no per-object state, all data is static.
    ConicalProduct() noexcept = default;
    /// Destroys the rule. It owns no resources.
    ~ConicalProduct() noexcept = default;
};


}  // namespace fall_n::gauss
