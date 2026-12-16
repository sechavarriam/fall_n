#ifndef FALL_N_TRUSS_ELEMENT_HH
#define FALL_N_TRUSS_ELEMENT_HH

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include "FiniteElementConcept.hh"
#include <fall_n/mesh/Cell.hh>

#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/Strain.hh>

namespace fall_n::elem {

template <std::size_t Dim = 3, std::size_t NNodes = 2>
class Truss {
    static_assert(Dim == 2 || Dim == 3, "TrussElement supports 2D or 3D space");
    static_assert(
        NNodes == 2 || NNodes == 3,
        "TrussElement currently supports 2-node and 3-node interpolation");

    static constexpr std::size_t num_nodes_ = NNodes;
    static constexpr std::size_t num_dofs = num_nodes_ * Dim;
    static constexpr int TD = static_cast<int>(num_dofs);

    using BMatrixT = Eigen::Matrix<double, 1, TD>;
    using KMatrixT = Eigen::Matrix<double, TD, TD>;
    using FVectorT = Eigen::Matrix<double, TD, 1>;

    struct PointState {
        BMatrixT B = BMatrixT::Zero();
        std::array<double, num_nodes_> dN_ds{};
        double eps = 0.0;
        double detJ = 0.0;
        double w = 0.0;
        double dV = 0.0;
    };

    fall_n::mesh::Cell<Dim>* geometry_{};
    std::vector<fall_n::Material<fall_n::mat::Uniaxial>> materials_{};
    double area_{0.0};
    double reference_length_{0.0};
    double density_{0.0};
    bool use_green_lagrange_strain_{false};

    std::vector<PetscInt> dof_indices_{};
    bool dofs_cached_{false};

    void check_cell() const
    {
        if (geometry_ == nullptr) {
            throw std::invalid_argument("TrussElement requires a valid geometry.");
        }
        if (geometry_->tdim() != 1) {
            throw std::invalid_argument(
                "TrussElement requires a one-dimensional geometry.");
        }
        if (geometry_->num_nodes() != num_nodes_) {
            throw std::invalid_argument(
                "TrussElement geometry/node-count mismatch.");
        }
        if (geometry_->num_points() == 0) {
            throw std::invalid_argument(
                "TrussElement requires at least one integration point.");
        }
    }

    void init_materials(fall_n::Material<fall_n::mat::Uniaxial> prototype)
    {
        materials_.clear();
        materials_.reserve(geometry_->num_points());
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            materials_.push_back(prototype);
        }
    }

    void measure_length()
    {
        reference_length_ = 0.0;
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi = geometry_->xi(gp);
            reference_length_ +=
                geometry_->weight(gp) * geometry_->measure_density(xi);
        }
    }

    void ensure_dof_cache()
    {
        if (dofs_cached_) {
            return;
        }
        dof_indices_.clear();
        dof_indices_.reserve(num_dofs);
        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const auto node_dofs = geometry_->node(node).dofs();
            if (node_dofs.size() < Dim) {
                throw std::runtime_error(
                    "TrussElement found a node with fewer translational DOFs than required.");
            }

            // Mixed continuum/XFEM models may append enriched solid DOFs to
            // an otherwise ordinary displacement node.  A truss bar owns only
            // the translational block; any bond/slip/enrichment coupling must
            // be assembled by a dedicated coupling policy.
            for (std::size_t dim = 0; dim < Dim; ++dim) {
                dof_indices_.push_back(node_dofs[dim]);
            }
        }
        dofs_cached_ = true;
    }

    [[nodiscard]] FVectorT gather_fixed(Vec u_local)
    {
        ensure_dof_cache();
        FVectorT u_e = FVectorT::Zero();
        VecGetValues(
            u_local,
            static_cast<PetscInt>(num_dofs),
            dof_indices_.data(),
            u_e.data());
        return u_e;
    }

    [[nodiscard]] PointState evaluate_point(
        std::size_t gp,
        const FVectorT& u_e) const
    {
        PointState state{};
        const auto xi = geometry_->xi(gp);
        state.w = geometry_->weight(gp);
        state.detJ = geometry_->measure_density(xi);
        state.dV = state.w * state.detJ;

        const auto jacobian = geometry_->jacobian(xi);
        if (jacobian.cols() < 1) {
            throw std::runtime_error(
                "TrussElement Jacobian does not expose a line tangent.");
        }

        Eigen::Matrix<double, static_cast<int>(Dim), 1> tangent =
            jacobian.col(0);
        const double tangent_norm = tangent.norm();
        if (tangent_norm <= 1.0e-14) {
            throw std::runtime_error(
                "TrussElement encountered a degenerate line geometry.");
        }
        tangent /= tangent_norm;

        Eigen::Matrix<double, static_cast<int>(Dim), 1> displacement_gradient =
            Eigen::Matrix<double, static_cast<int>(Dim), 1>::Zero();

        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const double dN_ds = geometry_->shape_derivative(node, 0, xi) / tangent_norm;
            state.dN_ds[node] = dN_ds;
            for (std::size_t dim = 0; dim < Dim; ++dim) {
                displacement_gradient[static_cast<Eigen::Index>(dim)] +=
                    dN_ds * u_e[static_cast<Eigen::Index>(node * Dim + dim)];
            }
        }

        const auto strain_gradient =
            use_green_lagrange_strain_
                ? tangent + displacement_gradient
                : tangent;

        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const double dN_ds = state.dN_ds[node];
            for (std::size_t dim = 0; dim < Dim; ++dim) {
                state.B[static_cast<Eigen::Index>(node * Dim + dim)] =
                    dN_ds *
                    strain_gradient[static_cast<Eigen::Index>(dim)];
            }
        }

        state.eps = tangent.dot(displacement_gradient);
        if (use_green_lagrange_strain_) {
            state.eps += 0.5 * displacement_gradient.squaredNorm();
        }
        return state;
    }

    void add_geometric(
        KMatrixT& K_e,
        const PointState& state,
        double axial_stress) const
    {
        if (!use_green_lagrange_strain_) {
            return;
        }

        for (std::size_t a = 0; a < num_nodes_; ++a) {
            for (std::size_t b = 0; b < num_nodes_; ++b) {
                const double coeff =
                    area_ * state.dV * axial_stress *
                    state.dN_ds[a] * state.dN_ds[b];
                for (std::size_t dim = 0; dim < Dim; ++dim) {
                    K_e(
                        static_cast<Eigen::Index>(a * Dim + dim),
                        static_cast<Eigen::Index>(b * Dim + dim)) += coeff;
                }
            }
        }
    }

    void commit_fixed(const FVectorT& u_e)
    {
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            fall_n::mat::Strain<1> strain(state.eps);
            materials_[gp].commit(strain);
            materials_[gp].set_strain(std::move(strain));
        }
    }

    [[nodiscard]] std::vector<PointRecord> fields_fixed(
        const FVectorT& u_e) const
    {
        std::vector<PointRecord> records;
        records.reserve(materials_.size());
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});

            PointRecord rec;
            rec.strain = {state.eps, 0.0, 0.0, 0.0, 0.0, 0.0};
            rec.stress = {sigma.components(), 0.0, 0.0, 0.0, 0.0, 0.0};
            rec.fields = materials_[gp].field_snapshot();
            records.push_back(std::move(rec));
        }
        return records;
    }

public:
    Truss(
        fall_n::mesh::Cell<Dim>* geometry,
        fall_n::Material<fall_n::mat::Uniaxial> material,
        double area)
        : geometry_{geometry}
        , area_{area}
    {
        check_cell();
        init_materials(std::move(material));
        measure_length();
    }

    Truss() = delete;
    ~Truss() = default;

    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept
    {
        return num_nodes_;
    }

    [[nodiscard]] std::size_t num_points() const noexcept
    {
        return geometry_->num_points();
    }

    [[nodiscard]] PetscInt plex_id() const noexcept { return geometry_->plex_id(); }

    [[nodiscard]] const auto& geometry() const noexcept { return *geometry_; }
    [[nodiscard]] double area() const noexcept { return area_; }
    [[nodiscard]] double length() const noexcept { return reference_length_; }

    void set_green_lagrange_strain(bool enabled) noexcept
    {
        use_green_lagrange_strain_ = enabled;
    }

    [[nodiscard]] bool green_lagrange_strain_enabled() const noexcept
    {
        return use_green_lagrange_strain_;
    }

    [[nodiscard]] const fall_n::Material<fall_n::mat::Uniaxial>& material() const noexcept
    {
        return materials_.front();
    }

    [[nodiscard]] fall_n::Material<fall_n::mat::Uniaxial>& material() noexcept
    {
        return materials_.front();
    }

    [[nodiscard]] const std::vector<fall_n::Material<fall_n::mat::Uniaxial>>& materials() const
        noexcept
    {
        return materials_;
    }

    [[nodiscard]] std::vector<fall_n::Material<fall_n::mat::Uniaxial>>& materials() noexcept
    {
        return materials_;
    }

    [[nodiscard]] const std::string& group() const noexcept
    {
        return geometry_->group();
    }

    [[nodiscard]] bool has_group() const noexcept
    {
        return geometry_->has_group();
    }

    [[nodiscard]] Eigen::VectorXd gather(Vec u_local)
    {
        const auto u_e_fixed = gather_fixed(u_local);
        Eigen::VectorXd u_e(num_dofs);
        u_e = u_e_fixed;
        return u_e;
    }

    void declare_dofs() noexcept
    {
        for (std::size_t node = 0; node < num_nodes_; ++node) {
            geometry_->node(node).set_num_dof(Dim);
        }
    }

    void add_K(Mat K)
    {
        ensure_dof_cache();
        KMatrixT K_e = KMatrixT::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state =
                evaluate_point(gp, FVectorT::Zero());
            const double E = materials_[gp].tangent()(0, 0);
            K_e += (area_ * state.dV * E) *
                   (state.B.transpose() * state.B);
        }

        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, dof_indices_, K_e));
    }

    void add_internal_force(Vec u_local, Vec f_local)
    {
        const FVectorT u_e = gather_fixed(u_local);
        FVectorT f_e = FVectorT::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            f_e += (area_ * state.dV * sigma.components()) *
                   state.B.transpose();
        }

        ensure_dof_cache();
        VecSetValues(
            f_local,
            static_cast<PetscInt>(num_dofs),
            dof_indices_.data(),
            f_e.data(),
            ADD_VALUES);
    }

    [[nodiscard]] Eigen::VectorXd
    internal_force(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != TD) {
            return {};
        }

        const FVectorT u_e = u_e_dyn;
        FVectorT f_e = FVectorT::Zero();
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            f_e += (area_ * state.dV * sigma.components()) *
                   state.B.transpose();
        }

        Eigen::VectorXd out(num_dofs);
        out = f_e;
        return out;
    }

    void add_K_T(Vec u_local, Mat K)
    {
        const FVectorT u_e = gather_fixed(u_local);
        KMatrixT K_e = KMatrixT::Zero();

        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const double Et =
                materials_[gp].tangent(fall_n::mat::Strain<1>{state.eps})(0, 0);
            K_e += (area_ * state.dV * Et) *
                   (state.B.transpose() * state.B);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            add_geometric(
                K_e, state, sigma.components());
        }

        ensure_dof_cache();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, dof_indices_, K_e));
    }

    [[nodiscard]] Eigen::MatrixXd
    K_T(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != TD) {
            return {};
        }

        const FVectorT u_e = u_e_dyn;
        KMatrixT K_e = KMatrixT::Zero();
        for (std::size_t gp = 0; gp < materials_.size(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const double Et =
                materials_[gp].tangent(fall_n::mat::Strain<1>{state.eps})(0, 0);
            K_e += (area_ * state.dV * Et) *
                   (state.B.transpose() * state.B);
            const auto sigma =
                materials_[gp].stress(fall_n::mat::Strain<1>{state.eps});
            add_geometric(
                K_e, state, sigma.components());
        }

        Eigen::MatrixXd out(num_dofs, num_dofs);
        out = K_e;
        return out;
    }

    [[nodiscard]] const std::vector<PetscInt>& dofs()
    {
        ensure_dof_cache();
        return dof_indices_;
    }

    void commit(Vec u_local)
    {
        const FVectorT u_e = gather_fixed(u_local);
        commit_fixed(u_e);
    }

    void commit(const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != TD) {
            throw std::invalid_argument(
                "TrussElement local commit requires an element vector with the exact truss DOF count.");
        }
        const FVectorT u_e = u_e_dyn;
        commit_fixed(u_e);
    }

    void revert()
    {
        for (auto& material : materials_) {
            material.revert();
        }
    }

    void set_state(fall_n::mat::StateRef state)
    {
        for (auto& material : materials_) {
            material.set_state(state);
        }
    }

    [[nodiscard]] bool can_set_state() const noexcept
    {
        return !materials_.empty() &&
               std::ranges::all_of(
                   materials_,
                   [](const auto& material) {
                       return material.can_set_state();
                   });
    }

    [[nodiscard]] std::vector<PointRecord> fields(Vec u_local) const
    {
        auto& self = const_cast<Truss&>(*this);
        const FVectorT u_e = self.gather_fixed(u_local);
        return fields_fixed(u_e);
    }

    [[nodiscard]] std::vector<PointRecord> fields(
        const Eigen::VectorXd& u_e_dyn) const
    {
        if (u_e_dyn.size() != TD) {
            throw std::invalid_argument(
                "TrussElement local Gauss-field extraction requires an element vector with the exact truss DOF count.");
        }
        const FVectorT u_e = u_e_dyn;
        return fields_fixed(u_e);
    }

    void set_density(double rho) noexcept { density_ = rho; }
    [[nodiscard]] double density() const noexcept { return density_; }

    void add_mass(Mat M)
    {
        if (density_ <= 0.0) {
            return;
        }
        ensure_dof_cache();

        KMatrixT M_e = KMatrixT::Zero();
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi = geometry_->xi(gp);
            const double weight_measure =
                geometry_->weight(gp) * geometry_->measure_density(xi);
            for (std::size_t a = 0; a < num_nodes_; ++a) {
                const double Na = geometry_->shape(a, xi);
                for (std::size_t b = 0; b < num_nodes_; ++b) {
                    const double Nb = geometry_->shape(b, xi);
                    const double coeff = density_ * area_ * weight_measure * Na * Nb;
                    for (std::size_t dim = 0; dim < Dim; ++dim) {
                        const auto row =
                            static_cast<Eigen::Index>(a * Dim + dim);
                        const auto col =
                            static_cast<Eigen::Index>(b * Dim + dim);
                        M_e(row, col) += coeff;
                    }
                }
            }
        }

        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, dof_indices_, M_e));
    }
};

static_assert(
    FiniteElement<Truss<3>>,
    "TrussElement<3> must satisfy the FiniteElement concept");
static_assert(
    FiniteElement<Truss<2>>,
    "TrussElement<2> must satisfy the FiniteElement concept");
static_assert(
    FiniteElement<Truss<3, 3>>,
    "TrussElement<3,3> must satisfy the FiniteElement concept");

}  // namespace fall_n::elem

#endif // FALL_N_TRUSS_ELEMENT_HH
