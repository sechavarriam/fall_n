// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::detail::FaceWriter, which writes the displacements that the macro section kinematics
/// impose on the two end faces of a continuum local block (and on optional interior planes)
/// into the vector of imposed values of the local model. The face map is fe2::boundary_values
/// of fe2/SectionKinematics.hh, Timoshenko kinematics [Timoshenko1921].

#include <petsc.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/Error.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/petsc/vec.hh>

#include <cstddef>
#include <utility>
#include <vector>

namespace fall_n::fe2::detail {

/// Writer of the Dirichlet values of the end faces of a local block.
///
/// face_a is the face z_min of the block, at the macro station ξ = −1, and face_b the face
/// z_max, at ξ = +1. Each face node X receives the displacement of the rigid section of its face,
/// u(X) = Rᵀ [u_c + θ × (0, y, z)] with (y, z) the transverse local components of X − x_c
/// (see fe2::displacement_at). A component that the model left free (fe2::FaceRestraint) is not
/// written. The object holds non-owning pointers and is cheap to build for each call. A failed
/// PETSc call throws petsc::Error.
///
/// \tparam ModelType   model with prescribed() (local Vec of imposed values), dm() and
///                     is_constrained(node, dof)
/// \tparam DomainType  block description with the fields of fe2::LocalDomain: domain, face_a,
///                     face_b, nodes_a, nodes_b, bc_a and bc_b
template <typename ModelType, typename DomainType>
class FaceWriter {
public:
    /// Imposed displacements of a set of nodes: pairs (node id in the domain, u [L] in global
    /// components).
    using NodeValues = std::vector<std::pair<std::size_t, Eigen::Vector3d>>;

private:
    /// Model whose imposed-value vector is written; not owned, may be null.
    ModelType* model_{nullptr};
    /// Block with the face kinematics, the cached face nodes and the face values; not owned,
    /// may be null.
    DomainType* sub_{nullptr};
    /// Extra imposed-value lists, such as the interior element-layer planes of a local model
    /// that clamps its interior to macro kinematics; not owned, may be null.
    ///
    /// write_values() writes them after the two face lists, so a solve that rebuilds only the
    /// faces (a tangent perturbation, for instance) keeps the interior at its current values
    /// instead of zeroing it.
    const std::vector<NodeValues>* extra_imposed_{nullptr};

    /// Recomputes sub_->bc_a and sub_->bc_b from sub_->face_a and sub_->face_b.
    ///
    /// Does nothing without a block.
    ///
    /// \throws fall_n::Error of kind usage when nodes_a or nodes_b is empty, that is, the face
    ///         nodes were not cached (LocalDomain::cache_faces)
    /// \throws fall_n::Error of kind usage from boundary_values, when a cached node id is outside
    ///         the domain
    void rebuild_face_bc_() const
    {
        if (!sub_) {
            return;
        }
        if (sub_->nodes_a.empty() || sub_->nodes_b.empty()) {
            throw Error{ErrorKind::usage, "fall_n::fe2::ContinuumLocal: empty face-node cache. "
                                          "The local model must cache boundary face nodes before "
                                          "kinematics are updated."};
        }

        sub_->bc_a = boundary_values(sub_->face_a, sub_->domain, sub_->nodes_a);
        sub_->bc_b = boundary_values(sub_->face_b, sub_->domain, sub_->nodes_b);
    }

public:
    /// Writer of no model; every call does nothing.
    FaceWriter() = default;

    /// Writer of a model and its block.
    ///
    /// \param model  local model, not owned; must outlive the writer
    /// \param sub    block of the local model, not owned; must outlive the writer
    FaceWriter(ModelType* model, DomainType* sub) noexcept : model_{model}, sub_{sub} {}

    /// Attaches extra imposed-value lists, written after the faces by write_values().
    ///
    /// \param extra  lists of interior planes, not owned; must outlive the writer; nullptr
    ///               detaches them
    void set_layers(const std::vector<NodeValues>* extra) noexcept { extra_imposed_ = extra; }

    /// Stores the kinematics of the two end faces and recomputes their imposed displacements.
    ///
    /// The values reach the model at the next write_values(). Does nothing without a block.
    ///
    /// \param kin_A  macro section kinematics at ξ = −1, imposed on face_a (z_min)
    /// \param kin_B  macro section kinematics at ξ = +1, imposed on face_b (z_max)
    /// \throws fall_n::Error of kind usage as rebuild_face_bc_
    void update_kinematics(const SectionKinematics& kin_A, const SectionKinematics& kin_B) const
    {
        if (!sub_) {
            return;
        }

        sub_->face_a = kin_A;
        sub_->face_b = kin_B;
        rebuild_face_bc_();
    }

    /// Recomputes the imposed displacements of the faces from the stored face kinematics.
    ///
    /// \throws fall_n::Error of kind usage as rebuild_face_bc_
    void rebuild() const { rebuild_face_bc_(); }

    /// Writes the face values, then the extra lists, into model->prescribed().
    ///
    /// The vector is zeroed first, so it holds nonzero values only at the listed nodes. For each
    /// node the constrained components of u go to the first three entries of its DMPlex point
    /// in the local section, and a free component keeps the zero: the analyses add the imposed
    /// vector to every entry of the local displacement, so a value there would shift the
    /// solution of that component. A node listed twice keeps the last value. Does nothing
    /// without a model or a block.
    ///
    /// \pre every listed node has a DMPlex point (not checked; std::bad_optional_access
    ///      otherwise) whose first three DOFs are its displacement components (not checked)
    void write_values() const
    {
        if (!model_ || !sub_) {
            return;
        }

        petsc::DofField imposed = model_->prescribed();
        DM dm = model_->dm();

        PetscSection section;
        FALL_N_PETSC_CHECK(DMGetLocalSection(dm, &section));

        FALL_N_PETSC_CHECK(VecSet(imposed, 0.0));

        PetscScalar* arr;
        FALL_N_PETSC_CHECK(VecGetArray(imposed, &arr));

        auto write_bc = [&](const auto& bc_list) {
            for (const auto& [nid, u] : bc_list) {
                const PetscInt plex_pt = sub_->domain.vertex_plex_id(nid);
                PetscInt offset;
                FALL_N_PETSC_CHECK(PetscSectionGetOffset(section, plex_pt, &offset));
                for (PetscInt d = 0; d < 3; ++d) {
                    if (model_->is_constrained(nid, static_cast<std::size_t>(d))) {
                        arr[offset + d] = u[d];
                    }
                }
            }
        };

        write_bc(sub_->bc_a);
        write_bc(sub_->bc_b);

        if (extra_imposed_) {
            for (const auto& bc_list : *extra_imposed_) {
                write_bc(bc_list);
            }
        }

        FALL_N_PETSC_CHECK(VecRestoreArray(imposed, &arr));
    }
};

} // namespace fall_n::fe2::detail
