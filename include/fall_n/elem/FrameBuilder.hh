#pragma once

/// \file
/// elem::FrameBuilder, which makes the elements of a structural model from the physical groups
/// of the cells of a Domain: a frame element on every cell of a group registered with a frame
/// material and a shell element on every cell of a group registered with a shell material.

#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/Domain.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/detail/ElementPolicy.hh>
#include <fall_n/elem/detail/ShellElement.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>

namespace fall_n::elem {

/// Builds the element container of a structural model from the physical groups of a Domain.
///
/// Each group name is registered with a frame material or with a shell material.
/// build_elements then makes a FrameElemT on every cell of a frame group and a ShellElemT on
/// every cell of a shell group, each wrapped in a StructuralElement. The setters return the
/// builder, so the calls chain. The builder holds copies of the materials and no global state.
///
/// \code
/// auto elements = fall_n::elem::FrameBuilder<>{}
///     .set_frame_material("Columns", column_material)
///     .set_frame_material("Beams",   beam_material)
///     .set_shell_material("Slabs",   slab_material)
///     .build_elements(domain);
/// // A Model with SingleElementPolicy<StructuralElement> takes the elements through its
/// // constructor for pre-built elements.
/// \endcode
///
/// \tparam FrameElemT   frame element, a model of FiniteElement constructible from
///                      (mesh::Cell<3>*, Material<FrameMatPol>); by default the two-node
///                      Timoshenko beam elem::Beam with corotational kinematics
/// \tparam ShellElemT   shell element, a model of FiniteElement constructible from
///                      (mesh::Cell<3>*, Material<ShellMatPol>); by default ShellElement, the
///                      four-node MITC4 Mindlin–Reissner shell
/// \tparam FrameMatPol  constitutive space of the frame materials, mat::Timoshenko3D by
///                      default; it must be the one that FrameElemT takes
/// \tparam ShellMatPol  constitutive space of the shell materials, mat::Shell3D by default; it
///                      must be the one that ShellElemT takes
template <
    typename FrameElemT   = Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>,
    typename ShellElemT   = ShellElement<mat::Shell3D>,
    typename FrameMatPol  = mat::Timoshenko3D,
    typename ShellMatPol  = mat::Shell3D>
class FrameBuilder {
public:
    /// Material registered for a frame group.
    using frame_material_type = Material<FrameMatPol>;
    /// Material registered for a shell group.
    using shell_material_type = Material<ShellMatPol>;
    /// Element storage policy of the Model that takes the elements.
    using policy_type         = SingleElementPolicy<StructuralElement>;
    /// Container that build_elements returns, a std::vector of StructuralElement.
    using container_type      = typename policy_type::container_type;

    /// Registers the frame material of a physical group; a second call for the same group
    /// replaces it.
    ///
    /// \param group  name of the physical group, as the cells carry it
    /// \param mat    the material, copied
    /// \return this builder, for chaining
    FrameBuilder& set_frame_material(
        std::string_view group,
        const frame_material_type& mat)
    {
        frame_materials_.insert_or_assign(std::string(group), mat);
        return *this;
    }

    /// Registers the shell material of a physical group; a second call for the same group
    /// replaces it.
    ///
    /// \param group  name of the physical group, as the cells carry it
    /// \param mat    the material, copied
    /// \return this builder, for chaining
    FrameBuilder& set_shell_material(
        std::string_view group,
        const shell_material_type& mat)
    {
        shell_materials_.insert_or_assign(std::string(group), mat);
        return *this;
    }

    /// Makes one element per cell of the domain with the material of the physical group of the
    /// cell.
    ///
    /// The frame materials are looked up first, so a group registered in both maps gets a frame
    /// element. Element e is built on cell e of Domain::cells().
    ///
    /// \param domain            the domain; the elements keep pointers to its cells, so it must
    ///                          outlive them
    /// \param shell_geometries  optional output; when not null, the cell of every shell element
    ///                          is appended, as a pointer into domain (not owned), for surface
    ///                          loads or output
    /// \return the elements, in cell order
    /// \throws std::runtime_error when the group of a cell has no material in either map; a cell
    ///         without a group has the empty name, which is normally not registered
    container_type build_elements(
        Domain<3>& domain,
        std::vector<const mesh::Cell<3>*>* shell_geometries = nullptr) const
    {
        container_type elements;
        elements.reserve(domain.num_cells());

        for (auto& geom : domain.cells()) {
            const auto& group = geom.group();

            if (auto it = frame_materials_.find(group);
                it != frame_materials_.end())
            {
                elements.emplace_back(FrameElemT{&geom, it->second});
            }
            else if (auto jt = shell_materials_.find(group);
                     jt != shell_materials_.end())
            {
                elements.emplace_back(ShellElemT{&geom, jt->second});
                if (shell_geometries)
                    shell_geometries->push_back(&geom);
            }
            else {
                throw std::runtime_error(
                    "StructuralModelBuilder: no material registered for "
                    "physical group '" + group + "'.");
            }
        }

        return elements;
    }

private:
    /// Frame material by group name; the transparent comparator std::less<> allows lookups
    /// with a std::string_view.
    std::map<std::string, frame_material_type, std::less<>> frame_materials_;
    /// Shell material by group name, with the same comparator.
    std::map<std::string, shell_material_type, std::less<>> shell_materials_;
};

}  // namespace fall_n::elem
