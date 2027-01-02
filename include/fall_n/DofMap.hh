// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::DofMap, the unknowns of a model on the nodes of its mesh: which fields each node
/// carries, which of their components are constrained, and the index of every unknown in the
/// vectors of the model.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/mesh/Field.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/gather.hh>

namespace fall_n {

/// The unknowns of a model on the nodes of its mesh.
///
/// A mesh has geometry and topology. The unknowns belong to the problem posed on it, so they
/// live in this map, which a Model owns, and one Domain serves any number of models. A node
/// carries a set of fields (mesh::Field), such as its displacement and its rotation, and each
/// field has a fixed number of components. A field may repeat on a node under integer tags: the
/// enrichment of a node for crack plane 7 and the one for plane 9 are the same field with two
/// tags.
///
/// Life cycle. The elements declare the fields that they use on their nodes (declare). A node
/// carries the union of what its elements declare, whatever their order, and a second
/// declaration of the same field changes nothing. The model then constrains components
/// (constrain) and calls set_up() once, which numbers the unknowns. From then on dofs() gives
/// the local indices of the unknowns of a node, and no field can be declared.
///
/// Order. The unknowns of a node are consecutive, field after field. The fields follow their
/// member `order` when they have one (the displacement comes first and the rotation second),
/// then come those without it, in the order of their first declaration.
///
/// The map holds a clone of the DMPlex of the domain with a PetscSection of its own, whose
/// fields carry the names of the fields of the map [PETScUsersManual2026]. A solver option such
/// as `-pc_type fieldsplit` finds them there. The domain is only read, and must outlive the
/// constructor alone.
///
/// The nodes are named by the ids of their vertices, the keys of Domain::vertex(id). A map can
/// also stand on a set of nodes without a mesh, numbered from 0, for a discretization that has
/// no cells or for one element on its own. That map has a section and no DM.
///
/// Several ranks. On a distributed domain every rank makes the same calls with the ids of the
/// whole mesh, and a call for a node of another rank has no effect there (has_node). The elements
/// declare on their own rank only, so synchronize() gives every rank the fields that the others
/// declared on the common nodes, and set_up() calls it again. A local vector holds the unknowns
/// of the nodes of this rank, and a global one those of the nodes that it owns.
class DofMap {
    /// One field with one tag, and the nodes that carry it.
    struct Entry {
        std::string name;                  ///< name of the field
        int tag{0};                        ///< tag that tells repeated fields apart
        std::size_t num_components{0};     ///< unknowns of the field on a node [-]
        int order{0};                      ///< place of the field on a node, mesh::field_order
        std::vector<std::uint8_t> present; ///< by node id, 1 when the node carries the field
    };

    petsc::OwnedDM dm_{};           ///< clone of the DM of the domain; null without one
    petsc::OwnedSection section_{}; ///< section of the unknowns; null before set_up()
    /// Plex id of each node by id, or one of the two marks below.
    std::vector<PetscInt> points_{};
    std::vector<std::size_t> shared_{}; ///< nodes that another rank has too, by increasing id
    bool is_distributed_{false};        ///< the nodes of the mesh are on several ranks
    std::vector<Entry> entries_{};      ///< the fields, in their order on a node
    /// Constrained components by node id, as increasing positions among its unknowns.
    std::map<std::size_t, std::vector<PetscInt>> constraints_{};

    static constexpr PetscInt no_node = -1;       ///< mark of an id that no node has
    static constexpr PetscInt on_other_rank = -2; ///< mark of a node of another rank

    /// Plex id of the vertex of a node.
    ///
    /// \throws fall_n::Error of kind usage when no vertex of this rank has the id
    [[nodiscard]] PetscInt point_of(std::size_t node) const
    {
        if (!has_node(node)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::DofMap: the node with id {} is on another rank "
                                    "(has_node tells)",
                                    node)};
        }
        return points_[node];
    }

    /// Throws fall_n::Error of kind usage once set_up() has numbered the unknowns.
    void require_open(std::string_view call) const
    {
        if (section_) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::DofMap::{}: the unknowns are already numbered; call it "
                            "before set_up(), which Model::setup() calls",
                            call)};
        }
    }

    /// Throws fall_n::Error of kind usage before set_up().
    void require_set_up() const
    {
        if (!section_) {
            throw Error{ErrorKind::usage,
                        "fall_n::DofMap: the unknowns have no index yet; Model::setup() numbers "
                        "them"};
        }
    }

    /// Position of a field with a tag in entries_; empty when no node carries it.
    [[nodiscard]] std::optional<std::size_t> find(std::string_view name, int tag) const noexcept
    {
        for (std::size_t f = 0; f < entries_.size(); ++f) {
            if (entries_[f].tag == tag && entries_[f].name == name) {
                return f;
            }
        }
        return std::nullopt;
    }

    /// True when the node carries the field at position f of entries_.
    [[nodiscard]] bool carries(std::size_t node, std::size_t f) const noexcept
    {
        return entries_[f].present[node] != 0;
    }

    /// Position in entries_ of a field with a tag, which gets its entry at its first use.
    std::size_t open_entry(std::string_view name, int tag, std::size_t count, int order)
    {
        // A field has one size, whatever its tag.
        for (const Entry& entry : entries_) {
            if (entry.name == name && entry.num_components != count) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::DofMap::declare: the field '{}' has {} "
                                        "components in one declaration and {} in another",
                                        name, entry.num_components, count)};
            }
        }
        if (const auto f = find(name, tag)) {
            return *f;
        }
        const auto place = std::ranges::upper_bound(entries_, order, {}, &Entry::order);
        const auto f = static_cast<std::size_t>(place - entries_.begin());
        entries_.insert(place, Entry{.name = std::string{name},
                                     .tag = tag,
                                     .num_components = count,
                                     .order = order,
                                     .present = std::vector<std::uint8_t>(points_.size(), 0)});
        return f;
    }

    /// Makes the node carry a field, unless the node is on another rank.
    void add(std::size_t node, std::string_view name, int tag, std::size_t count, int order)
    {
        require_open("declare");
        const bool is_here = has_node(node);
        const std::size_t f = open_entry(name, tag, count, order);
        if (is_here) {
            entries_[f].present[node] = 1;
        }
    }

    /// Gives every rank the same list of fields: those of rank 0, then what each rank adds.
    void merge_fields(MPI_Comm comm)
    {
        /// One entry without its name, which travels apart.
        struct Header {
            std::size_t name_size;
            std::size_t num_components;
            int tag;
            int order;
        };
        std::vector<Header> headers;
        std::string names;
        for (const Entry& entry : entries_) {
            headers.push_back(Header{.name_size = entry.name.size(),
                                     .num_components = entry.num_components,
                                     .tag = entry.tag,
                                     .order = entry.order});
            names += entry.name;
        }
        const auto all_headers =
            petsc::detail::gather_ranks(comm, std::span<const Header>{headers});
        const auto all_names = petsc::detail::gather_ranks(comm, std::span<const char>{names});

        std::vector<Entry> own = std::move(entries_);
        entries_.clear();
        std::size_t at = 0;
        for (const Header& header : all_headers.values) {
            const std::string_view name{all_names.values.data() + at, header.name_size};
            at += header.name_size;
            open_entry(name, header.tag, header.num_components, header.order);
        }
        for (Entry& entry : own) {
            entries_[*find(entry.name, entry.tag)].present = std::move(entry.present);
        }
    }

    /// Gives the shared nodes the fields that any rank declared on them.
    void merge_nodes(MPI_Comm comm)
    {
        /// A field that a node carries.
        struct Carried {
            std::size_t node;
            std::size_t field;
        };
        std::vector<Carried> own;
        for (const std::size_t node : shared_) {
            for (std::size_t f = 0; f < entries_.size(); ++f) {
                if (carries(node, f)) {
                    own.push_back(Carried{.node = node, .field = f});
                }
            }
        }
        const auto all = petsc::detail::gather_ranks(comm, std::span<const Carried>{own});
        for (const Carried& carried : all.values) {
            if (points_[carried.node] >= 0) {
                entries_[carried.field].present[carried.node] = 1;
            }
        }
    }

    /// Position of the first component of a field among the unknowns of a node that carries it.
    [[nodiscard]] std::size_t first_position(std::size_t node, std::size_t f) const noexcept
    {
        std::size_t first = 0;
        for (std::size_t before = 0; before < f; ++before) {
            first += carries(node, before) ? entries_[before].num_components : 0;
        }
        return first;
    }

    /// Writes the constrained components of the section, field by field and as a whole.
    void write_constraints()
    {
        for (const auto& [node, positions] : constraints_) {
            const PetscInt point = point_of(node);
            FALL_N_PETSC_CHECK(
                PetscSectionSetConstraintIndices(section_.get(), point, positions.data()));
            for (std::size_t f = 0; f < entries_.size(); ++f) {
                const auto own = field_positions(node, positions, f);
                if (!own.empty()) {
                    FALL_N_PETSC_CHECK(PetscSectionSetFieldConstraintIndices(
                        section_.get(), point, static_cast<PetscInt>(f), own.data()));
                }
            }
        }
    }

    /// The constrained components of one node in one field, counted from 0 in the field.
    [[nodiscard]] std::vector<PetscInt>
    field_positions(std::size_t node, const std::vector<PetscInt>& positions, std::size_t f) const
    {
        std::vector<PetscInt> own;
        if (!carries(node, f)) {
            return own;
        }
        const auto first = static_cast<PetscInt>(first_position(node, f));
        const auto count = static_cast<PetscInt>(entries_[f].num_components);
        for (const PetscInt position : positions) {
            if (position >= first && position < first + count) {
                own.push_back(position - first);
            }
        }
        return own;
    }

public:
    /// Map without unknowns on the nodes of a domain.
    ///
    /// \tparam dim    dimension of the ambient space
    /// \param domain  domain after Domain::build(); only read
    template <std::size_t dim>
    explicit DofMap(const Domain<dim>& domain)
    {
        FALL_N_PETSC_CHECK(DMClone(domain.plex.dm, dm_.ptr()));
        FALL_N_PETSC_CHECK(DMSetVecType(dm_.get(), VECSTANDARD));
        FALL_N_PETSC_CHECK(DMSetDimension(dm_.get(), static_cast<PetscInt>(domain.plex_dim())));
        // The adjacency of finite elements: two unknowns are coupled when a cell holds both.
        FALL_N_PETSC_CHECK(DMSetBasicAdjacency(dm_.get(), PETSC_FALSE, PETSC_TRUE));

        points_.assign(domain.id_bound(), no_node);
        is_distributed_ = domain.is_distributed();
        if (is_distributed_) {
            for (std::size_t id = 0; id < points_.size(); ++id) {
                points_[id] = domain.is_mesh_node(id) ? on_other_rank : no_node;
            }
        }
        for (const auto& vertex : domain.vertices()) {
            points_[vertex.id()] = domain.vertex_plex_id(vertex.id());
            if (domain.is_shared_vertex(vertex.id())) {
                shared_.push_back(vertex.id());
            }
        }
        std::ranges::sort(shared_);
    }

    /// Map without unknowns on nodes that belong to no mesh, with the ids 0 to num_nodes − 1.
    ///
    /// The indices follow the ids of the nodes. dm() is null: the caller creates its vectors
    /// with num_dofs() entries.
    ///
    /// \param num_nodes  number of nodes [-]
    explicit DofMap(std::size_t num_nodes) : points_(num_nodes)
    {
        std::iota(points_.begin(), points_.end(), PetscInt{0});
    }

    /// True when this rank has the node. It is false for a node of another rank, on which the
    /// calls that take a node have no effect.
    ///
    /// \param node  id of the node
    /// \throws fall_n::Error of kind usage when the mesh has no node with the id
    [[nodiscard]] bool has_node(std::size_t node) const
    {
        if (node >= points_.size() || points_[node] == no_node) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::DofMap: the mesh has no node with id {}", node)};
        }
        return points_[node] != on_other_rank;
    }

    /// The nodes that another rank has too, by increasing id; empty on one rank.
    [[nodiscard]] std::span<const std::size_t> shared_nodes() const noexcept { return shared_; }

    /// Gives every rank the fields that the others declared, on the nodes that they share.
    ///
    /// Every rank of the domain makes the call. Model makes it when its elements have declared
    /// their fields, so the position of an unknown on a node is the same on every rank before the
    /// first constraint. It does nothing on one rank and after set_up().
    ///
    /// \throws fall_n::Error of kind usage when two ranks give one field two numbers of components
    void synchronize()
    {
        if (!is_distributed_ || section_) {
            return;
        }
        const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm_.get()));
        merge_fields(comm);
        merge_nodes(comm);
    }

    /// Makes a node carry the field F. The call has no effect when the node carries it already.
    ///
    /// \tparam F    the field, a model of mesh::Field
    /// \param node  id of the node
    /// \param tag   integer that tells repeated fields apart, such as the id of a crack plane
    /// \throws fall_n::Error of kind usage after set_up(), for an id that no node of the mesh has,
    ///         and when another field with the same name has a different number of components
    template <mesh::Field F>
    void declare(std::size_t node, int tag = 0)
    {
        add(node, F::name, tag, static_cast<std::size_t>(F::num_components),
            mesh::field_order<F>());
    }

    /// Constrains components of a node, given by their positions among its unknowns.
    ///
    /// The unknowns stay in the local vectors of the DM and leave the global ones. A position at
    /// or above num_dofs(node) has no unknown and is skipped by set_up().
    ///
    /// \param node       id of the node; a second call for the same node replaces the first
    /// \param positions  positions in increasing order, without repetitions
    /// \throws fall_n::Error of kind usage after set_up() and for an id that no node of the mesh has
    void constrain(std::size_t node, std::span<const PetscInt> positions)
    {
        require_open("constrain");
        if (has_node(node)) {
            constraints_[node].assign(positions.begin(), positions.end());
        }
    }

    /// Numbers the unknowns: lays out the section of the DM from the declared fields and the
    /// constraints. Model::setup() calls it once; a second call does nothing. On a distributed
    /// domain every rank makes the call, with the same constraints on the shared nodes.
    void set_up()
    {
        if (section_) {
            return;
        }
        synchronize();
        for (auto& [node, positions] : constraints_) {
            const auto count = static_cast<PetscInt>(num_dofs(node));
            std::erase_if(positions, [count](PetscInt p) { return p < 0 || p >= count; });
        }
        std::erase_if(constraints_, [](const auto& held) { return held.second.empty(); });

        PetscInt first = 0;
        auto last = static_cast<PetscInt>(points_.size());
        MPI_Comm comm = PETSC_COMM_SELF;
        if (dm_) {
            FALL_N_PETSC_CHECK(DMPlexGetChart(dm_.get(), &first, &last));
            comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm_.get()));
        }
        FALL_N_PETSC_CHECK(PetscSectionCreate(comm, section_.ptr()));
        const PetscSection section = section_.get();
        if (!entries_.empty()) {
            FALL_N_PETSC_CHECK(
                PetscSectionSetNumFields(section, static_cast<PetscInt>(entries_.size())));
        }
        // The section spans the whole chart, which starts at 0, and not the vertices alone:
        // PetscSectionSetConstraintIndices of PETSc up to 3.24 indexes its storage with the
        // point instead of its distance to the start of the chart. The cells keep 0 unknowns.
        FALL_N_PETSC_CHECK(PetscSectionSetChart(section, first, last));
        for (std::size_t f = 0; f < entries_.size(); ++f) {
            const Entry& entry = entries_[f];
            const auto field = static_cast<PetscInt>(f);
            const auto count = static_cast<PetscInt>(entry.num_components);
            const std::string label =
                entry.tag == 0 ? entry.name : std::format("{}_{}", entry.name, entry.tag);
            FALL_N_PETSC_CHECK(PetscSectionSetFieldName(section, field, label.c_str()));
            FALL_N_PETSC_CHECK(PetscSectionSetFieldComponents(section, field, count));
            for (std::size_t node = 0; node < entry.present.size(); ++node) {
                if (entry.present[node] != 0) {
                    FALL_N_PETSC_CHECK(PetscSectionAddDof(section, points_[node], count));
                    FALL_N_PETSC_CHECK(
                        PetscSectionSetFieldDof(section, points_[node], field, count));
                }
            }
        }
        for (const auto& [node, positions] : constraints_) {
            const PetscInt point = point_of(node);
            FALL_N_PETSC_CHECK(PetscSectionSetConstraintDof(
                section, point, static_cast<PetscInt>(positions.size())));
            for (std::size_t f = 0; f < entries_.size(); ++f) {
                FALL_N_PETSC_CHECK(PetscSectionSetFieldConstraintDof(
                    section, point, static_cast<PetscInt>(f),
                    static_cast<PetscInt>(field_positions(node, positions, f).size())));
            }
        }
        FALL_N_PETSC_CHECK(PetscSectionSetUp(section));
        write_constraints();
        if (dm_) {
            FALL_N_PETSC_CHECK(DMSetLocalSection(dm_.get(), section));
            FALL_N_PETSC_CHECK(DMSetUp(dm_.get()));
        }
    }

    /// A field of the map as a value, for a program that knows its fields at run time only.
    struct FieldEntry {
        std::string name;              ///< name of the field
        int tag{0};                    ///< tag that tells repeated fields apart
        std::size_t num_components{0}; ///< unknowns of the field on a node [-]

        /// Memberwise equality.
        [[nodiscard]] bool operator==(const FieldEntry&) const = default;
    };

    /// The fields that some node carries, with their tags, in their order on a node.
    [[nodiscard]] std::vector<FieldEntry> fields() const
    {
        std::vector<FieldEntry> out;
        out.reserve(entries_.size());
        for (const Entry& entry : entries_) {
            out.push_back(FieldEntry{
                .name = entry.name, .tag = entry.tag, .num_components = entry.num_components});
        }
        return out;
    }

    /// True once set_up() has numbered the unknowns.
    [[nodiscard]] bool is_set_up() const noexcept { return static_cast<bool>(section_); }

    /// True when the node carries the field F with the tag.
    ///
    /// \tparam F  the field, a model of mesh::Field
    /// \throws fall_n::Error of kind usage for an unknown node
    template <mesh::Field F>
    [[nodiscard]] bool has(std::size_t node, int tag = 0) const
    {
        static_cast<void>(point_of(node));
        const auto f = find(F::name, tag);
        return f && carries(node, *f);
    }

    /// Number of unknowns of a node, over all its fields [-].
    ///
    /// \throws fall_n::Error of kind usage for an unknown node
    [[nodiscard]] std::size_t num_dofs(std::size_t node) const
    {
        static_cast<void>(point_of(node));
        return first_position(node, entries_.size());
    }

    /// Number of unknowns of the map, over all its nodes and the constrained ones included: the
    /// size of a local vector [-].
    [[nodiscard]] std::size_t num_dofs() const noexcept
    {
        std::size_t count = 0;
        for (const Entry& entry : entries_) {
            count += entry.num_components *
                     static_cast<std::size_t>(std::ranges::count(entry.present, std::uint8_t{1}));
        }
        return count;
    }

    /// Position of the first component of the field F among the unknowns of a node, the number
    /// that Model::prescribe and constrain take.
    ///
    /// \tparam F  the field, a model of mesh::Field
    /// \throws fall_n::Error of kind usage when the node does not carry the field
    template <mesh::Field F>
    [[nodiscard]] std::size_t position(std::size_t node, int tag = 0) const
    {
        if (!has<F>(node, tag)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::DofMap::position: node {} does not carry the field "
                                    "'{}' with tag {}",
                                    node, std::string_view{F::name}, tag)};
        }
        return first_position(node, *find(F::name, tag));
    }

    /// Local indices of the unknowns of a node, over all its fields in their order.
    ///
    /// They index the local vectors of dm(), the constrained unknowns included.
    ///
    /// \throws fall_n::Error of kind usage before set_up() and for an unknown node
    [[nodiscard]] mesh::DofRange dofs(std::size_t node) const
    {
        require_set_up();
        const PetscInt point = point_of(node);
        PetscInt count = 0;
        PetscInt first = 0;
        FALL_N_PETSC_CHECK(PetscSectionGetDof(section_.get(), point, &count));
        FALL_N_PETSC_CHECK(PetscSectionGetOffset(section_.get(), point, &first));
        return mesh::DofRange{first, first + count};
    }

    /// Local indices of the components of the field F of a node; empty when the node does not
    /// carry it.
    ///
    /// \tparam F  the field, a model of mesh::Field
    /// \throws fall_n::Error of kind usage before set_up() and for an unknown node
    template <mesh::Field F>
    [[nodiscard]] mesh::DofRange dofs(std::size_t node, int tag = 0) const
    {
        return dofs(node, std::string_view{F::name}, tag);
    }

    /// Local indices of the components of a field of a node, found by the name of the field;
    /// empty when the node does not carry it.
    ///
    /// \param node  id of the node
    /// \param name  name of the field, one of fields()
    /// \param tag   tag of the field, 0 for a field that does not repeat
    /// \throws fall_n::Error of kind usage before set_up() and for an unknown node
    [[nodiscard]] mesh::DofRange dofs(std::size_t node, std::string_view name, int tag = 0) const
    {
        require_set_up();
        const PetscInt point = point_of(node);
        const auto f = find(name, tag);
        if (!f || !carries(node, *f)) {
            return mesh::DofRange{0, 0};
        }
        PetscInt first = 0;
        FALL_N_PETSC_CHECK(
            PetscSectionGetFieldOffset(section_.get(), point, static_cast<PetscInt>(*f), &first));
        return mesh::DofRange{first, first + static_cast<PetscInt>(entries_[*f].num_components)};
    }

    /// Plex id of the vertex of a node, its point in the DM and in the section.
    ///
    /// \throws fall_n::Error of kind usage for an unknown node
    [[nodiscard]] PetscInt plex_id(std::size_t node) const { return point_of(node); }

    /// Section of the unknowns in the local vectors of dm(); not owned by the caller.
    ///
    /// \throws fall_n::Error of kind usage before set_up()
    [[nodiscard]] PetscSection section() const
    {
        require_set_up();
        return section_.get();
    }

    /// The DM of the unknowns, a clone of the DM of the domain; not owned by the caller. It has
    /// a local section after set_up(). Null for a map without a mesh.
    [[nodiscard]] DM dm() const noexcept { return dm_.get(); }
};

} // namespace fall_n
