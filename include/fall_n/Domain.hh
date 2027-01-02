// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Domain, the discretized region of a body: its geometric nodes (geom::Vertex), its
/// cells (mesh::Cell) with their integration points, named groups of face cells, and the
/// mesh::Plex that holds the incidence graph of cells and vertices with three labels
/// [KnepleyKarpeev2009_DMPlex].

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <optional>
#include <format>
#include <iostream>
#include <memory>
#include <vector>
#include <map>
#include <string>
#include <string_view>
#include <set>
#include <span>
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <tuple>
#include <concepts>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <fall_n/Error.hh>
#include <fall_n/math/Embeddable.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/mesh/Plex.hh>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/FaceSide.hh>
#include <fall_n/mesh/partition.hh>
#include <fall_n/petsc/detail/gather.hh>

namespace fall_n {

/// Discretized region Ω_h = ∪_e Ω_e of a body: its nodes, cells, face groups and DMPlex topology.
///
/// Under the engineering convention the body is identified with its reference region, and a
/// Domain holds the mesh of that region. It owns:
/// - the geometric nodes, as geom::Vertex<dim>. Every node of every cell is a vertex here,
///   mid-edge and interior nodes of quadratic cells included, so "vertex" means a depth-0
///   entity of the plex and not only a corner of a cell;
/// - the cells, as mesh::Cell<dim>: a reference cell with its geometric map, node ids and a
///   quadrature rule. Cells of different topological dimension may coexist, for example beam
///   lines, shell quadrilaterals and solid hexahedra;
/// - face cells, mesh::Cell objects of one dimension less, in groups named by a physical
///   group ("Fixed", "Load", …) for boundary conditions and boundary integrals. They are not
///   entities of the plex;
/// - the mesh::Plex `plex`, filled by build().
///
/// It has geometry and topology alone. The unknowns of a problem posed on it belong to the
/// model, which keeps them in a DofMap, so any number of models share a domain. A Node is a
/// vertex seen from one model (Model::node).
///
/// Life cycle: add_node and add_cell in any order, face groups if needed, then build().
/// build() binds every cell to its vertices, places the integration points and assembles the
/// plex, which Model then reads. Cells hold pointers to vertices, so adding a node after the
/// cells are bound leaves them dangling.
///
/// Vertices are found by user id through a direct-address table with (largest id + 1) entries,
/// which add_node keeps up to date. Ids need not be contiguous.
///
/// The Domain owns a DM handle through `plex`, so it is movable and not copyable.
///
/// Several ranks. A domain lives on the communicator given to its constructor, PETSC_COMM_SELF by
/// default. On a communicator of several ranks every rank describes the whole mesh with the same
/// calls, and build() leaves on each rank the cells that a partition gives it, with their
/// vertices. The partition is the bisection of mesh::bisect_centers, or the one of
/// set_partition(). After build(), num_cells(), cells(), num_nodes(), vertices() and faces() are
/// those of this rank, and the ids of the nodes stay those of the mesh. The lowest rank that uses
/// a vertex owns it (owns_vertex). The calls that change the mesh come before build(), except
/// add_plane_faces(), which every rank makes.
///
/// \code
/// fall_n::Domain<3> domain{PETSC_COMM_WORLD};
/// // add_node and add_cell for the whole mesh, on every rank
/// domain.build(); // each rank keeps its part
/// \endcode
///
/// The const accessors change nothing, so any number of threads may read a const Domain, with
/// one exception: face_sides() finds the sides of a group at its first call for that group.
///
/// \tparam dim  dimension of the ambient space, 1 ≤ dim ≤ 3 (math::Embeddable)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
class Domain {

    /// Geometric nodes in insertion order, or in id order after sort_vertices.
    std::vector<geom::Vertex<dim>> vertices_;
    /// The cells of the mesh in insertion order, the storage behind cells() and cell(i); cell e
    /// gets plex id e from build(). Face cells are kept apart, in faces_.
    std::vector<mesh::Cell<dim>> cells_;

    /// Face cells by group name (for example "Fixed" or "Load"), the storage behind
    /// faces(name). They are bound to the same vertices as the cells. They are not entities of
    /// the plex.
    std::map<std::string, std::vector<mesh::Cell<dim>>> faces_;

    /// Sides of the faces of one group, one face after the other.
    struct SideList {
        std::vector<std::size_t> offsets;  ///< face i has sides offsets[i] … offsets[i + 1] − 1
        std::vector<mesh::FaceSide> sides; ///< the sides, by face and then by cell
    };
    /// Sides of the groups that face_sides has read. A new cell empties it and a new face
    /// drops its group.
    std::map<std::string, SideList> face_sides_;

    /// Position in the storage of a vertex id that no vertex has.
    static constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
    /// Direct-address table: vertices_[position_by_id_[id]] is the vertex with that id, and
    /// position_by_id_[id] is `absent` when no vertex has it.
    std::vector<std::size_t> position_by_id_;

    /// True from build() to the next change of the vertices or of the cells.
    bool is_built_{false};

    /// What this rank knows of the whole mesh after build() on several ranks.
    struct Distribution {
        std::size_t num_cells{0};             ///< cells of the mesh
        std::size_t num_nodes{0};             ///< nodes of the mesh
        std::size_t plex_dim{0};              ///< largest topological dimension of its cells
        std::vector<bool> has_id;             ///< has_id[id]: the mesh has a node with that id
        std::vector<std::size_t> cells;       ///< place in the mesh of each cell of this rank
        std::vector<std::size_t> first_point; ///< integration points before each cell of this rank
        std::vector<int> owner;               ///< rank that owns each vertex of this rank
        std::vector<PetscInt> owner_id;       ///< plex id of each vertex on its owner
        std::vector<bool> is_shared;          ///< vertices that another rank has too
        /// Faces between a cell of this rank and one of another, by their nodes.
        std::set<std::vector<PetscInt>> cut_faces;
    };
    std::optional<Distribution> distribution_; ///< set by build() on several ranks
    std::vector<int> partition_;               ///< rank of each cell, or empty for the bisection
    std::vector<double> cell_weights_;         ///< weights of the bisection, or empty for 1

    /// Label value of each physical group of the cells: 1, 2, … in order of first appearance
    /// in cells(). Filled by build(); face groups are not numbered.
    std::map<std::string, PetscInt, std::less<>> physical_group_ids_;
    /// Integration points of the cells, Σ_e num_points(e) [-].
    std::size_t num_gauss_points_{0};

    /// Stratum of a plex entity, the value written in stratum_label.
    ///
    /// In the non-interpolated plex of build() the stratum equals the DMPlex depth of the
    /// entity. A cell is in the cell stratum whatever its topological dimension; dim_label
    /// tells the dimensions apart.
    enum class Stratum : PetscInt {
        vertex = 0, ///< depth-0 entity: a geometric node of the mesh
        cell = 1    ///< depth-1 entity: a cell
    };

public:
    /// The mesh::Plex of this domain, the DMPlex of its cells and vertices with their cones and
    /// labels.
    ///
    /// build() fills it. The chart is [0, num_cells() + num_nodes()): cell e has plex id e and
    /// the k-th vertex in storage order has plex id num_cells() + k.
    mesh::Plex plex;

    /// Name of the DMLabel that holds the Stratum of every entity: 0 for a vertex, 1 for a cell.
    static constexpr std::string_view stratum_label{"fall_n.point_role"};
    /// Name of the DMLabel that holds the topological dimension of every entity: tdim() of a
    /// cell, 0 for a vertex.
    static constexpr std::string_view dim_label{"fall_n.topological_dim"};
    /// Name of the DMLabel that holds the group_id of every cell that has a physical group.
    /// Vertices and cells without a group have no value in it.
    static constexpr std::string_view group_label{"fall_n.physical_group_id"};

    /// Communicator of the domain, the one given to its constructor.
    [[nodiscard]] MPI_Comm comm() const noexcept { return plex.comm(); }
    /// True when build() left on this rank its part of a mesh on several ranks.
    [[nodiscard]] bool is_distributed() const noexcept { return distribution_.has_value(); }
    /// Number of nodes of the whole mesh, num_nodes() on one rank [-].
    [[nodiscard]] std::size_t num_global_nodes() const noexcept
    {
        return distribution_ ? distribution_->num_nodes : vertices_.size();
    }
    /// Number of cells of the whole mesh, num_cells() on one rank [-].
    [[nodiscard]] std::size_t num_global_cells() const noexcept
    {
        return distribution_ ? distribution_->num_cells : cells_.size();
    }
    /// Place of a cell of this rank among the cells of the whole mesh, in the order of add_cell;
    /// i on one rank.
    ///
    /// \pre i < num_cells() (not checked)
    [[nodiscard]] std::size_t global_cell_index(std::size_t i) const noexcept
    {
        return distribution_ ? distribution_->cells[i] : i;
    }

    /// Number of geometric nodes, the size of vertices() [-].
    inline std::size_t num_nodes() const { return vertices_.size(); };
    /// Number of cells, face cells excluded [-].
    inline std::size_t num_cells() const { return cells_.size(); };
    /// Topological dimension of the plex: the largest tdim() of the cells of the mesh, 0 without
    /// cells [-].
    inline std::size_t plex_dim() const
    {
        std::size_t max_dim = 0;
        for (const auto& cell : cells_) {
            max_dim = std::max(max_dim, cell.tdim());
        }
        return distribution_ ? distribution_->plex_dim : max_dim;
    }

    /// Label value of a physical group in group_label.
    ///
    /// build() numbers the groups of the cells 1, 2, … in order of first appearance in cells().
    ///
    /// \param group  physical group name
    /// \return the value, or std::nullopt when no cell has that group or build() has not run
    std::optional<PetscInt> group_id(std::string_view group) const
    {
        if (auto it = physical_group_ids_.find(group); it != physical_group_ids_.end()) {
            return it->second;
        }
        return std::nullopt;
    }

    /// Total number of integration points of the cells, Σ_e num_points(e); face cells excluded.
    ///
    /// \return the count over the cells added so far [-]
    std::size_t num_integration_points() const noexcept { return num_gauss_points_; }

private:
    /// Throws on a distributed mesh, where this rank holds only its part.
    void require_whole(std::string_view member) const
    {
        if (distribution_) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Domain::{}: build() has left on this rank its part of "
                                    "the mesh; call it before build(), on every rank",
                                    member)};
        }
    }

    /// Enters the vertex at a position of the storage in the id table.
    void index_vertex(std::size_t position)
    {
        const std::size_t id = vertices_[position].id();
        if (id >= position_by_id_.size()) {
            position_by_id_.resize(id + 1, absent);
        }
        position_by_id_[id] = position;
    }

    /// Position of a vertex in the storage.
    ///
    /// \throws fall_n::Error of kind usage when no vertex has the id
    [[nodiscard]] std::size_t position_of(std::size_t id) const
    {
        if (!has_vertex(id)) {
            if (is_mesh_node(id)) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::Domain: the node with id {} is on another rank "
                                        "(has_vertex tells)",
                                        id)};
            }
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Domain: the mesh has no node with id {}", id)};
        }
        return position_by_id_[id];
    }

    /// Vertex with an id, for the binding of the cells.
    ///
    /// \pre a vertex with this id exists (not checked)
    [[nodiscard]] const geom::Vertex<dim>* vertex_of(PetscInt id) const noexcept
    {
        return &vertices_[position_by_id_[static_cast<std::size_t>(id)]];
    }

    /// Numbers the physical groups of the cells 1, 2, … in order of first appearance.
    void rebuild_group_ids()
    {
        physical_group_ids_.clear();
        PetscInt next_id = 1;
        for (const auto& cell : cells_) {
            if (!cell.has_group())
                continue;
            const auto& group = cell.group();
            if (!physical_group_ids_.contains(group)) {
                physical_group_ids_.emplace(group, next_id++);
            }
        }
    }

    /// Writes stratum_label, dim_label and group_label on every cell and vertex entity of the
    /// plex.
    ///
    /// \pre every cell has its plex id and the physical groups are numbered (not checked)
    void label_mesh_points()
    {
        for (const auto& cell : cells_) {
            const auto plex_id = cell.plex_id();
            plex.set_label(stratum_label, plex_id, static_cast<PetscInt>(Stratum::cell));
            plex.set_label(dim_label, plex_id, static_cast<PetscInt>(cell.tdim()));

            if (cell.has_group()) {
                if (const auto group_id = physical_group_ids_.find(cell.group());
                    group_id != physical_group_ids_.end()) {
                    plex.set_label(group_label, plex_id, group_id->second);
                }
            }
        }

        for (std::size_t k = 0; k < vertices_.size(); ++k) {
            const auto plex_id = static_cast<PetscInt>(cells_.size() + k);
            plex.set_label(stratum_label, plex_id, static_cast<PetscInt>(Stratum::vertex));
            plex.set_label(dim_label, plex_id, 0);
        }
    }

    /// Ranks that use each vertex of the whole mesh. Nearly every vertex has one, so the others
    /// are kept apart.
    struct VertexUsers {
        std::vector<int> first;                        ///< first rank found, −1 for none
        std::vector<std::pair<std::size_t, int>> rest; ///< (vertex, another rank)

        /// Notes that a rank uses the vertex at a position of the storage.
        void add(std::size_t position, int rank)
        {
            if (first[position] < 0) {
                first[position] = rank;
            } else if (first[position] != rank) {
                rest.emplace_back(position, rank);
            }
        }
        /// Puts the ranks of each vertex together, once each.
        void sort()
        {
            std::ranges::sort(rest);
            const auto repeated = std::ranges::unique(rest);
            rest.erase(repeated.begin(), repeated.end());
        }
    };

    /// Rank of every cell: the partition of the program, or the bisection of the centers.
    [[nodiscard]] std::vector<int> rank_cells(int num_ranks) const
    {
        if (partition_.empty()) {
            std::vector<std::array<double, dim>> centers(cells_.size());
            for (std::size_t e = 0; e < cells_.size(); ++e) {
                const auto& cell = cells_[e];
                for (std::size_t a = 0; a < cell.num_nodes(); ++a) {
                    const geom::Vertex<dim>& vertex = *vertex_of(cell.node_id(a));
                    for (std::size_t k = 0; k < dim; ++k) {
                        centers[e][k] += vertex.coord(k) / static_cast<double>(cell.num_nodes());
                    }
                }
            }
            return mesh::bisect_centers<dim>(centers, cell_weights_, num_ranks);
        }
        if (partition_.size() != cells_.size()) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::Domain::build: the partition has {} ranks for {} cells",
                            partition_.size(), cells_.size())};
        }
        for (const int rank : partition_) {
            if (rank < 0 || rank >= num_ranks) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::Domain::build: the partition gives a cell to rank "
                                        "{}, and the communicator has {}",
                                        rank, num_ranks)};
            }
        }
        return partition_;
    }

    /// Leaves on this rank its cells and faces, with their vertices.
    ///
    /// Every rank holds the whole mesh when it calls it, so all of them find the same owners and
    /// the same numbering without a message. A face goes to the rank of the first cell that it
    /// bounds, and one that bounds no cell to the first rank of its first node.
    void distribute(int num_ranks)
    {
        int rank = 0;
        MPI_Comm_rank(comm(), &rank);
        const std::vector<int> cell_ranks = rank_cells(num_ranks);

        Distribution whole;
        whole.num_cells = cells_.size();
        whole.num_nodes = vertices_.size();
        whole.plex_dim = plex_dim();
        whole.has_id.resize(position_by_id_.size());
        for (const auto& vertex : vertices_) {
            whole.has_id[vertex.id()] = true;
        }

        // 1. The ranks that use each vertex, by its cells and by its faces.
        VertexUsers users{.first = std::vector<int>(vertices_.size(), -1), .rest = {}};
        const auto use = [&](const mesh::Cell<dim>& cell, int user) {
            for (std::size_t a = 0; a < cell.num_nodes(); ++a) {
                users.add(position_of(static_cast<std::size_t>(cell.node_id(a))), user);
            }
        };
        std::vector<PetscInt> cell_counts(static_cast<std::size_t>(num_ranks), 0);
        for (std::size_t e = 0; e < cells_.size(); ++e) {
            use(cells_[e], cell_ranks[e]);
            ++cell_counts[static_cast<std::size_t>(cell_ranks[e])];
        }
        for (auto& [name, faces] : faces_) {
            const SideList list = find_sides(faces);
            std::vector<mesh::Cell<dim>> own;
            for (std::size_t i = 0; i < faces.size(); ++i) {
                const auto sides = std::span{list.sides}.subspan(
                    list.offsets[i], list.offsets[i + 1] - list.offsets[i]);
                const std::size_t node = position_of(static_cast<std::size_t>(faces[i].node_id(0)));
                const int face_rank =
                    sides.empty() ? std::max(users.first[node], 0) : cell_ranks[sides.front().cell];
                use(faces[i], face_rank);
                if (std::ranges::any_of(sides, [&](const mesh::FaceSide& side) {
                        return cell_ranks[side.cell] != face_rank;
                    })) {
                    whole.cut_faces.insert(sorted_nodes(faces[i]));
                }
                if (face_rank == rank) {
                    own.push_back(std::move(faces[i]));
                }
            }
            faces = std::move(own);
        }
        users.sort();

        // 2. The vertices of this rank in the order of the storage, with the plex id that each
        //    has on its owner: every rank numbers its cells first and then its vertices.
        std::vector<PetscInt> counts(static_cast<std::size_t>(num_ranks), 0);
        std::vector<geom::Vertex<dim>> own_vertices;
        auto next = users.rest.cbegin();
        for (std::size_t k = 0; k < vertices_.size(); ++k) {
            const auto begin = next;
            while (next != users.rest.cend() && next->first == k) {
                ++next;
            }
            const std::span<const std::pair<std::size_t, int>> others{begin, next};
            const int first = std::max(users.first[k], 0); // rank 0 for a node without cells
            int owner = first;
            bool is_mine = first == rank;
            for (const auto& [position, other] : others) {
                owner = std::min(owner, other);
                is_mine = is_mine || other == rank;
            }
            if (is_mine) {
                const auto o = static_cast<std::size_t>(owner);
                own_vertices.push_back(vertices_[k]);
                whole.owner.push_back(owner);
                whole.owner_id.push_back(cell_counts[o] + counts[o]);
                whole.is_shared.push_back(!others.empty());
            }
            ++counts[static_cast<std::size_t>(first)];
            for (const auto& [position, other] : others) {
                ++counts[static_cast<std::size_t>(other)];
            }
        }

        // 3. The cells of this rank.
        std::vector<mesh::Cell<dim>> own_cells;
        std::size_t num_points = 0;
        num_gauss_points_ = 0;
        for (std::size_t e = 0; e < cells_.size(); ++e) {
            const std::size_t count = cells_[e].num_points();
            if (cell_ranks[e] == rank) {
                whole.cells.push_back(e);
                whole.first_point.push_back(num_points);
                num_gauss_points_ += count;
                own_cells.push_back(std::move(cells_[e]));
            }
            num_points += count;
        }

        cells_ = std::move(own_cells);
        vertices_ = std::move(own_vertices);
        std::ranges::fill(position_by_id_, absent);
        for (std::size_t k = 0; k < vertices_.size(); ++k) {
            index_vertex(k);
        }
        face_sides_.clear();
        partition_ = {};
        cell_weights_ = {};
        distribution_ = std::move(whole);
    }

    /// Tells the DM which vertices of this rank belong to another one.
    void share_vertices()
    {
        int rank = 0;
        MPI_Comm_rank(comm(), &rank);
        std::vector<PetscInt> ghosts;
        std::vector<PetscSFNode> owners;
        for (std::size_t k = 0; k < vertices_.size(); ++k) {
            if (distribution_->owner[k] != rank) {
                ghosts.push_back(static_cast<PetscInt>(cells_.size() + k));
                owners.push_back(
                    {.rank = distribution_->owner[k], .index = distribution_->owner_id[k]});
            }
        }
        plex.share(std::move(ghosts), std::move(owners));
    }

    /// Leaves once, among the ranks, the faces that add_plane_faces has just added to a group.
    ///
    /// Two ranks find the face between their cells. The lowest keeps it, unless another rank had
    /// it from before. The group exists on every rank when some rank has a face in it.
    ///
    /// \param group_name  name of the group
    /// \param num_before   number of faces that the group had on this rank before the call
    void settle_faces(const std::string& group_name, std::size_t num_before)
    {
        int rank = 0;
        MPI_Comm_rank(comm(), &rank);

        int has_group = faces_.contains(group_name) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &has_group, 1, MPI_INT, MPI_MAX, comm());
        if (has_group == 0) {
            return;
        }
        auto& faces = faces_[group_name];

        // The faces that another rank may have, one after the other: 1 for a new face or 0, the
        // number of nodes and their ids.
        std::vector<PetscInt> mine;
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto nodes = sorted_nodes(faces[i]);
            const bool may_repeat = std::ranges::all_of(nodes, [this](PetscInt id) {
                return distribution_->is_shared[position_of(static_cast<std::size_t>(id))];
            });
            if (may_repeat) {
                mine.push_back(i >= num_before ? 1 : 0);
                mine.push_back(static_cast<PetscInt>(nodes.size()));
                mine.insert(mine.end(), nodes.begin(), nodes.end());
            }
        }
        const auto all = petsc::detail::gather_ranks(comm(), std::span<const PetscInt>{mine});

        // The faces of the other ranks, and whether this rank leaves them its own.
        std::map<std::vector<PetscInt>, bool> found;
        for (int other = 0; other < all.num_ranks(); ++other) {
            if (other == rank) {
                continue;
            }
            const std::span<const PetscInt> theirs = all.of(other);
            for (std::size_t at = 0; at < theirs.size();) {
                const bool is_added = theirs[at] == 1;
                const auto size = static_cast<std::size_t>(theirs[at + 1]);
                const auto nodes = theirs.subspan(at + 2, size);
                bool& yields = found[std::vector<PetscInt>(nodes.begin(), nodes.end())];
                yields = yields || !is_added || other < rank;
                at += 2 + size;
            }
        }
        std::vector<mesh::Cell<dim>> kept;
        kept.reserve(faces.size());
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto match = found.find(sorted_nodes(faces[i]));
            if (match != found.end()) {
                distribution_->cut_faces.insert(match->first);
                if (i >= num_before && match->second) {
                    continue;
                }
            }
            kept.push_back(std::move(faces[i]));
        }
        faces = std::move(kept);
        face_sides_.erase(group_name);
    }

public:
    /// True when the whole mesh has a node with the id, on this rank or on another.
    ///
    /// \param id  user id
    [[nodiscard]] bool is_mesh_node(std::size_t id) const noexcept
    {
        return distribution_ ? id < distribution_->has_id.size() && distribution_->has_id[id]
                             : has_vertex(id);
    }

    /// One more than the largest id of a node of the whole mesh, 0 without nodes [-].
    [[nodiscard]] std::size_t id_bound() const noexcept { return position_by_id_.size(); }

    /// True when another rank has the vertex too, so the two meet at its node. False on one rank.
    ///
    /// \param id  user id of a vertex of this rank
    /// \throws fall_n::Error of kind usage when no vertex of this rank has the id
    [[nodiscard]] bool is_shared_vertex(std::size_t id) const
    {
        const std::size_t position = position_of(id);
        return distribution_ && distribution_->is_shared[position];
    }

    /// True when this rank owns the vertex, the lowest rank that uses it. On one rank it owns all.
    ///
    /// The owner of a vertex adds the load of its node once and numbers its unknowns.
    ///
    /// \param id  user id of a vertex of this rank
    /// \throws fall_n::Error of kind usage when no vertex of this rank has the id
    [[nodiscard]] bool owns_vertex(std::size_t id) const
    {
        const std::size_t position = position_of(id);
        if (!distribution_) {
            return true;
        }
        int rank = 0;
        MPI_Comm_rank(comm(), &rank);
        return distribution_->owner[position] == rank;
    }

    /// Says which rank keeps each cell, in place of the bisection of build().
    ///
    /// It has no effect on a communicator of one rank.
    ///
    /// \param ranks  rank of each cell in the order of add_cell, the same list on every rank
    /// \throws fall_n::Error of kind usage after build() on several ranks. build() checks the list
    void set_partition(std::vector<int> ranks)
    {
        require_whole("set_partition");
        partition_ = std::move(ranks);
    }

    /// Weights the cells for the bisection of build(), such as the cost of their materials.
    ///
    /// \param weights  weight of each cell in the order of add_cell, not negative; empty for equal
    ///                 weights
    /// \throws fall_n::Error of kind usage after build() on several ranks. build() checks the list
    void set_cell_weights(std::vector<double> weights)
    {
        require_whole("set_cell_weights");
        cell_weights_ = std::move(weights);
    }

    /// True when a vertex has the id. On several ranks it answers for the vertices of this rank.
    ///
    /// \param id  user id
    [[nodiscard]] bool has_vertex(std::size_t id) const noexcept
    {
        return id < position_by_id_.size() && position_by_id_[id] != absent;
    }

    /// Vertex with a given user id.
    ///
    /// \param id  user id, the tag of add_node
    /// \return the vertex, valid until the next add_node or sort_vertices
    /// \throws fall_n::Error of kind usage when no vertex has the id (has_vertex tells)
    [[nodiscard]] const geom::Vertex<dim>& vertex(std::size_t id) const
    {
        return vertices_[position_of(id)];
    }

    /// The geometric nodes in storage order; the view is invalidated by add_node.
    [[nodiscard]] std::span<const geom::Vertex<dim>> vertices() const noexcept
    {
        return std::span<const geom::Vertex<dim>>(vertices_);
    }

    /// Plex id of a vertex: num_cells() plus its position in vertices(). It is an entity of the
    /// plex after build().
    ///
    /// \param id  user id of the vertex
    /// \throws fall_n::Error of kind usage when no vertex has the id (has_vertex tells)
    [[nodiscard]] PetscInt vertex_plex_id(std::size_t id) const
    {
        return static_cast<PetscInt>(cells_.size() + position_of(id));
    }

    /// The cells in insertion order, face cells excluded; cell e has plex id e after build().
    ///
    /// The view is invalidated by add_cell.
    std::span<mesh::Cell<dim>> cells() { return std::span<mesh::Cell<dim>>(cells_); };
    /// The cells in insertion order, read-only.
    std::span<const mesh::Cell<dim>> cells() const
    {
        return std::span<const mesh::Cell<dim>>(cells_);
    };
    /// Cell i, the i-th cell added by add_cell (0-based), with plex id i after build().
    ///
    /// \pre i < num_cells() (not checked)
    mesh::Cell<dim>& cell(std::size_t i) { return cells_[i]; };
    /// Cell i, read-only.
    ///
    /// \pre i < num_cells() (not checked)
    const mesh::Cell<dim>& cell(std::size_t i) const { return cells_[i]; };
    /// Tells whether build() has run after the last change of the vertices and of the cells.
    [[nodiscard]] bool is_built() const noexcept { return is_built_; }

    /// Sorts the vertices by id.
    ///
    /// Plex ids follow the storage order, so sorting makes them follow the ids.
    ///
    /// \pre no cell is bound yet (not checked): a bound cell keeps pointers to storage slots
    ///      that hold other vertices after the sort
    void sort_vertices()
    {
        require_whole("sort_vertices");
        std::ranges::sort(vertices_, {}, &geom::Vertex<dim>::id);
        for (std::size_t k = 0; k < vertices_.size(); ++k) {
            index_vertex(k);
        }
        is_built_ = false;
    }

private:
    /// Node ids of a cell in increasing order. They identify a face, whatever the cell that
    /// it is seen from.
    [[nodiscard]] static std::vector<PetscInt> sorted_nodes(const mesh::Cell<dim>& cell)
    {
        std::vector<PetscInt> ids(cell.num_nodes());
        for (std::size_t k = 0; k < ids.size(); ++k) {
            ids[k] = cell.node_id(k);
        }
        std::ranges::sort(ids);
        return ids;
    }

    /// Finds the sides of the faces of a group among the cells, by their nodes.
    ///
    /// A cell with fewer nodes on the group than the smallest face has is skipped without
    /// reading its faces.
    [[nodiscard]] SideList find_sides(const std::vector<mesh::Cell<dim>>& faces) const
    {
        std::map<std::vector<PetscInt>, std::vector<mesh::FaceSide>> found;
        std::unordered_set<PetscInt> touched;
        std::size_t fewest = std::numeric_limits<std::size_t>::max();
        for (const auto& face : faces) {
            const auto key = sorted_nodes(face);
            touched.insert(key.begin(), key.end());
            fewest = std::min(fewest, key.size());
            found.try_emplace(key);
        }

        std::vector<PetscInt> key;
        for (std::size_t e = 0; e < cells_.size(); ++e) {
            const auto& cell = cells_[e];
            std::size_t shared = 0;
            for (std::size_t k = 0; k < cell.num_nodes(); ++k) {
                shared += touched.count(cell.node_id(k));
            }
            if (shared < fewest) {
                continue;
            }
            for (std::size_t f = 0; f < cell.num_faces(); ++f) {
                key.clear();
                for (const std::size_t k : cell.face_nodes(f)) {
                    key.push_back(cell.node_id(k));
                }
                std::ranges::sort(key);
                if (const auto match = found.find(key); match != found.end()) {
                    match->second.push_back({.cell = e, .face = f});
                }
            }
        }

        SideList list;
        list.offsets.push_back(0);
        for (const auto& face : faces) {
            const auto& sides = found.at(sorted_nodes(face));
            list.sides.insert(list.sides.end(), sides.begin(), sides.end());
            list.offsets.push_back(list.sides.size());
        }
        return list;
    }

public:
    /// Tells whether a face group with this name exists.
    ///
    /// \param name  physical group name of the faces
    bool has_faces(const std::string& name) const { return faces_.count(name) > 0; }

    /// The face cells of a group, mesh::Cell objects of one dimension less than their cells.
    ///
    /// \param name  physical group name of the faces
    /// \return the faces in insertion order, or an empty span when the group does not exist;
    ///         the view is invalidated when faces are added to the same group
    std::span<mesh::Cell<dim>> faces(const std::string& name)
    {
        auto it = faces_.find(name);
        if (it == faces_.end())
            return {};
        return std::span<mesh::Cell<dim>>(it->second);
    }

    /// The sides of one face of a group: the cells that it bounds, each with the number that
    /// the face has in it.
    ///
    /// A face on the boundary has one side and a face between two cells has two. An edge of a
    /// mesh of shells may have more, and a face whose nodes are not those of a face of any
    /// cell has none. A side is found by its nodes, whatever added the face: add_face,
    /// add_plane_faces or the mesh reader. The first call for a group searches the cells
    /// that touch it and keeps the result until a cell, or a face of the group, is added.
    ///
    /// \code
    /// const auto sides = domain.face_sides("joint", i); // of domain.faces("joint")[i]
    /// if (sides.size() == 2) {
    ///     auto& below = domain.cell(sides[0].cell);
    ///     auto& above = domain.cell(sides[1].cell);
    /// }
    /// \endcode
    ///
    /// \param name  physical group name of the faces
    /// \param i     index of the face in faces(name)
    /// \return the sides in the order of the cells; the view is invalidated by the next cell,
    ///         or face of the group, that is added
    /// \throws fall_n::Error of kind usage when the group has no face i, and of kind unsupported
    ///         when a side of the face is a cell of another rank
    [[nodiscard]] std::span<const mesh::FaceSide> face_sides(const std::string& name, std::size_t i)
    {
        const auto group = faces_.find(name);
        if (group == faces_.end() || i >= group->second.size()) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::Domain::face_sides: the group '{}' has no face {}", name, i)};
        }
        if (distribution_ && distribution_->cut_faces.contains(sorted_nodes(group->second[i]))) {
            throw Error{ErrorKind::unsupported,
                        std::format("fall_n::Domain::face_sides: a side of face {} of the group "
                                    "'{}' is a cell of another rank",
                                    i, name)};
        }
        auto known = face_sides_.find(name);
        if (known == face_sides_.end()) {
            known = face_sides_.emplace(name, find_sides(group->second)).first;
        }
        const SideList& list = known->second;
        return std::span<const mesh::FaceSide>{list.sides}.subspan(
            list.offsets[i], list.offsets[i + 1] - list.offsets[i]);
    }

    /// Names of the face groups, in lexicographic order.
    std::vector<std::string> face_groups() const
    {
        std::vector<std::string> names;
        for (const auto& [name, _] : faces_)
            names.push_back(name);
        return names;
    }

    /// Creates a face cell from node ids and a quadrature rule and adds it to a named face group.
    ///
    /// The face is bound to its vertices by the next bind_points() or build(). It does not
    /// enter the plex.
    ///
    /// \tparam ElementType          concrete cell type of the face, for example
    ///                              mesh::Lagrange<3, 2, 2> for a four-node quadrilateral
    /// \tparam IntegrationStrategy  quadrature rule type, a model of gauss::Rule (checked by
    ///                              the mesh::Cell constructor)
    /// \param group_name  physical group name; the group is created if missing
    /// \param integrator  quadrature rule of the face, forwarded into the cell
    /// \param tag         id of the face cell
    /// \param node_ids    ElementType::num_nodes user node ids in the node order of
    ///                    ElementType; read and copied
    /// \return the added face cell, valid until another face is added to the same group
    template <typename ElementType, typename IntegrationStrategy>
    auto& add_face(const std::string& group_name,
                   IntegrationStrategy&& integrator,
                   std::size_t tag,
                   PetscInt node_ids[])
    {
        require_whole("add_face");
        face_sides_.erase(group_name);
        auto& vec = faces_[group_name];
        vec.emplace_back(
            mesh::Cell<dim>(ElementType(tag, std::span<PetscInt>(node_ids, ElementType::num_nodes)),
                            std::forward<IntegrationStrategy>(integrator)));
        return vec.back();
    }

    /// Adds to a face group every face of every cell whose nodes all lie on the plane x_d = val.
    ///
    /// Searches all cells; see the overload with a cell range for the details.
    ///
    /// \param group_name  physical group name of the faces it adds
    /// \param d           axis normal to the plane, 0 ≤ d < dim (not checked)
    /// \param val         coordinate of the plane along axis d [L]
    /// \param tol         absolute tolerance on |x_d − val| [L]. It must be smaller than half the
    ///                    node spacing normal to the plane and larger than the rounding error of
    ///                    the coordinates; the default 1e-6 suits meshes in meters or millimeters.
    /// \throws fall_n::Error of kind unsupported from mesh::Cell::make_face in a domain of one
    ///         dimension, where the faces are single nodes
    void add_plane_faces(const std::string& group_name, int d, double val, double tol = 1.0e-6)
    {
        add_plane_faces(group_name, d, val, tol, 0, cells_.size());
    }

    /// Adds to a face group every face of the cells in a range whose nodes all lie on the plane
    /// x_d = val.
    ///
    /// A node is on the plane when |x_d − val| < tol. For each cell of the range and each of
    /// its faces (codimension-1 subentities of its reference cell) whose nodes are all on the
    /// plane, mesh::Cell::make_face makes a face cell of the matching type and rule. The added
    /// face is bound to its vertices at once, so the function may run before build(). It reads
    /// geometry only and needs no plex.
    ///
    /// Face cells get the ids 900000, 900001, … in the order found. Known limitation: the
    /// numbering restarts at 900000 on every call, so faces of different calls share ids, and
    /// an id can equal a cell id when the mesh has 900000 cells or more. A face that two cells
    /// share, which happens on an interior plane, is added once, with the type and the node
    /// order that the first cell gives it, and a face that the group already holds is not added
    /// again, so a traction on the group acts once. Two faces that coincide and have nodes of
    /// their own, as on the lips of a slit, are two faces. face_sides gives the cells of each
    /// one. The faces of a bar are its end nodes, so a bar that ends on the plane, such as the
    /// reinforcement of a solid, adds none. When nothing matches, no group is created and
    /// has_faces(group_name) stays false.
    ///
    /// On several ranks, after build(), every rank makes the call and searches its own cells. A
    /// face between cells of two ranks is added on one of them, and the group exists on every
    /// rank when one has a face in it.
    ///
    /// \param group_name     physical group name of the faces it adds
    /// \param d              axis normal to the plane, 0 ≤ d < dim (not checked)
    /// \param val            coordinate of the plane along axis d [L]
    /// \param tol            absolute tolerance on |x_d − val| [L]
    /// \param element_begin  index of the first cell to search
    /// \param element_end    index one past the last cell to search; both bounds are clamped to
    ///                       num_cells()
    /// \pre every node id of the searched cells is a vertex id (not checked)
    /// \throws fall_n::Error of kind unsupported from mesh::Cell::make_face in a domain of one
    ///         dimension, where the faces are single nodes
    void add_plane_faces(const std::string& group_name,
                         int d,
                         double val,
                         double tol,
                         std::size_t element_begin,
                         std::size_t element_end)
    {
        // 1. User ids of the vertices on the plane.
        std::unordered_set<PetscInt> plane_node_ids;
        plane_node_ids.reserve(vertices_.size() / 4); // initial capacity only
        for (const auto& vertex : vertices_) {
            if (std::abs(vertex.coord(d) - val) < tol) {
                plane_node_ids.insert(static_cast<PetscInt>(vertex.id()));
            }
        }
        if (plane_node_ids.empty() && !distribution_)
            return;
        const std::size_t num_before = faces(group_name).size();

        // 2. Every face of every cell in the range, from the subentity tables of its
        //    reference cell.
        std::set<std::vector<PetscInt>> present; // the faces of the group, by their nodes
        if (const auto group = faces_.find(group_name); group != faces_.end()) {
            for (const auto& face : group->second) {
                present.insert(sorted_nodes(face));
            }
        }
        std::size_t surf_tag = 900000;
        const auto safe_begin = std::min(element_begin, cells_.size());
        const auto safe_end = std::min(element_end, cells_.size());

        for (std::size_t e = safe_begin; e < safe_end; ++e) {
            auto& elem = cells_[e];
            if (dim > 1 && elem.tdim() == 1) {
                continue;
            }
            const auto nf = elem.num_faces();

            for (std::size_t f = 0; f < nf; ++f) {
                auto local_indices = elem.face_nodes(f);
                const auto fn = local_indices.size();

                // The face matches when all of its nodes lie on the plane.
                bool all_on_plane = true;
                for (std::size_t k = 0; k < fn; ++k) {
                    PetscInt nid = elem.node_id(local_indices[k]);
                    if (plane_node_ids.find(nid) == plane_node_ids.end()) {
                        all_on_plane = false;
                        break;
                    }
                }

                if (all_on_plane) {
                    // User node ids of the face, in the node order of the face.
                    std::vector<PetscInt> face_node_ids(fn);
                    for (std::size_t k = 0; k < fn; ++k) {
                        face_node_ids[k] = elem.node_id(local_indices[k]);
                    }
                    std::vector<PetscInt> key = face_node_ids;
                    std::ranges::sort(key);
                    if (!present.insert(std::move(key)).second) {
                        continue; // the neighbor added it, or an earlier call
                    }
                    face_sides_.erase(group_name);

                    // The face cell, of the type and rule that make_face chooses.
                    auto& vec = faces_[group_name];
                    vec.push_back(elem.make_face(f, surf_tag++,
                                                 std::span<PetscInt>(face_node_ids.data(), fn)));

                    auto& face = vec.back();
                    for (std::size_t i = 0; i < fn; ++i) {
                        face.bind_point(i, vertex_of(face.node_id(i)));
                    }
                }
            }
        }
        if (distribution_) {
            settle_faces(group_name, num_before);
        }
    }

    /// Binds the cells to their vertices and places the integration points of every cell.
    ///
    /// Cell e numbers its points from offset_e = Σ_{k<e} num_points(k), so the integration-point
    /// ids are global and consecutive in the cell order of the whole mesh. Each point stores its physical position
    /// x(ξ_g) and the reference weight w_g of the rule, without the Jacobian factor. Face cells
    /// get no points. The loop over cells runs in parallel when OpenMP is enabled.
    ///
    /// \pre every node id of every cell is a vertex id (not checked)
    void setup_integration_points()
    {
        bind_points();
        const auto ne = cells_.size();

        // 1. Offset of the first point of each cell, a prefix sum.
        std::vector<std::size_t> offsets(ne);
        std::size_t total = 0;
        for (std::size_t i = 0; i < ne; ++i) {
            offsets[i] = distribution_ ? distribution_->first_point[i] : total;
            total += cells_[i].num_points();
        }

// 2. Place the points; each cell writes only its own points.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t i = 0; i < ne; ++i) {
            cells_[i].setup_integration_points(offsets[i]);
        }
    }

    /// Binds local node i of every cell and face cell to the vertex whose id is node id i of
    /// that cell.
    ///
    /// After it, the geometric map, Jacobian and measure of every cell can be evaluated. The
    /// loop over cells runs in parallel when OpenMP is enabled.
    ///
    /// \pre every node id of every cell is a vertex id (not checked)
    void bind_points()
    {
        const auto bind = [this](mesh::Cell<dim>& cell) {
            for (std::size_t i = 0; i < cell.num_nodes(); ++i) {
                cell.bind_point(i, vertex_of(cell.node_id(i)));
            }
        };
        const auto ne = cells_.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t e = 0; e < ne; ++e) {
            bind(cells_[e]);
        }
        for (auto& [name, faces] : faces_) {
            for (auto& face : faces) {
                bind(face);
            }
        }
    }

    /// Binds the cells, places the integration points and assembles the plex.
    ///
    /// Steps:
    /// 1. on a communicator of several ranks, the cells and the faces of this rank with their
    ///    vertices, and the rest released; then every cell and face cell bound to its vertices;
    /// 2. setup_integration_points();
    /// 3. the plex: dimension plex_dim(), chart [0, num_cells() + num_nodes()), plex id e for
    ///    cell e and num_cells() + k for the k-th vertex in storage order; the cone of a cell is
    ///    the plex ids of its nodes in its local node order; then supports and strata;
    /// 4. the labels stratum_label, dim_label and group_label, with the groups numbered over the
    ///    whole mesh, and the owner of each vertex that several ranks have.
    ///
    /// The plex is non-interpolated: a cell covers its vertices directly and there are no edge
    /// or face entities. Cells of different topological dimension share the depth-1 stratum and
    /// dim_label tells them apart. Face cells stay out of the plex and get no plex id.
    ///
    /// \pre PetscInitialize has run, since the plex creates its DM here (not checked)
    /// \pre on several ranks, every rank has described the same mesh and makes the call (not
    ///      checked)
    /// \pre every node id of every cell is a vertex id (not checked)
    /// \pre called once, after the last add_node and add_cell (not checked)
    /// \post is_built(); every cell and vertex has a plex id; group_id answers for the groups of
    ///       the cells
    /// \throws fall_n::Error of kind usage on several ranks: in a second call, and when the list of
    ///         set_partition or of set_cell_weights does not fit the cells
    void build()
    {
        require_whole("build");
        int num_ranks = 1;
        MPI_Comm_size(comm(), &num_ranks);
        rebuild_group_ids();
        if (num_ranks > 1) {
            distribute(num_ranks);
        }
        setup_integration_points();

        // A non-interpolated DMPlex: cells cover their vertices directly. Cells of
        // different topological dimension are told apart by labels, not by edge and
        // face entities in the incidence graph.
        plex.set_dim(static_cast<PetscInt>(plex_dim()));
        plex.set_chart(
            PetscInt(num_nodes() + num_cells())); // every cell and every vertex; no edges or faces

        PetscInt plex_id = 0;

        for (auto& e : cells_) {
            e.set_plex_id(plex_id);
            plex.set_cone_size(plex_id, e.num_nodes());
            ++plex_id;
        }

        plex.set_up();

        // The cone of each cell; vertices cover no lower entity.
        // One buffer serves every cell and grows to the largest node count.
        std::vector<PetscInt> cone;
        for (auto& e : cells_) {
            const auto nn = e.num_nodes();
            cone.resize(nn);
            for (std::size_t i = 0; i < nn; ++i) {
                cone[i] = vertex_plex_id(static_cast<std::size_t>(e.node_id(i)));
            }
            plex.set_cone(e.plex_id(), cone.data());
        }
        plex.symmetrize();
        if (distribution_) {
            share_vertices();
        }
        label_mesh_points();
        is_built_ = true;
    }

    /// Creates a cell of type ElementType from node ids and a quadrature rule and adds it to the
    /// cells of the domain.
    ///
    /// The cell is unbound until build() (or bind_points) runs, and it becomes
    /// cell num_cells() − 1, with that plex id after build().
    ///
    /// \tparam ElementType          concrete cell type, for example mesh::Lagrange<3, 2, 2, 2>
    ///                              (Hex8), mesh::Serendipity<3, 3, 2> (Hex20) or
    ///                              mesh::Lagrange<3, 2> (two-node line)
    /// \tparam IntegrationStrategy  quadrature rule type, a model of gauss::Rule (checked by
    ///                              the mesh::Cell constructor)
    /// \param integrator  quadrature rule of the cell, forwarded into it
    /// \param tag         id of the cell
    /// \param node_ids    ElementType::num_nodes user node ids in the reference-cell node order
    ///                    of ElementType; read and copied
    /// \return the added cell, valid until the next add_cell
    template <typename ElementType, typename IntegrationStrategy>
    auto& add_cell(IntegrationStrategy&& integrator, std::size_t tag, PetscInt node_ids[])
    {
        require_whole("add_cell");
        cells_.emplace_back(
            mesh::Cell<dim>(ElementType(tag, std::span<PetscInt>(node_ids, ElementType::num_nodes)),
                            std::forward<IntegrationStrategy>(integrator)));
        num_gauss_points_ += cells_.back().num_points();
        is_built_ = false;
        face_sides_.clear();

        return cells_.back();
    }

    /// Adds a cell whose input node order differs from the reference-cell order of ElementType.
    ///
    /// Node i of node_ids sits on reference-cell node local_ordering[i], which lets a reader pass
    /// the node order of its file format. The cell keeps its nodes in the reference order: its
    /// local node local_ordering[i] is node_ids[i].
    ///
    /// \tparam ElementType          concrete cell type
    /// \tparam IntegrationStrategy  quadrature rule type, a model of gauss::Rule
    /// \param integrator      quadrature rule of the cell, forwarded into it
    /// \param tag             id of the cell
    /// \param node_ids        ElementType::num_nodes user node ids; read and copied
    /// \param local_ordering  ElementType::num_nodes reference-cell node indices, a permutation
    ///                        of 0 … num_nodes − 1; only read
    /// \return the added cell, valid until the next add_cell
    /// \throws fall_n::Error of kind usage when local_ordering is not a permutation
    template <typename ElementType, typename IntegrationStrategy>
    auto& add_cell(IntegrationStrategy&& integrator,
                   std::size_t tag,
                   PetscInt node_ids[],
                   PetscInt local_ordering[])
    {
        constexpr std::size_t num_nodes = ElementType::num_nodes;
        std::array<PetscInt, num_nodes> ordered{};
        std::array<bool, num_nodes> is_set{};
        for (std::size_t i = 0; i < num_nodes; ++i) {
            const auto place = static_cast<std::size_t>(local_ordering[i]); // negative: too large
            if (place >= num_nodes || is_set[place]) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::Domain::add_cell: the node ordering of cell {} is "
                                        "not a permutation of 0 to {}",
                                        tag, num_nodes - 1)};
            }
            is_set[place] = true;
            ordered[place] = node_ids[i];
        }
        return add_cell<ElementType>(std::forward<IntegrationStrategy>(integrator), tag,
                                     ordered.data());
    }

    /// Adds a geometric node with a user id and dim coordinates.
    ///
    /// \param tag     user id of the node; the cells refer to it in their node ids
    /// \param coords  dim coordinates in the global Cartesian frame [L]
    /// \pre no other vertex has this id (not checked)
    /// \pre no cell is bound yet (not checked): growing the vertex storage leaves bound cells
    ///      with dangling pointers
    void add_node(std::size_t tag, std::floating_point auto... coords)
        requires(sizeof...(coords) == dim)
    {
        require_whole("add_node");
        vertices_.emplace_back(geom::Vertex<dim>(tag, coords...));
        index_vertex(vertices_.size() - 1);
        is_built_ = false;
    };

    /// Reserves room for ⌊n · margin⌋ vertices, only while the domain has no vertex.
    ///
    /// It changes no result. With enough room the vertex storage does not reallocate while the
    /// nodes are added; a margin above 1 leaves room for nodes added beyond the estimate n.
    ///
    /// \param n       expected number of nodes [-]
    /// \param margin  factor on n [-], 1.20 by default
    void reserve_nodes(std::size_t n, double margin = 1.20)
    {
        if (vertices_.empty()) {
            vertices_.reserve(static_cast<std::size_t>(n * margin));
        }
    }

    /// Empty domain on PETSC_COMM_SELF, whole on the rank that makes it; the plex has no DM yet.
    Domain() = default;
    /// Empty domain on a communicator, such as PETSC_COMM_WORLD to share the mesh among the ranks
    /// of the program.
    ///
    /// \param comm  communicator of the domain, its models and their analyses; it must outlive them
    explicit Domain(MPI_Comm comm) : plex{comm} {}
    /// Destroys the cells and vertices, and the DM through `plex`.
    ~Domain() = default;

    /// Moves vertices, cells, face groups and the DM. A std::vector move keeps its buffer, so
    /// the pointers the cells hold to vertices stay valid.
    Domain(Domain&& other) = default;
    /// Move assignment, with the same guarantees as the move constructor.
    Domain& operator=(Domain&& other) = default;

    /// Not copyable: the plex owns a DM handle, and the cells point into this domain's storage.
    Domain(const Domain& other) = delete;
    /// Not copyable.
    Domain& operator=(const Domain& other) = delete;
};

} // namespace fall_n
