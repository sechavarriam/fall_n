#ifndef FN_DOMAIN
#define FN_DOMAIN

#include <cstddef>
#include <functional>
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

#ifdef _OPENMP
#include <omp.h>
#endif

#include <fall_n/math/Embeddable.hh>
#include "../geometry/Vertex.hh"
#include "../mesh/Mesh.hh"

#include "../elements/Node.hh"

#include "../elements/element_geometry/ElementGeometry.hh"

namespace fall_n {

template <std::size_t dim> requires fall_n::math::Embeddable<dim>
class Domain
{ // Spatial domain = geometry/topology owner with analysis-node cache.
  //
  // Canonical ownership is moving toward Vertex<dim>, not Node<dim>.
  // The Node container below is kept as a transitional analysis cache so that
  // Model, ElementGeometry, and existing element kernels continue to work
  // while the rest of the codebase is migrated.

    std::vector<geom::Vertex<dim>> vertices_;
    std::vector<Node<dim>>            nodes_cache_;
    std::vector<mesh::Cell<dim>> elements_;

    // ── Boundary (surface) element storage ──────────────────────────────
    //  Keyed by physical group name (e.g., "Fixed", "Load").
    //  Each entry holds a vector of surface ElementGeometry objects
    //  whose geometry is bound to the same Vertex<dim> objects as the
    //  volume mesh and whose Node<dim> binding is optional.
    std::map<std::string, std::vector<mesh::Cell<dim>>> boundary_elements_;

    // ── O(1) lookup tables: direct-address tables (id → pointer) ───────
    //  vertices_ is the canonical geometric storage.
    //  nodes_cache_ is the analysis-level materialization derived from it.
    std::vector<geom::Vertex<dim>*> vertex_by_id_;
    bool vertex_index_built_ = false;

    std::vector<Node<dim>*> node_by_id_;
    bool node_cache_valid_ = false;
    bool node_index_built_ = false;

    std::map<std::string, PetscInt, std::less<>> physical_group_ids_;
    mutable std::optional<std::size_t>        num_integration_points_;

    enum class Stratum : PetscInt {
        vertex = 0,
        cell   = 1
    };

public:

    mesh::Plex mesh;

    // Names of the DMLabels that assemble_sieve() writes on the plex points.
    static constexpr std::string_view stratum_label{"fall_n.point_role"};
    static constexpr std::string_view dim_label{"fall_n.topological_dim"};
    static constexpr std::string_view group_label{"fall_n.physical_group_id"};

    inline std::size_t num_nodes()    const { return vertices_.size(); };
    inline std::size_t num_cells() const { return elements_.size(); };
    inline std::size_t plex_dim() const {
        std::size_t max_dim = 0;
        for (const auto& cell : elements_) {
            max_dim = std::max(max_dim, cell.tdim());
        }
        return max_dim;
    }

    std::optional<PetscInt> group_id(std::string_view group) const {
        if (auto it = physical_group_ids_.find(group); it != physical_group_ids_.end()) {
            return it->second;
        }
        return std::nullopt;
    }
    
    std::size_t num_integration_points() const {
        if (!num_integration_points_.has_value()){
            std::size_t n = 0;
            for (const auto &e : elements_){
                n += e.num_points();
            }
            num_integration_points_ = n;
        }
        return num_integration_points_.value();
    };

private:
    static Node<dim> make_node_from_vertex(const geom::Vertex<dim>& vertex) {
        return Node<dim>(vertex.id(), vertex.coord());
    }

    void invalidate_vertex_index() noexcept {
        vertex_by_id_.clear();
        vertex_index_built_ = false;
    }

    void invalidate_node_cache() noexcept {
        nodes_cache_.clear();
        node_by_id_.clear();
        node_cache_valid_ = false;
        node_index_built_ = false;
        num_integration_points_.reset();
    }

    void rebuild_physical_group_ids() {
        physical_group_ids_.clear();
        PetscInt next_id = 1;
        for (const auto& cell : elements_) {
            if (!cell.has_group()) continue;
            const auto& group = cell.group();
            if (!physical_group_ids_.contains(group)) {
                physical_group_ids_.emplace(group, next_id++);
            }
        }
    }

    void label_mesh_points() {
        rebuild_physical_group_ids();

        for (const auto& cell : elements_) {
            const auto sieve_id = cell.plex_id();
            mesh.set_label(stratum_label, sieve_id,
                                 static_cast<PetscInt>(Stratum::cell));
            mesh.set_label(dim_label, sieve_id,
                                 static_cast<PetscInt>(cell.tdim()));

            if (cell.has_group()) {
                if (const auto group_id = physical_group_ids_.find(cell.group());
                    group_id != physical_group_ids_.end()) {
                    mesh.set_label(group_label, sieve_id, group_id->second);
                }
            }
        }

        for (const auto& node : nodes_cache_) {
            const auto sieve_id = node.sieve_id.value();
            mesh.set_label(stratum_label, sieve_id,
                                 static_cast<PetscInt>(Stratum::vertex));
            mesh.set_label(dim_label, sieve_id, 0);
        }
    }

    void ensure_node_cache() {
        if (node_cache_valid_) return;

        nodes_cache_.clear();
        nodes_cache_.reserve(vertices_.size());
        for (const auto& vertex : vertices_) {
            nodes_cache_.emplace_back(make_node_from_vertex(vertex));
        }

        node_cache_valid_ = true;
        node_index_built_ = false;
    }

public:

    // ── Build the O(1) vertex index ──────────────────────────────────
    void build_vertex_index() {
        if (vertices_.empty()) return;
        std::size_t max_id = 0;
        for (const auto& v : vertices_) max_id = std::max(max_id, v.id());
        vertex_by_id_.assign(max_id + 1, nullptr);
        for (auto& v : vertices_) vertex_by_id_[v.id()] = &v;
        vertex_index_built_ = true;
    }

    // ── Build the O(1) node index ────────────────────────────────────
    void build_node_index() {
        ensure_node_cache();
        if (nodes_cache_.empty()) return;
        std::size_t max_id = 0;
        for (const auto& n : nodes_cache_) max_id = std::max(max_id, n.id());
        node_by_id_.assign(max_id + 1, nullptr);
        for (auto& n : nodes_cache_) node_by_id_[n.id()] = &n;
        node_index_built_ = true;
    }

    // ── Vertex accessors: O(1) via direct-address table ──────────────
    geom::Vertex<dim>* vertex_p(std::size_t id) {
        if (!vertex_index_built_) build_vertex_index();
        return vertex_by_id_[id];
    }
    const geom::Vertex<dim>* vertex_p(std::size_t id) const {
        auto* self = const_cast<Domain*>(this);
        if (!self->vertex_index_built_) self->build_vertex_index();
        return self->vertex_by_id_[id];
    }

    geom::Vertex<dim>& vertex(std::size_t id) {
        return *vertex_p(id);
    }
    const geom::Vertex<dim>& vertex(std::size_t id) const {
        return *vertex_p(id);
    }

    // ── Node accessors: O(1) via direct-address table ────────────────
    Node<dim>* node_p(std::size_t id) {
        if (!node_index_built_) build_node_index();
        return node_by_id_[id];
    }
    const Node<dim>* node_p(std::size_t id) const {
        auto* self = const_cast<Domain*>(this);
        if (!self->node_index_built_) self->build_node_index();
        return self->node_by_id_[id];
    }

    Node<dim>& node(std::size_t id) {
        if (!node_index_built_) build_node_index();
        return *node_by_id_[id];
    }
    const Node<dim>& node(std::size_t id) const {
        return *node_p(id);
    }

    std::span<geom::Vertex<dim>>                vertices()       { return std::span<geom::Vertex<dim>>(vertices_); }
    std::span<const geom::Vertex<dim>>          vertices() const { return std::span<const geom::Vertex<dim>>(vertices_); }

    std::span<Node<dim>>                    nodes() {
        ensure_node_cache();
        return std::span<Node<dim>>(nodes_cache_);
    }
    std::span<const Node<dim>>              nodes() const {
        auto* self = const_cast<Domain*>(this);
        self->ensure_node_cache();
        return std::span<const Node<dim>>(self->nodes_cache_);
    }
    std::span<mesh::Cell<dim>>         cells()       { return std::span<mesh::Cell<dim>>(elements_); };
    std::span<const mesh::Cell<dim>>   cells() const { return std::span<const mesh::Cell<dim>>(elements_); };
    mesh::Cell<dim>&           cell(std::size_t i) { return elements_[i]; };
    const mesh::Cell<dim>&     cell(std::size_t i) const { return elements_[i]; };
    [[nodiscard]] bool is_built() const noexcept { return node_cache_valid_; }

    void sort_vertices() {
        std::sort(vertices_.begin(), vertices_.end(),
                  [](const geom::Vertex<dim>& a, const geom::Vertex<dim>& b) {
                      return a.id() < b.id();
                  });
        invalidate_vertex_index();
        invalidate_node_cache();
    }

    // ── Boundary access ─────────────────────────────────────────────────
    bool has_faces(const std::string& name) const {
        return boundary_elements_.count(name) > 0;
    }

    std::span<mesh::Cell<dim>> faces(const std::string& name) {
        auto it = boundary_elements_.find(name);
        if (it == boundary_elements_.end()) return {};
        return std::span<mesh::Cell<dim>>(it->second);
    }

    std::vector<std::string> face_groups() const {
        std::vector<std::string> names;
        for (const auto& [name, _] : boundary_elements_) names.push_back(name);
        return names;
    }

    template <typename ElementType, typename IntegrationStrategy>
    auto& make_boundary_element(const std::string& group_name,
                                IntegrationStrategy&& integrator,
                                std::size_t tag, PetscInt node_ids[]) {
        auto& vec = boundary_elements_[group_name];
        vec.emplace_back(
            mesh::Cell<dim>(
                ElementType(
                    tag,
                    std::span<PetscInt>(node_ids, ElementType::num_nodes)),
                std::forward<IntegrationStrategy>(integrator)));
        return vec.back();
    }

    // ── Create boundary elements from a coordinate plane ────────────────
    //
    //  Finds all volume element faces whose nodes all lie on the plane
    //  x_d = val (within tolerance).  Creates surface ElementGeometry
    //  objects by querying each element's subentity topology (generic —
    //  no hard-coded face tables).
    //
    //  This is useful when the mesh doesn't define boundary physical groups
    //  for all surfaces of interest.
    //
    //  This operation is geometry-first: it can run before the analysis-node
    //  cache exists.  If nodes are already materialized they are rebound too.
    //
    void create_boundary_from_plane(const std::string& group_name,
                                    int d, double val,
                                    double tol = 1.0e-6)
    {
        create_boundary_from_plane(
            group_name, d, val, tol, 0, elements_.size());
    }

    void create_boundary_from_plane(const std::string& group_name,
                                    int d, double val,
                                    double tol,
                                    std::size_t element_begin,
                                    std::size_t element_end)
    {
        // 1. Collect IDs of nodes on the plane — O(1) lookup via unordered_set
        std::unordered_set<PetscInt> plane_node_ids;
        plane_node_ids.reserve(vertices_.size() / 4); // heuristic
        for (const auto& vertex : vertices_) {
            if (std::abs(vertex.coord(d) - val) < tol) {
                plane_node_ids.insert(static_cast<PetscInt>(vertex.id()));
            }
        }
        if (plane_node_ids.empty()) return;
        // The face geometry binds its vertices below through the id index.
        if (!vertex_index_built_) build_vertex_index();

        // 2. For each volume element, check each face via generic subentity topology
        std::size_t surf_tag = 900000;
        const auto safe_begin = std::min(element_begin, elements_.size());
        const auto safe_end = std::min(element_end, elements_.size());

        for (std::size_t e = safe_begin; e < safe_end; ++e) {
            auto& elem = elements_[e];
            const auto nf = elem.num_faces();

            for (std::size_t f = 0; f < nf; ++f) {
                auto local_indices = elem.face_nodes(f);
                const auto fn = local_indices.size();

                // Check if ALL face nodes lie on the plane
                bool all_on_plane = true;
                for (std::size_t k = 0; k < fn; ++k) {
                    PetscInt nid = elem.node(local_indices[k]);
                    if (plane_node_ids.find(nid) == plane_node_ids.end()) {
                        all_on_plane = false;
                        break;
                    }
                }

                if (all_on_plane) {
                    // Collect global node IDs for the face
                    std::vector<PetscInt> face_node_ids(fn);
                    for (std::size_t k = 0; k < fn; ++k) {
                        face_node_ids[k] = elem.node(local_indices[k]);
                    }

                    // Create the surface element via the generic factory
                    auto& vec = boundary_elements_[group_name];
                    vec.push_back(elem.make_face(
                        f, surf_tag++,
                        std::span<PetscInt>(face_node_ids.data(), fn)));

                    // Bind geometry immediately; node/DoF binding remains optional.
                    auto& new_elem = vec.back();
                    for (std::size_t i = 0; i < fn; ++i) {
                        new_elem.bind_point(i, vertex_by_id_[new_elem.node(i)]);
                        if (node_cache_valid_) {
                            if (!node_index_built_) build_node_index();
                            new_elem.bind_node(i, node_by_id_[new_elem.node(i)]);
                        }
                    }
                }
            }
        }
    }

    // ===========================================================================================================

    void setup_integration_points(){
        bind_points();
        const auto ne = elements_.size();

        // 1. Pre-compute per-element offsets via prefix sum (serial — O(n) integers)
        std::vector<std::size_t> offsets(ne);
        std::size_t total = 0;
        for (std::size_t i = 0; i < ne; ++i) {
            offsets[i] = total;
            total += elements_[i].num_points();
        }

        // 2. Initialize integration points in parallel (each element is independent)
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (std::size_t i = 0; i < ne; ++i) {
            elements_[i].setup_integration_points(offsets[i]);
        }
    }

    // Apply `bind` to every (element, local-node index) over the volume
    // elements (parallelized — each element binding is independent) and the
    // boundary groups.  link_geometry_to_elements / link_nodes_to_elements
    // differ only in the lookup table and the bind target, passed as a callable.
    template <class Bind>
    void bind_all(Bind bind) {
        const auto ne = elements_.size();
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (std::size_t e = 0; e < ne; ++e) {
            for (std::size_t i = 0; i < elements_[e].num_nodes(); ++i) {
                bind(elements_[e], i);
            }
        }

        for (auto& [name, surf_elems] : boundary_elements_) {
            for (auto& elem : surf_elems) {
                for (std::size_t i = 0; i < elem.num_nodes(); ++i) {
                    bind(elem, i);
                }
            }
        }
    }

    // Bind the purely geometric view first so mapping/Jacobians do not depend
    // on the analysis-node cache.
    void bind_points() {
        if (!vertex_index_built_) build_vertex_index();
        bind_all([this](auto& el, std::size_t i) {
            el.bind_point(i, vertex_by_id_[el.node(i)]);
        });
    }

    void bind_nodes() {
        if (!node_index_built_) build_node_index();
        bind_all([this](auto& el, std::size_t i) {
            el.bind_node(i, node_by_id_[el.node(i)]);
        });
    }

    void build() {
        ensure_node_cache();
        bind_points();
        bind_nodes();
        setup_integration_points();

        // Non-interpolated DMPlex by design for now: cells connect directly to
        // vertices. Mixed cell families are distinguished by labels rather
        // than by inserting explicit edges/faces into the DAG.
        mesh.set_dim(static_cast<PetscInt>(plex_dim()));
        mesh.set_chart(PetscInt(num_nodes() + num_cells())); // Number of DAG points = nodes + edges + faces + cells
        
        PetscInt sieve_point_idx = 0;

        for (auto &e : elements_){
            e.set_plex_id(sieve_point_idx);
            mesh.set_cone_size(sieve_point_idx, e.num_nodes());
            ++sieve_point_idx;
        }

        for (auto &n : nodes_cache_){  // Para esto se requiere haber linkeado los nodos a los elementos primero.
            n.set_plex_id(sieve_point_idx);
            ++sieve_point_idx;
        }

        mesh.set_up();

        // Set the sieve cone of each cell; vertices cover no lower entity.
        // One buffer serves every cell and grows to the largest node count.
        std::vector<PetscInt> cone;
        for (auto &e : elements_){
            const auto nn = e.num_nodes();
            cone.resize(nn);
            for (std::size_t i = 0; i < nn; ++i){
                cone[i] = node_by_id_[e.node(i)]->sieve_id.value();
            }
            mesh.set_sieve_cone(e.plex_id(), cone.data());
        }
        mesh.symmetrize();
        label_mesh_points();
    }

    template <typename ElementType, typename IntegrationStrategy>
    auto& make_element(IntegrationStrategy &&integrator, std::size_t tag, PetscInt node_ids[]){
        elements_.emplace_back(
            mesh::Cell<dim>(
                ElementType( // Forward this?
                    tag,
                    std::span<PetscInt>(node_ids, ElementType::num_nodes)),
                std::forward<IntegrationStrategy>(integrator)));
        num_integration_points_.reset();

        return elements_.back(); 
    }

    template <typename ElementType, typename IntegrationStrategy>
    auto& make_element(IntegrationStrategy &&integrator, std::size_t tag, PetscInt node_ids[], PetscInt local_ordering[]){
        elements_.emplace_back(
            mesh::Cell<dim>(
                ElementType( // Forward this?
                    tag,
                    std::span<PetscInt>(node_ids      , ElementType::num_nodes),
                    std::span<PetscInt>(local_ordering, ElementType::num_nodes)),
                std::forward<IntegrationStrategy>(integrator)));
        num_integration_points_.reset();
        return elements_.back();
    }
    

    void add_node(std::size_t tag, std::floating_point auto... coords)
    requires (sizeof...(coords) == dim) {
        vertices_.emplace_back(geom::Vertex<dim>(tag, coords...));
        invalidate_vertex_index();
        invalidate_node_cache();
    };

    // Reserve capacity before any node insertion (avoids repeated reallocation).
    void preallocate_node_capacity(std::size_t n, double margin = 1.20) {
        if (vertices_.empty()) {
            vertices_.reserve(static_cast<std::size_t>(n * margin));
        }
    }

    // Constructors
    Domain() = default;
    ~Domain() = default;

    // Move (transfers DM ownership via Mesh move ctor)
    Domain(Domain &&other) = default;
    Domain &operator=(Domain &&other) = default;

    // Copy is deleted because the Mesh member owns a DM handle.
    Domain(const Domain &other) = delete;
    Domain &operator=(const Domain &other) = delete;
};

}  // namespace fall_n

#endif
