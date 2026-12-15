#ifndef FN_ELEMENT_H
#define FN_ELEMENT_H

/// \file
/// Type-erased mesh cell mesh::Cell<dim>: a reference cell mapped into the physical space
/// through its nodes, with its quadrature rule, integration points, plex id and group.
/// detail::Interface is its virtual interface and detail::Holder wraps one bound cell
/// (mesh::Lagrange, mesh::Serendipity or mesh::Simplex) with one gauss::Rule
/// [Cleeland1997_ExternalPolymorphism], [Iglberger2023_DesignPrinciplesCpp]. The map is
/// isoparametric [Hughes2000_FEMlinearStaticDynamic, §3]; plex ids refer to [PETSc].

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <cstddef>
#include <concepts>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../Node.hh"

#include "../../geometry/IntegrationPoint.hh"
#include "../../geometry/Point.hh"
#include <fall_n/gauss/Rule.hh>

// The bound-cell families that Holder wraps.
#include "LagrangeElement.hh"
#include "SerendipityElement.hh"
#include "SimplexElement.hh"

namespace fall_n::mesh {

namespace detail { // Implementation details of mesh::Cell.

    /// Virtual interface of a bound cell with its quadrature rule, the hidden side of Cell.
    ///
    /// Holder implements it for each pair (bound cell type, rule type), and Cell<dim> forwards
    /// every geometric query to it [Cleeland1997_ExternalPolymorphism]. The physical dimension
    /// dim is a template parameter. The topological dimension is a runtime value, so cells of
    /// different topological dimension share one interface. Its member names differ from
    /// those of Cell, which forwards as follows:
    ///
    ///     Cell member         Interface member              value
    ///     tdim                topological_dimension         topological dimension
    ///     node_point          point_p                       position x_a of node a
    ///     num_points          num_integration_points        number n_q of integration points
    ///     position            map_local_point               x(ξ)
    ///     jacobian            evaluate_jacobian             J(ξ) = ∂x/∂ξ
    ///     measure_density     differential_measure          J_e(ξ)
    ///     shape               H                             N_a(ξ)
    ///     shape_derivative    dH_dx                         ∂N_a/∂ξ_j (natural, not physical)
    ///     xi                  reference_integration_point   ξ_g
    ///     num_face_nodes      face_num_nodes                number of nodes on face f
    ///     face_nodes          face_node_indices             local node indices of face f
    ///     make_face           make_face_geometry            cell of face f
    ///
    /// The members num_nodes, id, node, node_p, bind_point, bind_node, weight and num_faces
    /// have the same name on both sides.
    ///
    /// \tparam dim  dimension of the physical space, 1..3
    template <std::size_t dim>
    class Interface
    {
    public:
    /// View of the natural coordinates ξ ∈ Ω̂ of one point, tdim entries [-].
    using xi_type  = std::span<const double>;
    /// Physical position x of one point, dim coordinates [L].
    using x_type    = std::array<double, dim>;
    /// Jacobian matrix J = ∂x/∂ξ, dim rows and tdim columns [L]. The column count is dynamic
    /// with capacity dim, so the matrix lives inside the object and needs no heap memory.
    using jacobian_type  = Eigen::Matrix<double, dim, Eigen::Dynamic, Eigen::ColMajor, dim, dim>;

        /// Destroys the held cell and rule. The bound nodes are not destroyed.
        virtual ~Interface() = default;

        /// Copy of the held cell and rule behind a new Interface, for the copy operations of
        /// Cell. The copy keeps the non-owning node pointers, so it refers to the same nodes.
        ///
        /// \return an owning pointer, never null
        virtual std::unique_ptr<Interface<dim>> clone() const = 0;

    public:

        /// Topological dimension tdim of the cell, 1 ≤ tdim ≤ dim (Cell::tdim).
        constexpr virtual std::size_t topological_dimension() const = 0;

        /// Number of nodes of the cell (Cell::num_nodes).
        constexpr virtual std::size_t num_nodes() const = 0;
        /// Identifier of the cell given at construction (Cell::id).
        constexpr virtual std::size_t id() const = 0;

        /// Node id of local node i (Cell::node).
        constexpr virtual PetscInt node(std::size_t i) const = 0;
        /// Position x_i of local node i (Cell::node_point).
        constexpr virtual const geom::Point<dim>& point_p(std::size_t i) const = 0;
        /// Analysis node bound to local node i (Cell::node_p).
        constexpr virtual Node<dim>& node_p(std::size_t i) const = 0;
 
        /// Binds the position of local node i to a non-owning point (Cell::bind_point).
        constexpr virtual void bind_point(std::size_t i, const geom::Point<dim>* point) = 0;
        /// Binds local node i to a non-owning analysis node (Cell::bind_node).
        constexpr virtual void bind_node(std::size_t i, Node<dim> *node) = 0;

        /// Number n_q of integration points of the rule (Cell::num_points).
        constexpr virtual std::size_t num_integration_points() const = 0;

        /// Physical position x(ξ) of the natural point ξ (Cell::position). The parameter x
        /// holds ξ.
        constexpr virtual x_type map_local_point(xi_type x) const = 0;

        /// Jacobian matrix J(ξ) = ∂x/∂ξ, dim × tdim (Cell::jacobian).
        virtual jacobian_type evaluate_jacobian(xi_type X) const = 0;

        /// Measure density J_e(ξ) of the cell with respect to the reference measure
        /// (Cell::measure_density). The case depends on tdim and dim:
        ///
        ///     tdim == dim         |det J|          volume (3D), area (2D) or length (1D) density
        ///     tdim == 1           ‖J₁‖             length density, J₁ = ∂x/∂ξ₁
        ///     tdim == 2, dim == 3 ‖J₁ × J₂‖        area density
        ///     otherwise           √det(JᵀJ)        general formula, not reached for dim ≤ 3
        ///
        /// Holder selects the case at compile time.
        virtual double differential_measure(xi_type X) const = 0;

        /// Shape function N_i(ξ) of local node i (Cell::shape).
        constexpr virtual double H    (std::size_t i,                xi_type X) const = 0;
        /// Derivative ∂N_i/∂ξ_j along natural axis j (Cell::shape_derivative). The x in the
        /// name does not denote the physical coordinate: the derivative is with respect to ξ_j.
        constexpr virtual double dH_dx(std::size_t i, std::size_t j, xi_type X) const = 0;

        /// Natural coordinates ξ_g of integration point g = i (Cell::xi).
        constexpr virtual xi_type reference_integration_point(std::size_t i) const = 0;
        /// Reference weight w_g of integration point g = i (Cell::weight).
        constexpr virtual double weight(std::size_t i) const = 0;

        // Faces (codim-1 subentities).

        /// Number of faces of the reference cell (Cell::num_faces).
        virtual std::size_t              num_faces()                        const = 0;
        /// Number of nodes on face f (Cell::num_face_nodes).
        virtual std::size_t              face_num_nodes(std::size_t f)      const = 0;
        /// Local node indices of face f (Cell::face_nodes).
        virtual std::vector<std::size_t> face_node_indices(std::size_t f)   const = 0;

        /// Cell of face f, with the same dim and topological dimension tdim − 1
        /// (Cell::make_face).
        ///
        /// \param f                     face index, f < num_faces() (not checked)
        /// \param tag                   identifier of the face cell
        /// \param face_global_node_ids  node ids of the face nodes in the order of
        ///                              face_node_indices(f). Global means mesh-wide node ids,
        ///                              the values of node(i); they are not local indices and
        ///                              not PETSc indices.
        /// \return an owning pointer, or null when tdim == 1 (the faces are points)
        virtual std::unique_ptr<Interface<dim>>
        make_face_geometry(std::size_t f, std::size_t tag,
                           std::span<PetscInt> face_global_node_ids) const = 0;

    };
             
    /// Model of Interface that owns one bound cell and one quadrature rule.
    ///
    /// It implements the virtual operations of Interface by forwarding to the bound cell
    /// (nodes, map, shape functions) and to the rule (ξ_g, w_g). Neither type derives from a
    /// common base: this is the external polymorphism pattern
    /// [Cleeland1997_ExternalPolymorphism]. Faces come from the face tables of the reference
    /// cell ElementType::cell_type.
    ///
    /// \tparam ElementType          bound cell type: mesh::Lagrange, mesh::Serendipity or
    ///                              mesh::Simplex. No concept checks it. It must provide dim,
    ///                              num_nodes, id, node, node_point, node_p, bind_point,
    ///                              bind_node, position, jacobian, shape and shape_derivative,
    ///                              and may provide tdim and cell_type.
    /// \tparam IntegrationStrategy  quadrature rule; models gauss::Rule. Its reference cell
    ///                              must be that of ElementType (not checked): a rule on
    ///                              [−1, 1]^tdim for Lagrange and serendipity cells, a rule on
    ///                              the unit simplex for simplex cells.
    template <typename ElementType, fall_n::gauss::Rule IntegrationStrategy>
    class Holder : public Interface<ElementType::dim>
    {
        
        /// Topological dimension of ElementType: its tdim, or dim when it declares none.
        static constexpr auto topological_dim = []() constexpr {
            if constexpr (requires { ElementType::tdim; }) {
                return ElementType::tdim;
            } else {
                return ElementType::dim; // A cell type without tdim is full-dimensional.
            }
        }();

        /// View of the natural coordinates ξ as Interface passes them [-].
        using LocalCoordView = std::span<const double>;
        /// Natural coordinates ξ as the bound cell takes them, topological_dim entries [-].
        using NaturalArray   = std::array<double, topological_dim>;
        /// Physical position x, dim coordinates [L].
        using SpatialArray   = std::array<double, ElementType::dim>;

        /// Number n_q of integration points of the rule, IntegrationStrategy::num_points.
        static constexpr auto num_integration_points_ = IntegrationStrategy::num_points;
        
        /// The bound cell, owned by value. It holds non-owning pointers to its nodes.
        ElementType         element_   ;
        /// The quadrature rule on the reference cell, owned by value.
        IntegrationStrategy integrator_;

        /// Copies the first topological_dim entries of the view X into a fixed-size array.
        ///
        /// \param X  natural coordinates ξ [-], at least topological_dim entries (not checked)
        constexpr NaturalArray to_natural(LocalCoordView X) const noexcept {
            NaturalArray xi_p{};
            for (std::size_t k = 0; k < topological_dim; ++k) xi_p[k] = X[k];
            return xi_p;
        }
    
     public:

        /// Dimension of the physical space, ElementType::dim.
        static constexpr auto dim = ElementType::dim;
        
        /// Holder of copies of element and integrator.
        explicit Holder(ElementType const &element, IntegrationStrategy const &integrator) :
            element_   (element   ),
            integrator_(integrator) {};

        /// Holder that takes element and integrator by move.
        explicit Holder(ElementType &&element, IntegrationStrategy &&integrator) : 
            element_(std::forward<ElementType>(element)),
            integrator_(std::forward<IntegrationStrategy>(integrator)) {};

        /// Copy of this holder, its cell and its rule, behind a new Interface.
        std::unique_ptr<Interface<dim>> clone() const override{
            return std::make_unique<Holder<ElementType, IntegrationStrategy>>(*this);
        };

    public: // Overrides of the virtual operations of Interface.

        /// Returns topological_dim.
        constexpr std::size_t topological_dimension() const override { return topological_dim; };

        /// Returns ElementType::num_nodes.
        constexpr std::size_t num_nodes()           const override { return ElementType::num_nodes; };
        /// Returns the identifier of the bound cell.
        constexpr std::size_t id()                  const override { return element_.id(); };
        /// Returns the node id of local node i. The value is an id, the key of the node in the
        /// domain, and not a Node object (node_p returns the Node).
        constexpr PetscInt    node  (std::size_t i) const override { return element_.node(i)  ;};
        /// Returns the position of local node i, element_.node_point(i).
        constexpr const geom::Point<dim>& point_p(std::size_t i) const override { return element_.node_point(i); };
        /// Returns the analysis node bound to local node i.
        constexpr Node<dim>&  node_p(std::size_t i) const override { return element_.node_p(i);};

        /// Forwards to element_.bind_point.
        constexpr void bind_point(std::size_t i, const geom::Point<dim>* point) override { element_.bind_point(i, point); };
        /// Forwards to element_.bind_node.
        constexpr void bind_node(std::size_t i, Node<dim> *node) override { element_.bind_node(i, node); };
        
        /// Returns num_integration_points_.
        constexpr std::size_t num_integration_points() const override { return num_integration_points_; };

        /// Returns x(ξ) = element_.position(ξ). The parameter x holds ξ.
        constexpr SpatialArray map_local_point(LocalCoordView x) const override {
            return element_.position(to_natural(x));
        };

        /// Jacobian type of Interface, dim rows and up to dim columns.
        using JacobianMatrix = typename Interface<dim>::jacobian_type;

        /// Returns J(ξ) = element_.jacobian(ξ), dim × topological_dim.
        JacobianMatrix evaluate_jacobian(LocalCoordView X) const override {
            return element_.jacobian(to_natural(X));
        };

        /// Returns the measure density J_e(ξ) ≥ 0 by the case table of Interface.
        double differential_measure(LocalCoordView X) const override {
            auto J = element_.jacobian(to_natural(X)); // Fixed size, dim × topological_dim.

            if constexpr (topological_dim == dim) {
                return std::abs(J.determinant());
            } else if constexpr (topological_dim == 1) {
                return J.col(0).norm();           // length density ‖∂x/∂ξ₁‖
            } else if constexpr (topological_dim == 2 && dim == 3) {
                return J.col(0).cross(J.col(1)).norm(); // area density ‖J₁ × J₂‖
            } else { // General case √det(JᵀJ), not reached for dim ≤ 3.
                return std::sqrt((J.transpose() * J).determinant());
            }
        };

        /// Returns N_i(ξ) = element_.shape(i, ξ).
        constexpr double H(std::size_t i, LocalCoordView X) const override {
            return element_.shape(i, to_natural(X));
        };

        /// Returns ∂N_i/∂ξ_j = element_.shape_derivative(i, j, ξ), a natural derivative.
        constexpr double dH_dx(std::size_t i, std::size_t j, LocalCoordView X) const override {
            return element_.shape_derivative(i, j, to_natural(X));
        };

        /// Returns ξ_g = integrator_.xi(i), the view that the rule returns.
        constexpr LocalCoordView reference_integration_point(std::size_t i) const override {return integrator_.xi(i);};
        /// Returns w_g = integrator_.weight(i).
        constexpr double weight                    (std::size_t i) const override {return integrator_.weight(i);};

        // Face topology.
        //
        //  Simplex and serendipity cells give the nodes of each face through
        //  cell_type::num_face_nodes and cell_type::face_nodes. Lagrange cells give them
        //  through cell_type::faces_type, the codim-1 subentities of geom::LagrangeCell
        //  (geom::detail::Subentities): face f fixes reference axis f / 2 (integer division)
        //  at ξ = −1 when f is even and at ξ = +1 when f is odd, and its nodes run over the
        //  free axes with the first free axis fastest. The members of faces_type are
        //  consteval, so the runtime index f selects an entry of a table built at compile
        //  time. A cell type without cell_type has no faces.
        //

        /// Number of faces of the reference cell, cell_type::num_faces, or 0 without cell_type.
        std::size_t num_faces() const override {
            if constexpr (requires { typename ElementType::cell_type; ElementType::cell_type::num_faces; }) {
                // Every reference cell has topological dimension ≥ 1, so num_faces is defined.
                return ElementType::cell_type::num_faces;
            } else {
                return 0;
            }
        }

        /// Number of nodes on face f, or 0 without cell_type.
        ///
        /// \param f  face index, f < num_faces() (not checked)
        std::size_t face_num_nodes(std::size_t f) const override {
            if constexpr (SimplexFamily<ElementType> || SerendipityFamily<ElementType>) {
                return ElementType::cell_type::num_face_nodes(f);
            } else if constexpr (requires { typename ElementType::cell_type; }) {
                using Faces = typename ElementType::cell_type::faces_type;
                auto lookup = [&]<std::size_t... I>(std::index_sequence<I...>)
                    -> std::size_t
                {
                    static constexpr std::array<std::size_t, sizeof...(I)> table = {
                        Faces::num_nodes(I)...
                    };
                    return table[f];
                };
                return lookup(std::make_index_sequence<ElementType::cell_type::num_faces>{});
            } else {
                (void)f;
                return 0;
            }
        }

        /// Local node indices of face f, in the node order of the face cell of
        /// make_face_geometry(f, …); empty without cell_type.
        ///
        /// \param f  face index, f < num_faces() (not checked)
        std::vector<std::size_t> face_node_indices(std::size_t f) const override {
            if constexpr (SimplexFamily<ElementType> || SerendipityFamily<ElementType>) {
                const auto entry = ElementType::cell_type::face_nodes(f);
                return {entry.indices.begin(), entry.indices.begin() + entry.size};
            } else if constexpr (requires { typename ElementType::cell_type; }) {
                using Faces = typename ElementType::cell_type::faces_type;
                // Faces::node_indices is consteval, so it cannot take the runtime index f.
                // The lambda evaluates it for every face at compile time into a static table
                // and returns entry f.
                auto lookup = [&]<std::size_t... I>(std::index_sequence<I...>) 
                    -> std::vector<std::size_t>
                {
                    using FI = typename Faces::NodeIndices;
                    // Node lists of all faces, padded to a common capacity.
                    static constexpr std::array<FI, sizeof...(I)> table = {
                        Faces::node_indices(I)...
                    };
                    const auto& entry = table[f];
                    return {entry.indices.begin(), entry.indices.begin() + entry.size};
                };
                return lookup(std::make_index_sequence<ElementType::cell_type::num_faces>{});
            } else {
                (void)f;
                return {};
            }
        }

        /// Builds the cell of face f, with topological dimension tdim − 1.
        ///
        /// The face cell and its rule depend on the family, with p = ElementType::degree:
        ///
        ///     Simplex      Simplex<dim, tdim − 1, p> with gauss::SimplexRule<tdim − 1, p>
        ///     Serendipity  Serendipity<dim, tdim − 1, p> with gauss::Legendre<q, q> or
        ///                  gauss::Legendre<q>, q = p + 1 points per axis
        ///     Lagrange     Lagrange<dim, n_0, n_1> or Lagrange<dim, n_0>, where n_k are the node
        ///                  counts of the axes that stay free on face f, with gauss::Legendre of
        ///                  the same counts (one Gauss point per node and axis). A table holds
        ///                  one factory, make_face_factory, per face index.
        ///
        /// \param f                     face index, f < num_faces() (not checked). Simplex and
        ///                              serendipity faces all have the same type, so f only
        ///                              selects the factory of a Lagrange cell.
        /// \param tag                   identifier of the face cell
        /// \param face_global_node_ids  mesh-wide node ids of the face nodes, in the order of
        ///                              face_node_indices(f)
        /// \return an owning pointer, or null when tdim == 1 (the faces are points)
        std::unique_ptr<Interface<dim>> make_face_geometry(
            std::size_t f, std::size_t tag,
            std::span<PetscInt> face_global_node_ids) const override
        {
            if constexpr (SimplexFamily<ElementType>) {
                // Simplex cell.
                // All faces of a D-simplex are (D-1)-simplices of the same order.
                if constexpr (ElementType::tdim > 1) {
                    constexpr std::size_t face_top_dim = ElementType::tdim - 1;
                    constexpr std::size_t face_order   = ElementType::degree;
                    using FaceElem  = Simplex<dim, face_top_dim, face_order>;
                    using FaceInteg = fall_n::gauss::SimplexRule<face_top_dim, face_order>;
                    using FaceModel = Holder<FaceElem, FaceInteg>;
                    return std::make_unique<FaceModel>(
                        FaceElem(tag, face_global_node_ids),
                        FaceInteg{});
                } else {
                    // tdim == 1: the faces are points, and no cell is built.
                    (void)f; (void)tag; (void)face_global_node_ids;
                    return nullptr;
                }
            }
            else if constexpr (SerendipityFamily<ElementType>) {
                if constexpr (ElementType::tdim > 1) {
                    constexpr std::size_t face_top_dim = ElementType::tdim - 1;
                    constexpr std::size_t face_order   = ElementType::degree;
                    constexpr std::size_t q            = face_order + 1;
                    using FaceElem = Serendipity<dim, face_top_dim, face_order>;

                    if constexpr (face_top_dim == 2) {
                        using FaceInteg = fall_n::gauss::Legendre<q, q>;
                        using FaceModel = Holder<FaceElem, FaceInteg>;
                        return std::make_unique<FaceModel>(
                            FaceElem(tag, face_global_node_ids),
                            FaceInteg{});
                    } else if constexpr (face_top_dim == 1) {
                        using FaceInteg = fall_n::gauss::Legendre<q>;
                        using FaceModel = Holder<FaceElem, FaceInteg>;
                        return std::make_unique<FaceModel>(
                            FaceElem(tag, face_global_node_ids),
                            FaceInteg{});
                    } else {
                        (void)f; (void)tag; (void)face_global_node_ids;
                        return nullptr;
                    }
                } else {
                    (void)f; (void)tag; (void)face_global_node_ids;
                    return nullptr;
                }
            }
            else if constexpr (requires { typename ElementType::cell_type; }) {
                using RC = typename ElementType::cell_type;

                // Factory signature: builds the face cell from (tag, face node ids).
                using FactoryFn = std::unique_ptr<Interface<dim>>(*)(
                    std::size_t, std::span<PetscInt>);

                // Dispatch table: one factory per face index.
                auto table = [&]<std::size_t... I>(std::index_sequence<I...>)
                    -> std::array<FactoryFn, sizeof...(I)>
                {
                    return { &make_face_factory<I>... };
                }(std::make_index_sequence<RC::num_faces>{});

                return table[f](tag, face_global_node_ids);
            } else {
                (void)f; (void)tag; (void)face_global_node_ids;
                return nullptr;
            }
        }

    private:
        /// Builds the Lagrange cell of face FaceIdx, as a function that a table can point to.
        ///
        /// Faces::free_dims(FaceIdx) gives the node counts of the axes that stay free on the
        /// face. They become the template arguments of the face cell mesh::Lagrange and of its
        /// rule gauss::Legendre. Only tensor-product (Lagrange) cells use it.
        ///
        /// \tparam FaceIdx  face index, FaceIdx < cell_type::num_faces
        /// \param  tag       identifier of the face cell
        /// \param  node_ids  mesh-wide node ids of the face nodes, in the order of
        ///                   face_node_indices(FaceIdx)
        /// \return an owning pointer, or null for the faces of a line cell (points)
        template <std::size_t FaceIdx>
        static std::unique_ptr<Interface<dim>>
        make_face_factory(std::size_t tag, std::span<PetscInt> node_ids)
            requires (requires { typename ElementType::cell_type; } && !SimplexFamily<ElementType>)
        {
            using RC    = typename ElementType::cell_type;
            using Faces = typename RC::faces_type;
            constexpr auto sd = Faces::free_dims(FaceIdx);

            // Dispatch on the number of free axes of the face.
            if constexpr (sd.num_free == 2) {
                // Face of a volume cell: a surface cell.
                constexpr auto D0 = sd.free_dims[0];
                constexpr auto D1 = sd.free_dims[1];
                using FaceElem  = Lagrange<dim, D0, D1>;
                using FaceInteg = fall_n::gauss::Legendre<D0, D1>;
                using FaceModel = Holder<FaceElem, FaceInteg>;
                return std::make_unique<FaceModel>(
                    FaceElem(tag, node_ids),
                    FaceInteg{});
            } else if constexpr (sd.num_free == 1) {
                // Face of a surface cell: a line cell.
                constexpr auto D0 = sd.free_dims[0];
                using FaceElem  = Lagrange<dim, D0>;
                using FaceInteg = fall_n::gauss::Legendre<D0>;
                using FaceModel = Holder<FaceElem, FaceInteg>;
                return std::make_unique<FaceModel>(
                    FaceElem(tag, node_ids),
                    FaceInteg{});
            } else {
                // Face of a line cell: a point, and no cell is built.
                (void)tag; (void)node_ids;
                return nullptr;
            }
        }

    };
} // namespace detail

/// Mesh cell of a dim-dimensional physical space with its quadrature rule, type erased.
///
/// A mesh cell Ω_e = Φ_e(Ω̂) is a reference cell Ω̂ mapped into the physical affine space
/// through the positions x_a of its nodes by the isoparametric map
/// [Hughes2000_FEMlinearStaticDynamic, §3], [Bathe2014, §5]
///
///     x = Φ_e(ξ) = Σ_a N_a(ξ) x_a,    J(ξ) = ∂x/∂ξ,    dV = J_e(ξ) dV̂.
///
/// Cell stores any bound cell (mesh::Lagrange, mesh::Serendipity or mesh::Simplex) together
/// with a quadrature rule Q_e = {(ξ_g, w_g)} behind detail::Interface, so cells of different
/// shape, degree and topological dimension share one type [Iglberger2023_DesignPrinciplesCpp].
/// Boundary faces are also Cells, of topological dimension tdim − 1 (see make_face). Besides
/// the geometry, a Cell holds the integration points that setup_integration_points fills, the
/// DMPlex point of the cell (plex_id) and the name of its physical group (group).
///
/// Vocabulary of the members. A node is a geometric node of the cell with local index
/// a = 0, …, num_nodes() − 1: node(a) is its node id and node_point(a) its position. A point
/// without qualifier is an integration point g = 0, …, num_points() − 1: xi(g) gives ξ_g and
/// weight(g) gives w_g. A plex id numbers a topological entity of the DMPlex, not a geometric
/// point. Parameters named x or X that take natural coordinates hold ξ.
///
/// Copies are deep for the bound cell and the rule and shallow for the nodes: the cell holds
/// non-owning pointers to its node positions and nodes, which must outlive it and stay at the
/// same address. A moved-from Cell holds no implementation. It may only be assigned, copied or
/// destroyed, and every other member dereferences a null pointer (not checked).
///
/// \tparam dim  dimension of the physical space, 1..3
template<std::size_t dim>
class Cell
{
    /// View of natural coordinates ξ, tdim entries [-].
    using LocalCoordView = std::span<const double>;
    /// Physical position x, dim coordinates [L].
    using SpatialArray = std::array<double, dim>;

    /// Data of the cell that the bound cell and rule do not hold.
    struct Metadata {
        /// Integration points of the cell, one per point of the rule in rule order; empty
        /// until allocate_points.
        std::vector<geom::IntegrationPoint<dim>> integration_points{};
        /// DMPlex point number of this cell, the value of plex_id(); empty until set_plex_id.
        std::optional<PetscInt>            sieve_id{};
        /// Name of the physical group of this cell, the value of group(); empty when the cell
        /// belongs to no group.
        std::string                        physical_group{};
    };

    /// Bound cell and rule behind the virtual interface, owned. Null only in a moved-from Cell.
    std::unique_ptr<detail::Interface<dim>> pimpl_;
    /// Integration points, plex id and group of the cell.
    Metadata                                            metadata_{};

    /// Copy of the implementation of other, or null when other is moved-from.
    static auto clone_pimpl(const Cell& other)
        -> std::unique_ptr<detail::Interface<dim>>
    {
        if (!other.pimpl_) {
            return nullptr;
        }
        return other.pimpl_->clone();
    }

public:

    /// Binds the position of local node i to point, for the geometry only.
    ///
    /// \param i      local node index, i < num_nodes() (not checked)
    /// \param point  non-owning pointer to the position of node i [L]. It must be non-null
    ///               (not checked), outlive the cell and stay at the same address.
    /// \post  node_point(i) is *point, and position, jacobian and measure_density read it
    constexpr void bind_point(std::size_t i, const geom::Point<dim> *point) { pimpl_->bind_point(i, point); };
    /// Binds local node i to an analysis node, as its position and as the carrier of its
    /// degrees of freedom.
    ///
    /// \param i     local node index, i < num_nodes() (not checked)
    /// \param node  non-owning pointer to the node. It must be non-null (not checked), outlive
    ///              the cell and stay at the same address.
    /// \post  node_point(i) and node_p(i) both refer to *node
    constexpr void bind_node(std::size_t i, Node<dim> *node) { pimpl_->bind_node(i, node); };

    /// Topological dimension of the cell: 1 line, 2 surface, 3 volume, with tdim() ≤ dim.
    constexpr std::size_t tdim() const { return pimpl_->topological_dimension(); };

    /// Identifier of the cell, the tag given at construction. It is not
    /// the plex id.
    constexpr std::size_t id()        const { return pimpl_->id(); };
    /// Number of nodes of the cell.
    constexpr std::size_t num_nodes() const { return pimpl_->num_nodes(); };

    /// Node id of local node i: the identifier the domain gives the node, under which it binds
    /// the node to the cell. It is neither a DMPlex point nor a degree-of-freedom index.
    ///
    /// \param i  local node index, i < num_nodes() (not checked)
    constexpr PetscInt   node  (std::size_t i) const { return pimpl_->node  (i); };
    /// Position x_i of local node i, a geom::Point<dim>.
    ///
    /// \param i  local node index, i < num_nodes() (not checked)
    /// \pre   node i is bound (not checked)
    /// \return a reference to the bound point [L], which the cell does not own
    constexpr const geom::Point<dim>& node_point(std::size_t i) const { return pimpl_->point_p(i); };
    /// Analysis node bound to local node i, which carries its degrees of freedom.
    ///
    /// \param i  local node index, i < num_nodes() (not checked)
    /// \pre   bind_node(i, …) was called (not checked)
    /// \return a reference to a node that the cell does not own, mutable through a const cell
    constexpr Node<dim>& node_p(std::size_t i) const { return pimpl_->node_p(i); };

    /// Number n_q of integration points of the rule. It does not count nodes.
    constexpr std::size_t num_points() const { return pimpl_->num_integration_points(); };

    /// Physical position x(ξ) = Σ_a N_a(ξ) x_a of the natural point ξ.
    ///
    /// \param x  natural coordinates ξ ∈ Ω̂ [-], at least tdim() entries; only the first
    ///           tdim() are read (not checked). The name x denotes ξ here.
    /// \pre   every node is bound (not checked)
    /// \return the position x(ξ) [L], dim coordinates
    constexpr SpatialArray position(LocalCoordView x) const { return pimpl_->map_local_point(x); };

    /// Jacobian matrix J(ξ) = ∂x/∂ξ, J_ij = Σ_a x_{a,i} ∂N_a/∂ξ_j.
    ///
    /// Column j is the tangent vector ∂x/∂ξ_j.
    ///
    /// \param X  natural coordinates ξ ∈ Ω̂ [-], at least tdim() entries (not checked). X
    ///           denotes ξ here, not a material position.
    /// \pre   every node is bound (not checked)
    /// \return detail::Interface<dim>::jacobian_type [L], dim rows and tdim() columns
    auto jacobian(LocalCoordView X) const { return pimpl_->evaluate_jacobian(X); };

    /// Density J_e(ξ) ≥ 0 of the cell measure with respect to the reference measure, dV = J_e dV̂.
    ///
    /// J_e = |det J| when tdim() = dim, ‖J₁‖ when tdim() = 1, ‖J₁ × J₂‖ when tdim() = 2 and
    /// dim = 3, and √det(JᵀJ) otherwise, where J_k is column k of J. It is a density at ξ,
    /// not the measure |Ω_e| of the cell; integrate([](auto) { return 1.0; }) gives that.
    ///
    /// \param X  natural coordinates ξ ∈ Ω̂ [-], at least tdim() entries (not checked)
    /// \pre   every node is bound (not checked)
    /// \return J_e(ξ) [L^k] with k = tdim()
    double measure_density(LocalCoordView X) const { return pimpl_->differential_measure(X); };

    /// Value N_i(ξ) of the shape function of local node i at the natural point ξ.
    ///
    /// The functions satisfy Σ_i N_i(ξ) = 1 and take the value δ_ib at the reference node of
    /// local node b.
    ///
    /// \param i  local node index, i < num_nodes() (not checked)
    /// \param X  natural coordinates ξ ∈ Ω̂ [-], at least tdim() entries (not checked)
    /// \return N_i(ξ) [-]
    constexpr double shape    (std::size_t i, LocalCoordView X) const { return pimpl_->H(i, X);};
    /// Derivative ∂N_i/∂ξ_j of the shape function of local node i along natural axis j.
    ///
    /// The derivative is taken with respect to ξ_j, not to the physical coordinate. For
    /// tdim() = dim the physical gradient is ∇ₓN_i = J⁻ᵀ ∇_ξ N_i.
    ///
    /// \param i  local node index, i < num_nodes() (not checked)
    /// \param j  natural axis, j < tdim() (not checked)
    /// \param X  natural coordinates ξ ∈ Ω̂ [-], at least tdim() entries (not checked)
    /// \return ∂N_i/∂ξ_j [-]
    constexpr double shape_derivative(std::size_t i, std::size_t j, LocalCoordView X) const { return pimpl_->dH_dx(i, j, X);};

    /// Natural coordinates ξ_g of integration point g = i on the reference cell.
    ///
    /// \param i  integration point index, i < num_points() (not checked)
    /// \return a view of tdim() coordinates [-]. Every rule of fall_n::gauss keeps them in
    ///         static storage, so the view stays valid for the whole program.
    constexpr LocalCoordView xi(std::size_t i) const {return pimpl_->reference_integration_point(i);};
    /// Reference weight w_g of integration point g = i, without the measure density.
    ///
    /// The weights of a rule sum to the measure of its reference cell: 2^tdim on
    /// [−1, 1]^tdim and 1/tdim! on the unit simplex.
    ///
    /// \param i  integration point index, i < num_points() (not checked)
    /// \return w_g [-]
    constexpr double weight                     (std::size_t i) const {return pimpl_->weight(i);};

    // Faces (codim-1 subentities of the reference cell).

    /// Number of faces of the reference cell: 2 tdim() for Lagrange and serendipity cells,
    /// tdim() + 1 for simplices. The faces of a surface cell are its edges, and those of a
    /// line cell are its two end points.
    ///
    /// The face index f follows the reference cell. On a Lagrange cell face f fixes reference
    /// axis f / 2 (integer division) at ξ = −1 for even f and at ξ = +1 for odd f. On a
    /// simplex face f is the face opposite vertex f. A serendipity cell uses the face table of
    /// geom::SerendipityCell.
    std::size_t              num_faces()                      const { return pimpl_->num_faces(); }
    /// Number of nodes on face f.
    ///
    /// \param f  face index, f < num_faces() (not checked)
    std::size_t              num_face_nodes(std::size_t f)    const { return pimpl_->face_num_nodes(f); }
    /// Local node indices a of the nodes on face f, in the node order of the face cell.
    ///
    /// Entry k is the local index, in this cell, of node k of the cell that make_face(f, …)
    /// builds, so node(face_nodes(f)[k]) is the node id that make_face expects at position k.
    ///
    /// \param f  face index, f < num_faces() (not checked)
    std::vector<std::size_t> face_nodes(std::size_t f) const { return pimpl_->face_node_indices(f); }

    /// Cell of face f, with the same dim and topological dimension tdim() − 1.
    ///
    /// The face cell has its own bound-cell type and rule (see detail::Holder). Its nodes are
    /// unbound, and it has no plex id, no group and no integration points. Its tangent vectors
    /// follow the order of face_nodes(f), so J₁ × J₂ of the face cell does not point out of
    /// this cell for every f.
    ///
    /// \param f                     face index, f < num_faces() (not checked)
    /// \param tag                   identifier of the face cell, its id()
    /// \param face_global_node_ids  mesh-wide node ids of the face nodes, entry k equal to
    ///                              node(face_nodes(f)[k]), exactly num_face_nodes(f) of them
    /// \return the face cell
    /// \throws std::invalid_argument when face_global_node_ids does not hold num_face_nodes(f)
    ///         ids
    /// \throws std::logic_error when tdim() == 1, whose faces are points, or when the cell type
    ///         builds no face cells
    Cell make_face(std::size_t f, std::size_t tag,
                                       std::span<PetscInt> face_global_node_ids) const {
        if (tdim() == 1) {
            throw std::logic_error("mesh::Cell::make_face: a cell of topological dimension 1 has "
                                   "points as faces, not face cells.");
        }
        if (face_global_node_ids.size() != num_face_nodes(f)) {
            throw std::invalid_argument("mesh::Cell::make_face: face " + std::to_string(f)
                                        + " has " + std::to_string(num_face_nodes(f))
                                        + " nodes, got " + std::to_string(face_global_node_ids.size())
                                        + " node ids.");
        }
        auto face_pimpl = pimpl_->make_face_geometry(f, tag, face_global_node_ids);
        if (!face_pimpl) {
            throw std::logic_error("mesh::Cell::make_face: the cell type builds no face cells.");
        }
        return Cell(std::move(face_pimpl));
    }

    /// Integral of f over the cell with the quadrature rule of the cell.
    ///
    ///     ∫_{Ω_e} g dV = ∫_Ω̂ g(Φ_e(ξ)) J_e(ξ) dV̂ ≈ Σ_g w_g J_e(ξ_g) f(ξ_g),  f = g ∘ Φ_e
    ///
    /// f receives the natural coordinates ξ_g, not the physical position. A function of x is
    /// evaluated by composing it with position(ξ) inside f.
    ///
    /// \tparam F  callable with one std::span<const double> argument; models
    ///            std::invocable<LocalCoordView>. Its result R is arithmetic or an Eigen
    ///            expression that provides eval().
    /// \param  f  integrand, called once per integration point
    /// \pre   for a non-arithmetic R, num_points() ≥ 1 (not checked; true for every rule of
    ///        fall_n::gauss); every node is bound (not checked)
    /// \return a double for an arithmetic R. Otherwise the evaluated type of f(ξ_0) times a
    ///         double, an Eigen matrix of the shape of f.
    template<std::invocable<LocalCoordView> F>
    auto integrate(F&& f) const {
        using R = decltype(f(std::declval<LocalCoordView>()));
        const auto n = num_points();

        if constexpr (std::is_arithmetic_v<std::decay_t<R>>) {
            double result = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                auto xi_p = xi(i);
                result += weight(i) * measure_density(xi_p) * f(xi_p);
            }
            return result;
        } else {
            // Eigen or matrix-like return type
            auto xi_0  = xi(0);
            auto result = (f(xi_0) * (weight(0) * measure_density(xi_0))).eval();
            for (std::size_t i = 1; i < n; ++i) {
                auto xi_p = xi(i);
                result += f(xi_p) * (weight(i) * measure_density(xi_p));
            }
            return result;
        }
    };

    // Metadata: plex id, group and integration points.

    /// Stores the DMPlex point number of this cell [PETSc].
    ///
    /// Domain assigns it when it builds the plex.
    ///
    /// \param id  number of the cell in the chart of the DMPlex
    /// \post  has_plex_id() and plex_id() == id
    constexpr void set_plex_id(PetscInt id) noexcept { metadata_.sieve_id = id; };
    /// True once set_plex_id has been called.
    constexpr bool has_plex_id() const noexcept { return metadata_.sieve_id.has_value(); }
    /// DMPlex point number of this cell: a topological entity of the mesh graph, not a
    /// geometric point [PETSc].
    ///
    /// \throws std::bad_optional_access when no plex id has been set
    constexpr PetscInt plex_id() const { return metadata_.sieve_id.value(); }

    /// Sets the name of the physical group of the cell.
    ///
    /// A cell belongs to at most one group. An empty name means no group.
    ///
    /// \param name  group name, as the mesh file or the mesh builder gives it
    void set_group(const std::string& name) { metadata_.physical_group = name; }
    /// Name of the physical group of the cell; empty when it belongs to none.
    const std::string& group() const noexcept { return metadata_.physical_group; }
    /// True when the cell belongs to a physical group, that is, when group() is not empty.
    bool has_group() const noexcept { return !metadata_.physical_group.empty(); }

    /// Integration points of the cell in rule order; empty until allocate_points or
    /// setup_integration_points.
    constexpr auto& integration_points() noexcept { return metadata_.integration_points; }
    /// Integration points of the cell in rule order, read only.
    constexpr const auto& integration_points() const noexcept { return metadata_.integration_points; }

    /// Creates one default integration point per point of the rule, once.
    ///
    /// It does nothing when the integration points already exist.
    ///
    /// \post  integration_points().size() == num_points() when the points did not exist
    constexpr void allocate_points(){
        if (!metadata_.integration_points.empty()) return; // The points exist: nothing to do.
        const auto N = pimpl_->num_integration_points();
        metadata_.integration_points.reserve(N);
        for (std::size_t i = 0; i < N; ++i){
            metadata_.integration_points.emplace_back(geom::IntegrationPoint<dim>{});
        }
    };

    /// Places the integration points of the cell and numbers them from offset.
    ///
    /// For each integration point g it stores the physical position x(ξ_g) [L] at the current
    /// node positions, the id offset + g and the reference weight w_g. The atom of the discrete
    /// measure is w_g J_e(ξ_g), so the stored weight does not include the measure density.
    /// Calling it again recomputes positions and ids without reallocating.
    /// Known limitation: it is noexcept, so a failed allocation in allocate_points ends the
    /// program.
    ///
    /// \param offset  id of the first integration point of this cell
    /// \pre   every node is bound (not checked)
    /// \return offset + num_points(), the id that follows the last point of this cell
    constexpr std::size_t setup_integration_points(std::size_t offset) noexcept {
        allocate_points();
        std::size_t x{0};

        for(auto& gauss_point : metadata_.integration_points){
            const auto gp_index = x++;
            gauss_point.set_coord(pimpl_->map_local_point(pimpl_->reference_integration_point(gp_index)));
            gauss_point.set_id(offset++);
            gauss_point.set_weight(pimpl_->weight(gp_index));
        }
        return offset;
    };

    // Constructors

    /// Cell that owns a copy, or a moved value, of element and integrator.
    ///
    /// \tparam ElementType          bound cell type (mesh::Lagrange, mesh::Serendipity or
    ///                              mesh::Simplex), any type other than Cell that provides
    ///                              the members detail::Holder requires
    /// \tparam IntegrationStrategy  quadrature rule whose decayed type models gauss::Rule. Its
    ///                              reference cell must be that of ElementType (not checked).
    /// \param  element               cell of type ElementType, with or without bound nodes
    /// \param  integrator            quadrature rule on the reference cell
    /// \post  no plex id, no group and no integration points
    template <typename ElementType, typename IntegrationStrategy>
        requires (!std::same_as<std::remove_cvref_t<ElementType>, Cell> &&
                  fall_n::gauss::Rule<std::remove_cvref_t<IntegrationStrategy>>)
    constexpr Cell(ElementType&& element, IntegrationStrategy&& integrator){
        using ConcreteElement = std::remove_cvref_t<ElementType>;
        using ConcreteStrategy = std::remove_cvref_t<IntegrationStrategy>;
        using Model = detail::Holder<ConcreteElement, ConcreteStrategy>;
        pimpl_ = std::make_unique<Model>(
            std::forward<ElementType>(element),
            std::forward<IntegrationStrategy>(integrator));
    }

    /// Copy of the bound cell, the rule and the metadata. The node pointers are shared, so
    /// both cells refer to the same nodes.
    Cell(Cell const &other)
        : pimpl_{clone_pimpl(other)}, metadata_{other.metadata_} {}

    /// Copy assignment, with the same sharing of nodes as the copy constructor.
    Cell &operator=(Cell const &other) {
        if (this == &other) {
            return *this;
        }
        pimpl_ = clone_pimpl(other);
        metadata_ = other.metadata_;
        return *this;
    }
    /// Destroys the bound cell, the rule and the metadata. The bound nodes are not destroyed.
    constexpr ~Cell() = default;
    /// Moves the implementation and the metadata. The source holds no implementation after.
    constexpr Cell(Cell &&) = default;
    /// Move assignment. The source holds no implementation after.
    constexpr Cell &operator=(Cell &&) = default;

private:

    /// Cell around a ready implementation, for make_face. Its metadata is empty.
    ///
    /// \param p  owning pointer to the implementation, non-null (make_face checks it)
    explicit Cell(std::unique_ptr<detail::Interface<dim>> p)
        : pimpl_(std::move(p)) {}

};

}  // namespace fall_n::mesh

#endif // FN_ELEMENT_H
