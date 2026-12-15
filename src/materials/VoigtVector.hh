#ifndef VOIGTVECTOR_HH
#define VOIGTVECTOR_HH

// =============================================================================
//  VoigtVector<N> — fixed-size Voigt carrier for a symmetric 2nd-order tensor
// =============================================================================
//
//  Stores the N independent components of a symmetric tensor in Voigt notation.
//  N ∈ {1, 3, 6} maps to spatial dim {1, 2, 3}.
//
//  Component order (a load-bearing convention shared across the library, e.g.
//  FixedCrackBandConcrete3D::voigt_from_tensor):
//    N=1 (1D):  [xx]
//    N=3 (2D):  [xx, yy, xy]
//    N=6 (3D):  [xx, yy, zz, yz, xz, xy]   (indices 3,4,5 → yz, xz, xy)
//
//  matrix() reconstructs the symmetric tensor placing each off-diagonal
//  component directly, with NO ½ factor: it assumes STRESS-like components.
//  The Strain<N> specialization stores engineering shear γ_ij = 2 ε_ij, so
//  matrix() is tensor-correct for Stress but not for engineering strain.
//
// =============================================================================

#include <array>
#include <cstddef>

#include <Eigen/Dense>

namespace fall_n::mat {

template<std::size_t N> requires (N == 1 || N == 3 || N == 6) 
class VoigtVector{
  public: 
    static constexpr std::size_t num_components{N};
    static constexpr std::size_t dim{[](){if      constexpr (N == 1) return 1;
                                          else if constexpr (N == 3) return 2;
                                          else if constexpr (N == 6) return 3;
                                          else                       return std::unreachable();  
                                          }()};
  private:
  
    using matrix_type = Eigen::Matrix<double, dim, dim>;
    using vector_type = Eigen::Matrix<double, N, 1>;

    vector_type components_ = vector_type::Zero();

  public:
    
    constexpr double& operator[](std::size_t i) { return components_[i]; }
    constexpr double  operator[](std::size_t i) const { return components_[i]; }

    // Accessors are only valid on lvalues. This prevents dangling references
    // when called on temporaries (e.g. current_state() returning by value).
    Eigen::Ref<const vector_type> components() const & { return components_; }
    Eigen::Ref<const vector_type> components() const && = delete;

    const double* data() const & { return components_.data(); }
    const double* data() const && = delete;

    constexpr matrix_type matrix() const {
        matrix_type m = matrix_type::Zero();
        if constexpr (dim == 1){
            m(0,0) = components_[0];
            return m;
            }
        else if constexpr (dim == 2){
            m << components_[0], components_[2],
                 components_[2], components_[1];
            return m;
            }
        else if constexpr (dim == 3){ 
            m << components_[0], components_[5], components_[4],
                 components_[5], components_[1], components_[3],
                 components_[4], components_[3], components_[2];
            return m;          
         }
         };

    template <typename Derived> //requires std::same_as<Derived, Eigen::Matrix<double, N, 1>>

    // =======================================================================/
    // To deprecate ======================================================== //
    //vector()                                                             ////
    Eigen::Ref<const vector_type> vector() const & { return components_; }     ////
    Eigen::Ref<const vector_type> vector() const && = delete;                  ////
    // ===================================================================== //
    // =======================================================================/

    template <typename Derived> //requires std::same_as<Derived, Eigen::Matrix<double, N, 1>>
    constexpr void set_components(const Eigen::MatrixBase<Derived> &v) { components_ = v; }

    template <typename Derived> //requires std::same_as<Derived, Eigen::Matrix<double, N, 1>>
    constexpr void set_vector(const Eigen::MatrixBase<Derived> &v) { set_components(v); }
    
    constexpr VoigtVector(const VoigtVector<N>  &e) : components_{          e.components_ } {}; //Copy constructor
    constexpr VoigtVector(      VoigtVector<N> &&e) : components_{std::move(e.components_)} {}; //Move constructor

    constexpr VoigtVector &operator=(const VoigtVector<N> &e){ //Copy assignment
        components_ = e.components_;
        return *this;
    }

    constexpr VoigtVector &operator=(VoigtVector<N> &&e){ //Move assignment
        components_ = std::move(e.components_);
        return *this;
    }   
    
    template<typename... S> requires (sizeof...(S) == N)
    VoigtVector(S... s) : components_{s...}{}
    
    VoigtVector()  = default;
    ~VoigtVector() = default;
};

// Specialization for N=1, where the Voigt vector is just a scalar
template<>
class VoigtVector<1>{
  public:
    static constexpr std::size_t num_components{1};
    static constexpr std::size_t dim{1};
  
  private:
    double component_ = 0.0;

  public:
    constexpr double& operator[](std::size_t i [[maybe_unused]])       { return component_; }
    constexpr double  operator[](std::size_t i [[maybe_unused]]) const { return component_; }
    constexpr double  components() const { return component_; }
    constexpr double  vector() const { return component_; }
    const double* data() const & { return &component_; }
    const double* data() const && = delete;
    constexpr void set_components(double v) { component_ = v; };
    constexpr void set_vector(double v) { set_components(v); };


    // Constructors    
    constexpr VoigtVector(const VoigtVector<1>  &e) : component_{          e.component_ } {}; //Copy constructor  
    constexpr VoigtVector(      VoigtVector<1> &&e) : component_{std::move(e.component_)} {}; //Move constructor
    
    constexpr VoigtVector &operator=(const VoigtVector<1> &e){ //Copy assignment
        component_ = e.component_;
        return *this;
    }
    
    constexpr VoigtVector &operator=(VoigtVector<1> &&e){ //Move assignment
        component_ = std::move(e.component_);
        return *this;
    }

    VoigtVector(double s) : component_{s} {};
    VoigtVector()  = default;
    ~VoigtVector() = default;
};

}  // namespace fall_n::mat

#endif // VOIGTVECTOR_HH
