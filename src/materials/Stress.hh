#ifndef FALL_N_CAUCHY_STRESS
#define FALL_N_CAUCHY_STRESS

# include <array>
# include <concepts>
# include <span>

# include "VoigtVector.hh"



namespace fall_n::mat {

template <std::size_t N> requires(N > 0)
class Stress : public VoigtVector<N> {

    public:
    using VoigtVector<N>::VoigtVector;  // Inherit constructors from VoigtVector
    using VoigtVector<N>::num_components;

    template <typename Derived>
    constexpr void set_stress(const Eigen::MatrixBase<Derived> &s) { VoigtVector<N>::set_components(s); }

    constexpr  Stress() = default;
    constexpr ~Stress() = default;
    
};

}  // namespace fall_n::mat



#endif // FALL_N_CAUCHY_STRESS