#ifndef FALL_N_VTK_TENSOR_FIELD_DERIVATIVES_HH
#define FALL_N_VTK_TENSOR_FIELD_DERIVATIVES_HH

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>

namespace fall_n::io::vtk::detail {

template <std::size_t dim>
consteval std::size_t num_components() noexcept {
    return dim * (dim + 1) / 2;
}

template <std::size_t dim>
consteval auto suffixes()
    -> std::array<std::string_view, num_components<dim>()>
{
    if constexpr (dim == 1) {
        return {"xx"};
    } else if constexpr (dim == 2) {
        return {"xx", "yy", "xy"};
    } else {
        return {"xx", "yy", "zz", "yz", "xz", "xy"};
    }
}

template <std::size_t dim>
struct StressScalars {
    std::array<double, num_components<dim>()> components{};
    double trace{0.0};
    double mean{0.0};
    double pressure{0.0};
    double deviatoric_norm{0.0};
    double j2{0.0};
    double von_mises{0.0};
    double triaxiality{0.0};
    double octahedral_shear{0.0};
};

template <std::size_t dim>
struct StrainScalars {
    std::array<double, num_components<dim>()> components{};
    double trace{0.0};
    double volumetric{0.0};
    double deviatoric_norm{0.0};
    double equivalent{0.0};
};

template <std::size_t dim>
inline double trace(const double* voigt) noexcept {
    double trace = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        trace += voigt[i];
    }
    return trace;
}

template <std::size_t dim>
inline double off_diagonal_tensor_component(const double* voigt,
                                            std::size_t k,
                                            bool engineering_shear) noexcept
{
    return engineering_shear ? 0.5 * voigt[k] : voigt[k];
}

template <std::size_t dim>
inline double squared_deviator_norm(const double* voigt,
                                            bool engineering_shear) noexcept
{
    if constexpr (dim == 1) {
        return 0.0;
    }

    const double mean = trace<dim>(voigt) / static_cast<double>(dim);

    double norm_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double dev = voigt[i] - mean;
        norm_sq += dev * dev;
    }

    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = dim; k < nvoigt; ++k) {
        const double shear =
            off_diagonal_tensor_component<dim>(voigt, k, engineering_shear);
        norm_sq += 2.0 * shear * shear;
    }

    return norm_sq;
}

template <std::size_t dim>
inline auto stress_scalars(const double* voigt) noexcept
    -> StressScalars<dim>
{
    StressScalars<dim> result;
    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = 0; k < nvoigt; ++k) {
        result.components[k] = voigt[k];
    }

    result.trace = trace<dim>(voigt);
    result.mean = result.trace / static_cast<double>(dim);
    result.pressure = -result.mean;

    if constexpr (dim == 1) {
        result.deviatoric_norm = std::abs(voigt[0]);
        result.j2 = 0.0;
        result.von_mises = std::abs(voigt[0]);
        result.triaxiality = result.von_mises > 1.0e-30
            ? result.mean / result.von_mises
            : 0.0;
        result.octahedral_shear = 0.0;
        return result;
    }

    const double dev_norm_sq =
        squared_deviator_norm<dim>(voigt, false);
    result.deviatoric_norm = std::sqrt(dev_norm_sq);
    result.j2 = 0.5 * dev_norm_sq;
    result.von_mises = std::sqrt(1.5 * dev_norm_sq);
    result.triaxiality = result.von_mises > 1.0e-30
        ? result.mean / result.von_mises
        : 0.0;
    result.octahedral_shear = std::sqrt(dev_norm_sq / 3.0);
    return result;
}

template <std::size_t dim>
inline auto strain_scalars(const double* voigt) noexcept
    -> StrainScalars<dim>
{
    StrainScalars<dim> result;
    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = 0; k < nvoigt; ++k) {
        result.components[k] = voigt[k];
    }

    result.trace = trace<dim>(voigt);
    result.volumetric = result.trace;

    if constexpr (dim == 1) {
        result.deviatoric_norm = std::abs(voigt[0]);
        result.equivalent = std::abs(voigt[0]);
        return result;
    }

    const double dev_norm_sq =
        squared_deviator_norm<dim>(voigt, true);
    result.deviatoric_norm = std::sqrt(dev_norm_sq);
    result.equivalent = std::sqrt((2.0 / 3.0) * dev_norm_sq);
    return result;
}

}  // namespace fall_n::io::vtk::detail

#endif // FALL_N_VTK_TENSOR_FIELD_DERIVATIVES_HH
