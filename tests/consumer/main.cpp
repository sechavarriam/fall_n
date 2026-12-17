// A program outside the fall_n tree. It finds the installed package, includes the public
// headers by their installed paths and evaluates one isotropic linear elastic material
// point under uniaxial strain against Hooke's law: σ_xx = (λ + 2μ) ε and σ_yy = λ ε.

#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>

#include <cmath>
#include <cstdio>

int main()
{
    const double E = 200000.0;  // [F/L²]
    const double nu = 0.3;      // [-]
    const double eps = 1.0e-3;  // [-]

    fall_n::Material<fall_n::mat::Solid3D> material{
        fall_n::mat::ContinuumIsotropicElasticMaterial{E, nu}, fall_n::mat::ElasticUpdate{}};
    const auto sigma = material.stress(fall_n::mat::Strain<6>{eps, 0.0, 0.0, 0.0, 0.0, 0.0});

    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const double gap_xx = std::abs(sigma[0] - (lambda + 2.0 * mu) * eps);
    const double gap_yy = std::abs(sigma[1] - lambda * eps);
    const bool passed = gap_xx < 1e-9 * E * eps && gap_yy < 1e-9 * E * eps;

    std::printf("sigma_xx = %.6f, sigma_yy = %.6f: %s\n", sigma[0], sigma[1],
                passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
