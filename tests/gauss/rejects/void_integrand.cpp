// A quadrature rule sums the values of its integrand, so an integrand that returns nothing is
// rejected.

#include <fall_n/gauss/Legendre.hh>

void integrate_nothing()
{
    fall_n::gauss::Legendre<2, 2>{}([](auto) {});
}
