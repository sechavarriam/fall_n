// The Gauss-Legendre tables hold 1 to 20 points per axis; 21 points are rejected.

#include <fall_n/gauss/Legendre.hh>

double integrate_one()
{
    return fall_n::gauss::Legendre<21>{}([](auto) { return 1.0; });
}
