// The Gauss-Radau tables hold 1 to 10 points; 11 points are rejected.

#include <fall_n/gauss/Radau.hh>

double integrate_one()
{
    return fall_n::gauss::Radau<11>{}([](auto) { return 1.0; });
}
