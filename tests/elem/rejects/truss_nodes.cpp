// elem::Truss interpolates linear or quadratic lines only; a four-node line is rejected.

#include <fall_n/elem/Truss.hh>

static_assert(sizeof(fall_n::elem::Truss<3, 4>) > 0);
