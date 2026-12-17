#ifndef FALL_N_SRC_VALIDATION_TABLE_CYCLIC_VALIDATION_SUBMODEL_FACTORIES_HH
#define FALL_N_SRC_VALIDATION_TABLE_CYCLIC_VALIDATION_SUBMODEL_FACTORIES_HH

#include "src/materials/SubmodelMaterialFactory.hh"
#include "src/validation/TableCyclicValidationAPI.hh"

#include <memory>

namespace fall_n::fe2 {

struct MultiscaleSubModel;

}  // namespace fall_n::fe2

namespace fall_n {

namespace table_cyclic_validation {

[[nodiscard]] std::unique_ptr<ConcreteMaterialFactory>
make_table_submodel_concrete_factory(const fe2::MultiscaleSubModel& sub,
                                     const CyclicValidationRunConfig& cfg);

[[nodiscard]] std::unique_ptr<RebarMaterialFactory>
make_table_submodel_rebar_factory();

} // namespace table_cyclic_validation
} // namespace fall_n

#endif // FALL_N_SRC_VALIDATION_TABLE_CYCLIC_VALIDATION_SUBMODEL_FACTORIES_HH
