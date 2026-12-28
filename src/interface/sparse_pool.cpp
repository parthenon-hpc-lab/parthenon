//========================================================================================
// (C) (or copyright) 2020-2023. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "interface/sparse_pool.hpp"

#include "interface/metadata.hpp"
#include "utils/error_checking.hpp"

namespace parthenon {

SparsePool::SparsePool(const std::string &base_name, const Metadata &metadata,
                       const std::vector<int> &sparse_ids,
                       const std::vector<std::vector<int>> &shapes,
                       const std::vector<MetadataFlag> &vector_tensor_flags,
                       const std::vector<std::vector<std::string>> &component_labels,
                       const std::string &controller_base_name,
                       const std::optional<std::vector<std::string>> &sparse_labels)
    : SparsePool(base_name, metadata, controller_base_name) {
  const auto N = sparse_ids.size();

  const auto internal_shapes = shapes.empty() ? std::vector<std::vector<int>>(N) : shapes;
  PARTHENON_REQUIRE_THROWS(internal_shapes.size() == N, "Got wrong number of shapes");

  PARTHENON_REQUIRE_THROWS(component_labels.empty() || (component_labels.size() == N),
                           "Got wrong number of component labels");

  PARTHENON_REQUIRE_THROWS(!sparse_labels || sparse_labels->size() == sparse_ids.size(),
                           "Got wrong number of sparse labels");

  std::vector<std::optional<MetadataFlag>> internal_vector_tensor_flags(N, std::nullopt);
  if (!vector_tensor_flags.empty()) {
    PARTHENON_REQUIRE_THROWS(vector_tensor_flags.size() == N,
                             "Got wrong number of Vector/Tensor flags");
    for (std::size_t i = 0; i < N; ++i) {
      internal_vector_tensor_flags[i] = vector_tensor_flags[i];
    }
  }

  for (std::size_t i = 0; i < N; ++i) {
    std::optional<std::string> sparse_label =
        (sparse_labels) ? std::optional<std::string>(sparse_labels->at(i)) : std::nullopt;
    AddImpl(sparse_ids[i], internal_shapes[i], internal_vector_tensor_flags[i],
            component_labels.empty() ? std::vector<std::string>{} : component_labels[i],
            sparse_label);
  }
}

std::shared_ptr<Metadata>
MakeSparseVarMetadataImpl(Metadata *in, const std::vector<int> &shape,
                          const std::optional<MetadataFlag> vector_tensor,
                          const std::vector<std::string> &component_labels) {
  // copy shared metadata
  auto flx_metadata = in->IsSet(Metadata::WithFluxes) ? in->GetSPtrFluxMetadata()
                                                      : std::make_shared<Metadata>();
  auto this_metadata = std::make_shared<Metadata>(
      in->Flags(), flx_metadata->Flags(), shape.size() > 0 ? shape : in->Shape(),
      component_labels.size() > 0 ? component_labels : in->getComponentLabels(),
      in->getAssociated(), in->GetRefinementFunctions(),
      flx_metadata->GetRefinementFunctions());
  *this_metadata = this_metadata->WithUnits(in->GetUnits())
                       .WithOutputComponents(in->GetOutputComponents());

  this_metadata->SetSparseThresholds(in->GetAllocationThreshold(),
                                     in->GetDeallocationThreshold(),
                                     in->GetDefaultValue());

  // if vector_tensor is set, apply it
  if (vector_tensor) {
    if (*vector_tensor == Metadata::Vector) {
      this_metadata->Unset(Metadata::Tensor);
      this_metadata->Set(Metadata::Vector);
    } else if (*vector_tensor == Metadata::Tensor) {
      this_metadata->Unset(Metadata::Vector);
      this_metadata->Set(Metadata::Tensor);
    } else if (*vector_tensor == Metadata::None) {
      this_metadata->Unset(Metadata::Vector);
      this_metadata->Unset(Metadata::Tensor);
    } else {
      PARTHENON_THROW("Expected MetadataFlag Vector, Tensor, or None, but got " +
                      vector_tensor->Name());
    }
  }

  // just in case
  this_metadata->IsValid(true);

  return this_metadata;
}

const Metadata &SparsePool::AddImpl(int sparse_id, const std::vector<int> &shape,
                                    const std::optional<MetadataFlag> vector_tensor,
                                    const std::vector<std::string> &component_labels,
                                    const std::optional<std::string> &sparse_label) {
  PARTHENON_REQUIRE_THROWS(sparse_id != InvalidSparseID,
                           "Tried to add InvalidSparseID to sparse pool " + base_name_);

  auto this_metadata = MakeSparseVarMetadataImpl(&shared_metadata_, shape, vector_tensor,
                                                 component_labels);
  if (this_metadata->IsSet(Metadata::WithFluxes)) {
    this_metadata->GetSPtrFluxMetadata() =
        MakeSparseVarMetadataImpl(shared_metadata_.GetSPtrFluxMetadata().get(), shape,
                                  vector_tensor, component_labels);
  }

  const auto ins = pool_.insert({sparse_id, *this_metadata});
  PARTHENON_REQUIRE_THROWS(ins.second, "Tried to add sparse ID " +
                                           std::to_string(sparse_id) +
                                           " to sparse pool '" + base_name_ +
                                           "', but this sparse ID already exists");

  ins.first->second.SetSparseLabel(sparse_label);
  return ins.first->second;
}

const Metadata &SparsePool::Add(int sparse_id, const Metadata &md) {
  PARTHENON_REQUIRE_THROWS(sparse_id != InvalidSparseID,
                           "Tried to add InvalidSparseID to sparse pool " + base_name_);

  const auto ins = pool_.insert({sparse_id, md});
  PARTHENON_REQUIRE_THROWS(ins.second, "Tried to add sparse ID " +
                                           std::to_string(sparse_id) +
                                           " to sparse pool '" + base_name_ +
                                           "', but this sparse ID already exists");

  return ins.first->second;
}

} // namespace parthenon
