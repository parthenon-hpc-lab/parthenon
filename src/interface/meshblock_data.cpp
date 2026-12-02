//========================================================================================
// (C) (or copyright) 2020-2026. Triad National Security, LLC. All rights reserved.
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

// This file was made in part with generative AI.

#include "interface/meshblock_data.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "globals.hpp"
#include "interface/metadata.hpp"
#include "interface/state_descriptor.hpp"
#include "interface/variable.hpp"
#include "interface/variable_pack.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "utils/error_checking.hpp"
#include "utils/utils.hpp"

namespace parthenon {
///
/// The internal routine for adding a new field.  This subroutine
/// is topology aware and will allocate accordingly.
///
/// @param label the name of the variable
/// @param metadata the metadata associated with the variable
/// @param sparse_id the sparse id of the variable
template <typename T>
void MeshBlockData<T>::AddField(const std::string &base_name, const Metadata &metadata,
                                int sparse_id) {
  auto pvar = std::make_shared<Variable<T>>(base_name, metadata, sparse_id, pmy_block);
  Add(pvar);

  // Variables of a block under construction are allocated by MeshBlock::AllocateDeferred
  auto pmb = pmy_block.lock();
  if (pmb != nullptr && pmb->AllocationDeferred()) return;
  if (!Globals::sparse_config.enabled || !pvar->IsSparse()) {
    pvar->Allocate(pmy_block);
  }
}

template <typename T>
void MeshBlockData<T>::Add(std::shared_ptr<Variable<T>> var) noexcept {
  if (varUidMap_.count(var->GetUniqueID())) {
    PARTHENON_THROW("Tried to add variable " + var->label() + " twice!");
  }
  varVector_.push_back(var);
  varMap_[var->label()] = var;
  varUidMap_[var->GetUniqueID()] = var;
  varUidSet_.insert(var->GetUniqueID());
  for (const auto &flag : var->metadata().Flags()) {
    flagsToVars_[flag].insert(var);
  }
}

template <typename T>
bool MeshBlockData<T>::operator==(const MeshBlockData<T> &cmp) const {
  // do some kind of check of equality
  // do the two containers contain the same named fields?
  std::vector<std::string> my_keys;
  std::vector<std::string> cmp_keys;
  for (auto &v : varMap_) {
    my_keys.push_back(v.first);
  }
  for (auto &v : cmp.GetVariableMap()) {
    cmp_keys.push_back(v.first);
  }
  return (my_keys == cmp_keys);
}

template <typename T>
std::shared_ptr<Variable<T>> MeshBlockData<T>::AllocateSparse(std::string const &label,
                                                              bool flag_uninitialized) {
  if (!HasVariable(label)) {
    PARTHENON_THROW("Tried to allocate sparse variable '" + label +
                    "', but no such sparse variable exists");
  }

  auto var = GetVarPtr(label);
  PARTHENON_REQUIRE_THROWS(var->IsSparse(),
                           "Tried to allocate non-sparse variable " + label);

  var->Allocate(pmy_block, flag_uninitialized);

  return var;
}

template <typename T>
void MeshBlockData<T>::DeallocateSparse(std::string const &label) {
  PARTHENON_REQUIRE_THROWS(HasVariable(label),
                           "Tried to deallocate sparse variable '" + label +
                               "', but no such sparse variable exists");

  auto var = GetVarPtr(label);
  // PARTHENON_REQUIRE_THROWS(var->IsSparse(),
  //                         "Tried to deallocate non-sparse variable " + label);

  if (var->IsAllocated()) {
    std::int64_t bytes = var->Deallocate();
    auto pmb = GetBlockPointer();
    pmb->LogMemUsage(-bytes);
  }
}

/// Queries related to variable packs
/// This is a helper function that queries the cache for the given pack.
/// The strings are the keys and the lists are the values.
/// Inputs:
/// variables = forward list of shared pointers of vars to pack
/// fluxes = forward list of shared pointers of fluxes to pack
/// Returns:
/// A FluxMetaPack<T> that contains the actual VariableFluxPack, the PackIndexMap, and the
/// keys
template <typename T>
const VariableFluxPack<T> &MeshBlockData<T>::PackListedVariablesAndFluxes(
    const VarList &var_list, const VarList &flux_list, PackIndexMap *map,
    vpack_types::UidVecPair *key) {
  auto keys = std::make_pair(var_list.unique_ids(), flux_list.unique_ids());

  auto itr = varFluxPackMap_.find(keys);
  bool make_new_pack = false;
  if (itr == varFluxPackMap_.end()) {
    // we don't have a cached pack, need to make a new one
    make_new_pack = true;
  } else {
    // we have a cached pack, check allocation status
    if ((var_list.alloc_status() != itr->second.alloc_status) ||
        (flux_list.alloc_status() != itr->second.flux_alloc_status)) {
      // allocation statuses differ, need to make a new pack and remove outdated one
      make_new_pack = true;
      varFluxPackMap_.erase(itr);
    }
  }

  if (make_new_pack) {
    FluxPackIndxPair<T> new_item;
    new_item.alloc_status = var_list.alloc_status();
    new_item.flux_alloc_status = flux_list.alloc_status();
    new_item.pack = MakeFluxPack(var_list, flux_list, &new_item.map);
    new_item.pack.coords = GetParentPointer()->coords_device;
    itr = varFluxPackMap_.insert({keys, new_item}).first;

    // need to grab pointers here
    itr->second.pack.alloc_status_ = &itr->second.alloc_status;
    itr->second.pack.flux_alloc_status_ = &itr->second.flux_alloc_status;
  }

  if (map != nullptr) {
    *map = itr->second.map;
  }
  if (key != nullptr) {
    *key = itr->first;
  }

  return itr->second.pack;
}

/// This is a helper function that queries the cache for the given pack.
/// The strings are the key and the lists are the values.
/// Inputs:
/// vars = forward list of shared pointers of vars to pack
/// coarse = whether to use coarse pack map or not
/// Returns:
/// A VarMetaPack<T> that contains the actual VariablePack, the PackIndexMap, and the key
template <typename T>
const VariablePack<T> &
MeshBlockData<T>::PackListedVariables(const VarList &var_list, bool coarse,
                                      PackIndexMap *map,
                                      vpack_types::VPackKey_t *key_out) {
  const auto &key = var_list.unique_ids();
  auto &packmap = coarse ? coarseVarPackMap_ : varPackMap_;

  auto itr = packmap.find(key);
  bool make_new_pack = false;
  if (itr == packmap.end()) {
    // we don't have a cached pack, need to make a new one
    make_new_pack = true;
  } else {
    // we have a cached pack, check allocation status
    if (var_list.alloc_status() != itr->second.alloc_status) {
      // allocation statuses differ, need to make a new pack and remove outdated one
      make_new_pack = true;
      packmap.erase(itr);
    }
  }

  if (make_new_pack) {
    PackIndxPair<T> new_item;
    new_item.alloc_status = var_list.alloc_status();
    new_item.pack = MakePack<T>(var_list, coarse, &new_item.map);
    new_item.pack.coords = GetParentPointer()->coords_device;

    itr = packmap.insert({key, new_item}).first;

    // need to grab pointers after map insertion
    itr->second.pack.alloc_status_ = &itr->second.alloc_status;
  }

  if (map != nullptr) {
    *map = itr->second.map;
  }
  if (key_out != nullptr) {
    *key_out = itr->first;
  }

  return itr->second.pack;
}

/***********************************/
/* PACK VARIABLES INTERFACE        */
/***********************************/

/// Variables and fluxes by Name
template <typename T>
const VariableFluxPack<T> &MeshBlockData<T>::PackVariablesAndFluxesImpl(
    const std::vector<std::string> &var_names, const std::vector<std::string> &flx_names,
    const std::vector<int> &sparse_ids, PackIndexMap *map, vpack_types::UidVecPair *key) {
  return PackListedVariablesAndFluxes(
      GetVariablesByName(var_names, sparse_ids, FluxRequest::NoFlux),
      GetVariablesByName(flx_names, sparse_ids, FluxRequest::OnlyFlux), map, key);
}

/// Variables and fluxes by Metadata Flags
template <typename T>
const VariableFluxPack<T> &MeshBlockData<T>::PackVariablesAndFluxesImpl(
    const Metadata::FlagCollection &flags, const std::vector<int> &sparse_ids,
    PackIndexMap *map, vpack_types::UidVecPair *key) {
  return PackListedVariablesAndFluxes(
      GetVariablesByFlag(flags, sparse_ids, FluxRequest::NoFlux),
      GetVariablesByFlag(flags, sparse_ids, FluxRequest::OnlyFlux), map, key);
}

/// All variables and fluxes by Metadata Flags
template <typename T>
const VariableFluxPack<T> &MeshBlockData<T>::PackVariablesAndFluxesImpl(
    const std::vector<int> &sparse_ids, PackIndexMap *map, vpack_types::UidVecPair *key) {
  return PackListedVariablesAndFluxes(GetAllVariables(sparse_ids, FluxRequest::NoFlux),
                                      GetAllVariables(sparse_ids, FluxRequest::OnlyFlux),
                                      map, key);
}

/// Variables by Name
template <typename T>
const VariablePack<T> &
MeshBlockData<T>::PackVariablesImpl(const std::vector<std::string> &names,
                                    const std::vector<int> &sparse_ids, bool coarse,
                                    PackIndexMap *map, vpack_types::VPackKey_t *key) {
  return PackListedVariables(GetVariablesByName(names, sparse_ids), coarse, map, key);
}

/// Variables by Metadata Flags
template <typename T>
const VariablePack<T> &
MeshBlockData<T>::PackVariablesImpl(const Metadata::FlagCollection &flags,
                                    const std::vector<int> &sparse_ids, bool coarse,
                                    PackIndexMap *map, vpack_types::VPackKey_t *key) {
  return PackListedVariables(GetVariablesByFlag(flags, sparse_ids), coarse, map, key);
}

/// All variables
template <typename T>
const VariablePack<T> &
MeshBlockData<T>::PackVariablesImpl(const std::vector<int> &sparse_ids, bool coarse,
                                    PackIndexMap *map, vpack_types::VPackKey_t *key) {
  return PackListedVariables(GetAllVariables(sparse_ids), coarse, map, key);
}

// Get variables with the given names. The given name could either be a full variable
// label or a sparse base name. Optionally only extract sparse fields with a sparse id in
// the given set of sparse ids
template <typename T>
typename MeshBlockData<T>::VarList
MeshBlockData<T>::GetVariablesByName(const std::vector<std::string> &names,
                                     const std::vector<int> &sparse_ids,
                                     const FluxRequest flux) {
  PARTHENON_INSTRUMENT
  typename MeshBlockData<T>::VarList var_list;
  std::unordered_set<int> sparse_ids_set(sparse_ids.begin(), sparse_ids.end());

  for (const auto &name : names) {
    const auto itr = varMap_.find(name);
    if (itr != varMap_.end()) {
      const auto &v = itr->second;
      // this name exists, add it
      const auto &m = v->metadata();
      if ((flux != FluxRequest::Any) && m.IsSet(Metadata::Flux)) continue;
      if (flux == FluxRequest::OnlyFlux) {
        const auto &vf = varMap_.at(m.GetFluxName());
        var_list.Add(vf, sparse_ids_set);
      } else {
        var_list.Add(v, sparse_ids_set);
      }
    } else if ((resolved_packages != nullptr) &&
               (resolved_packages->SparseBaseNamePresent(name))) {
      const auto &sparse_pool = resolved_packages->GetSparsePool(name);

      // add all sparse ids of the pool
      for (const auto iter : sparse_pool.pool()) {
        // this variable must exist, if it doesn't something is very wrong
        const auto &v = varMap_.at(MakeVarLabel(name, iter.first));
        const auto &m = v->metadata();
        if ((flux != FluxRequest::Any) && m.IsSet(Metadata::Flux)) continue;
        if (flux == FluxRequest::OnlyFlux) {
          const auto &vf = varMap_.at(m.GetFluxName());
          var_list.Add(vf, sparse_ids_set);
        } else {
          var_list.Add(v, sparse_ids_set);
        }
      }
    }
  }

  return var_list;
}

// From a given container, extract all variables (and UIDs) whose
// Metadata matchs the all of the given flags (if the list of flags is
// empty, extract all variables), optionally only extracting sparse
// fields with an index from the given list of sparse indices
//
// JMM: This algorithm uses the map from metadata flags to variables
// to accelerate performance.
//
// The cost of this loop scales as O(Nflags * Nvars/flag) In worst
// case, this is linear in number of variables. However, on average,
// the number of vars with a desired flag will be much smaller than
// all vars. So average performance is much better than linear.
template <typename T>
typename MeshBlockData<T>::VarList
MeshBlockData<T>::GetVariablesByFlag(const Metadata::FlagCollection &flags,
                                     const std::vector<int> &sparse_ids,
                                     const FluxRequest flux) {
  PARTHENON_INSTRUMENT

  typename MeshBlockData<T>::VarList var_list;
  std::unordered_set<int> sparse_ids_set(sparse_ids.begin(), sparse_ids.end());

  auto vars = MetadataUtils::GetByFlag<VariableSet<T>>(flags, varMap_, flagsToVars_);

  for (auto &v : vars) {
    const auto &m = v->metadata();
    if ((flux != FluxRequest::Any) && m.IsSet(Metadata::Flux)) continue;
    if (flux == FluxRequest::OnlyFlux) {
      if (!m.IsSet(Metadata::WithFluxes)) {
        PARTHENON_FAIL("Flux of var " + v->label() +
                       " requested, but var does not have fluxes.");
      }
      const auto &vf = varMap_.at(m.GetFluxName());
      var_list.Add(vf, sparse_ids_set);
    } else {
      var_list.Add(v, sparse_ids_set);
    }
  }

  return var_list;
}

template <typename T>
typename MeshBlockData<T>::VarList
MeshBlockData<T>::GetVariablesByUid(const std::vector<Uid_t> &uids,
                                    const FluxRequest flux) {
  PARTHENON_INSTRUMENT
  typename MeshBlockData<T>::VarList var_list;
  for (auto i : uids) {
    auto v = GetVarPtr(i);
    const auto &m = v->metadata();
    if ((flux != FluxRequest::Any) && m.IsSet(Metadata::Flux)) continue;
    if (flux == FluxRequest::OnlyFlux) {
      if (!m.IsSet(Metadata::WithFluxes)) {
        PARTHENON_FAIL("Flux of var " + v->label() +
                       " requested, but var does not have fluxes.");
      }
      const auto &vf = varMap_.at(m.GetFluxName());
      var_list.Add(vf);
    } else {
      var_list.Add(v);
    }
  }
  return var_list;
}

template <typename T>
void MeshBlockData<T>::Remove(const std::string &label) {
  throw std::runtime_error("MeshBlockData<T>::Remove not yet implemented");
}

template <typename T>
void MeshBlockData<T>::Print() {
  std::cout << "Variables are:\n";
  for (auto v : varVector_) {
    std::cout << " cell: " << v->info() << std::endl;
  }
}

template class MeshBlockData<Real>;

} // namespace parthenon
