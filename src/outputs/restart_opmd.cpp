//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2024-2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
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
//! \file restart_opmd.cpp
//  \brief Restarts a simulation from an OpenPMD output with ADIOS2 backend

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// OpenPMD headers
#include <openPMD/openPMD.hpp>

#include "basic_types.hpp"
#include "interface/params.hpp"
#include "outputs/output_attr.hpp"
#include "outputs/output_parameters.hpp"
#include "outputs/parthenon_opmd.hpp"
#include "outputs/restart.hpp"
#include "outputs/restart_opmd.hpp"
#include "utils/error_checking.hpp"

namespace parthenon {

//----------------------------------------------------------------------------------------
//! \fn void RestartReader::RestartReader(const std::string filename)
//  \brief Opens the restart file and stores appropriate file handle in fh_
RestartReaderOPMD::RestartReaderOPMD(const char *filename) : filename_(filename) {
  // This silly logic is required as the unit tests may or may not define MPI_PARALLEL but
  // are always run in serial.
#ifdef MPI_PARALLEL
  int mpi_initialized;
  PARTHENON_MPI_CHECK(MPI_Initialized(&mpi_initialized));
  if (mpi_initialized) {
    series = openPMD::Series(filename, openPMD::Access::READ_ONLY, MPI_COMM_WORLD);
  } else {
    series = openPMD::Series(filename, openPMD::Access::READ_ONLY);
  }
#else
  series = openPMD::Series(filename, openPMD::Access::READ_ONLY);
#endif
  PARTHENON_REQUIRE_THROWS(
      series.iterations.size() == 1,
      "Parthenon restarts should only contain one iteration/timestep.");
  std::uint64_t idx;
  for (const auto &i : series.iterations) {
    idx = i.first;
  }
  it = std::make_unique<openPMD::Iteration>(series.iterations[idx]);
  // Explicitly open (important for parallel execution)
  it->open();

  format_version_ = GetOutputFormatVersion();
  // Version 1 predates the layout attribute. Keep this fallback until support
  // for those unversioned checkpoints is removed.
  if (!it->containsAttribute("OutputFormatVersion")) {
    format_version_ = 1;
  }
  PARTHENON_REQUIRE_THROWS(
      format_version_ >= 1 && format_version_ <= OpenPMDOutput::OUTPUT_VERSION_FORMAT,
      "Unsupported Parthenon openPMD layout version " + std::to_string(format_version_));
}

int RestartReaderOPMD::GetOutputFormatVersion() const {
  if (it->containsAttribute("OutputFormatVersion")) {
    return it->getAttribute("OutputFormatVersion").get<int>();
  } else {
    return -1;
  }
}

RestartReaderOPMD::SparseInfo RestartReaderOPMD::GetSparseInfo() const {
  SparseInfo info;
  // Only read if data exists. Otherwise return default constructed.
  if (it->containsAttribute("SparseInfo")) {
    auto sinfo_vec = it->getAttribute("SparseInfo").get<std::vector<int8_t>>();
    info.labels = it->getAttribute("SparseFields").get<std::vector<std::string>>();
    info.num_sparse = static_cast<int>(info.labels.size());
    info.num_blocks = sinfo_vec.size() / info.num_sparse;
    info.dealloc_count = it->getAttribute("SparseDeallocCount").get<std::vector<int>>();

    // copy "vector" data to bool pointer for compatiblity between output backends
    info.allocated.reset(new bool[sinfo_vec.size()]);
    for (int i = 0; i < sinfo_vec.size(); i++) {
      info.allocated[i] = sinfo_vec.at(i);
    }
  }

  return info;
}

RestartReaderOPMD::MeshInfo RestartReaderOPMD::GetMeshInfo() const {
  RestartReaderOPMD::MeshInfo mesh_info;
  mesh_info.nbnew = it->getAttribute("NBNew").get<int>();
  mesh_info.nbdel = it->getAttribute("NBDel").get<int>();
  mesh_info.nbtotal = it->getAttribute("NumMeshBlocks").get<int>();
  mesh_info.root_level = it->getAttribute("RootLevel").get<int>();

  mesh_info.block_size = it->getAttribute("MeshBlockSize").get<std::vector<int>>();
  mesh_info.includes_ghost = it->getAttribute("IncludesGhost").get<int>();
  mesh_info.n_ghost = it->getAttribute("NGhost").get<int>();

  mesh_info.grid_dim = it->getAttribute("RootGridDomain").get<std::vector<Real>>();
  mesh_info.lx123 = it->getAttribute("loc.lx123").get<std::vector<int64_t>>();
  mesh_info.level_gid_lid_cnghost_gflag =
      it->getAttribute("loc.level-gid-lid-cnghost-gflag").get<std::vector<int>>();
  mesh_info.derefinement_count =
      it->getAttribute("derefinement_count").get<std::vector<int>>();

  return mesh_info;
}

SimTime RestartReaderOPMD::GetTimeInfo() const {
  SimTime time_info{};

  time_info.time = it->time<Real>();
  time_info.dt = it->dt<Real>();
  time_info.ncycle = it->getAttribute("NCycle").get<int>();

  return time_info;
}
// Gets the counts and offsets for MPI ranks for the meshblocks set
// by the indexrange. Returns the total count on this rank.
std::size_t RestartReaderOPMD::GetSwarmCounts(const std::string &swarm,
                                              const IndexRange &range,
                                              std::vector<std::size_t> &counts,
                                              std::vector<std::size_t> &offsets) {
  // datasets
  auto counts_dset =
      it->particles[swarm].getAttribute("counts").get<std::vector<size_t>>();
  auto offsets_dset =
      it->particles[swarm].getAttribute("offsets").get<std::vector<size_t>>();

  // Read data for requested blocks in range
  counts.resize(range.e - range.s + 1);
  offsets.resize(range.e - range.s + 1);

  std::copy(counts_dset.begin() + range.s, counts_dset.begin() + range.e + 1,
            counts.begin());
  std::copy(offsets_dset.begin() + range.s, offsets_dset.begin() + range.e + 1,
            offsets.begin());

  // Compute total count rank
  std::size_t total_count_on_rank = std::accumulate(counts.begin(), counts.end(), 0);
  return total_count_on_rank;
}

template <typename T>
void RestartReaderOPMD::ReadAllParamsOfType(const std::string &prefix, Params &params) {
  for (const auto &key : params.GetKeys()) {
    using OpenPMDUtils::delim;
    const auto type = params.GetType(key);
    auto mutability = params.GetMutability(key);
    if (type == std::type_index(typeid(T)) && mutability == Params::Mutability::Restart) {
      auto full_path = prefix + delim + key;
      // The '/' is kind of a reserved character in the OpenPMD standard, which results
      // in attribute keys with said character not being exposed.
      // Thus we replace it.
      std::replace(full_path.begin(), full_path.end(), '/', delim[0]);

      try {
        T val;
        if constexpr (::KokkosView<T>) {
          val = params.Get<T>(key);
          RestoreViewAttribute(full_path, val);
        } else if constexpr (is_specialization_of<T, ParArrayGeneric>::value) {
          val = params.Get<T>(key);
          auto &view = val.KokkosView();
          RestoreViewAttribute(full_path, view);
        } else {
          val = it->getAttribute(full_path).get<T>();
        }
        params.Update(key, val);
      } catch (...) {
        // TODO(JMM/PG) Add failed load list of "fail/needs fix" list
        if (Globals::my_rank == 0) {
          std::stringstream ss;
          ss << "Failed to load parameter " << full_path
             << " from the restart file! Using default value." << std::endl;
          PARTHENON_WARN(ss);
        }
      }
    }
  }
}

template <typename... Ts>
void RestartReaderOPMD::ReadAllParamsOfMultipleTypes(const std::string &prefix,
                                                     Params &p) {
  ([&] { ReadAllParamsOfType<Ts>(prefix, p); }(), ...);
}

template <typename T>
void RestartReaderOPMD::ReadAllParams(const std::string &pkg_name, Params &p) {
  ReadAllParamsOfMultipleTypes<PARTHENON_ATTR_VALID_VEC_TYPES(T)>(pkg_name, p);
}
void RestartReaderOPMD::ReadParams(const std::string &pkg_name, Params &p) {
  using OpenPMDUtils::delim;
  const auto prefix = "Params" + delim + pkg_name;
  ReadAllParams<int32_t>(prefix, p);
  ReadAllParams<int64_t>(prefix, p);
  ReadAllParams<uint32_t>(prefix, p);
  ReadAllParams<uint64_t>(prefix, p);
  ReadAllParams<float>(prefix, p);
  ReadAllParams<double>(prefix, p);

  // strings (not supported in Kokkos Views)
  ReadAllParamsOfType<std::string>(prefix, p);
  ReadAllParamsOfType<std::vector<std::string>>(prefix, p);
  // TODO(pgrete) same as for the writing. fix vec of bool
  ReadAllParamsOfType<bool>(prefix, p);
}

bool RestartReaderOPMD::FieldExists(const OutputUtils::VarInfo &field, const Mesh &mesh,
                                    const SparseInfo &sparse_info,
                                    int sparse_index) const {
  if (format_version_ < 3)
    return RestartReader::FieldExists(field, mesh, sparse_info, sparse_index);
  if (field.is_sparse) {
    // The global allocation table tells us whether an absent sparse record is
    // expected. If any block needs this field, ReadBlocks checks its exact path.
    for (int block = 0; block < sparse_info.num_blocks; ++block) {
      if (sparse_info.IsAllocated(block, sparse_index)) return true;
    }
    return false;
  }
  const int max_level = mesh.GetCurrentLevel() - mesh.GetRootLevel();
  for (int level = 0; level <= max_level; ++level) {
    for (const auto te : field.topological_elements) {
      for (int i = 0; i < field.num_components; ++i) {
        const auto [record, component] = OpenPMDUtils::GetMeshRecordAndComponentNames(
            field, te, i, level, format_version_);
        if (it->meshes.contains(record)) return true;
      }
    }
  }
  return false;
}

bool RestartReaderOPMD::SwarmValueExists(const std::string &swarm,
                                         const std::string &value,
                                         const Metadata &metadata,
                                         int num_components) const {
  if (format_version_ < 3) {
    return RestartReader::SwarmValueExists(swarm, value, metadata, num_components);
  }
  auto species = it->particles[swarm];
  for (int i = 0; i < num_components; ++i) {
    const auto [record, component] = OpenPMDUtils::GetParticleRecordAndComponentNames(
        value, metadata.Shape().size(), i, num_components, metadata, format_version_);
    if (species.contains(record) && species[record].contains(component)) return true;
  }
  return false;
}

void RestartReaderOPMD::ReadBlocks(const std::string &var_name, IndexRange block_range,
                                   const OutputUtils::VarInfo &vinfo,
                                   std::vector<Real> &data_vec, Mesh *pm,
                                   const SparseInfo &sparse_info,
                                   int sparse_index) const {
  int64_t comp_offset = 0; // offset data_vector to store component data
  const bool block_local = format_version_ == 3 && vinfo.where == Metadata::None;
  for (auto &pmb : pm->block_list) {
    if (format_version_ == 3 && vinfo.is_sparse &&
        !sparse_info.IsAllocated(pmb->gid, sparse_index)) {
      // Leave space for the block in the unpack buffer without reading holes in
      // the level dataset. In v3 an entirely unallocated level has no record.
      const auto domain = HasGhost() ? IndexDomain::entire : IndexDomain::interior;
      comp_offset += vinfo.FillSize(domain, BlockdataIsPadded());
      continue;
    }
    const auto level = block_local ? 0 : pmb->loc.level() - pm->GetRootLevel();

    for (const auto &te : vinfo.topological_elements) {
      int comp_idx = 0; // used in label for non-vector variables
      const auto &Nt = vinfo.GetDim(6);
      const auto &Nu = vinfo.GetDim(5);
      const auto &Nv = vinfo.GetDim(4);
      // loop over all components
      for (int t = 0; t < Nt; ++t) {
        for (int u = 0; u < Nu; ++u) {
          for (int v = 0; v < Nv; ++v) {
            // Get the correct record (using format version detected from file)
            const auto [record_name, comp_name] =
                OpenPMDUtils::GetMeshRecordAndComponentNames(vinfo, te, comp_idx, level,
                                                             format_version_);

            PARTHENON_REQUIRE_THROWS(it->meshes.contains(record_name),
                                     "Missing mesh record '" + record_name +
                                         "' in restart file.");
            auto mesh_record = it->meshes[record_name];
            PARTHENON_REQUIRE_THROWS(mesh_record.contains(comp_name),
                                     "Missing component'" + comp_name +
                                         "' in mesh record '" + record_name +
                                         "' of restart file.");
            auto mesh_comp = mesh_record[comp_name];

            // Restarting from coarsened output not supported at the moment
            const int coarsening_factor = 1;
            const auto [chunk_offset, chunk_extent] =
                block_local
                    ? std::make_tuple(
                          openPMD::Offset{static_cast<std::uint64_t>(pmb->gid), 0},
                          OpenPMDUtils::GetBlockLocalExtent(vinfo))
                    : OpenPMDUtils::GetChunkOffsetAndExtent(
                          pm, pmb, te, coarsening_factor, DumpOutputMode::Restart);
            const auto chunk_size =
                std::accumulate(chunk_extent.cbegin(), chunk_extent.cend(),
                                std::uint64_t{1}, std::multiplies<std::uint64_t>{});
            // Legacy checkpoints used spatial extents even for block-local
            // arrays. Reject a mismatch before reading into the unpack buffer.
            if (!block_local && vinfo.where == Metadata::None) {
              PARTHENON_REQUIRE_THROWS(chunk_size ==
                                           OpenPMDUtils::GetBlockLocalExtent(vinfo)[1],
                                       "Legacy openPMD checkpoint has incompatible "
                                       "extents for block-local field '" +
                                           vinfo.label + "'");
            }
            mesh_comp.loadChunkRaw(&data_vec[comp_offset], chunk_offset, chunk_extent);
            comp_offset += chunk_size;
            comp_idx += 1;
          }
        }
      } // loop over components
    } // loop over topological elements
  } // loop over blocks

  // Now actually read the registered chunks form disk
  it->seriesFlush();
}

} // namespace parthenon
