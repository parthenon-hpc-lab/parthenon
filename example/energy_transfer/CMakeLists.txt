#=========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2023-2025 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
#=========================================================================================

# This file was made in part with generative AI.

get_property(DRIVER_LIST GLOBAL PROPERTY DRIVERS_USED_IN_TESTS)
if(NOT PARTHENON_DISABLE_EXAMPLES)
  add_executable(
      energy-transfer
          energy_transfer_driver.cpp
          energy_transfer_driver.hpp
          analysis_checkpoint.cpp
          analysis_checkpoint.hpp
          analysis_options.cpp
          analysis_options.hpp
          analysis_records.cpp
          mhd_diagnostics.cpp
          mhd_diagnostics.hpp
          mhd_snapshot_diagnostics.cpp
          mhd_local_spectra.cpp
          mhd_local_spectra.hpp
          mhd_snapshot_diagnostics.hpp
          mhd_spectral.hpp
          transfer_terms.cpp
          transfer_terms.hpp
  )
  # Include local edits to the analysis and its FFT implementation in restart identity.
  get_target_property(analysis_sources energy-transfer SOURCES)
  list(APPEND analysis_sources ../../src/utils/fft_manager.cpp ../../src/utils/fft_manager.hpp)
  set(analysis_source_hashes "")
  foreach(source IN LISTS analysis_sources)
    set(path "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" source_hash)
    string(APPEND analysis_source_hashes "${source_hash}")
  endforeach()
  string(SHA256 analysis_source_hash "${analysis_source_hashes}")
  set_source_files_properties(analysis_checkpoint.cpp PROPERTIES
      COMPILE_DEFINITIONS "ENERGY_TRANSFER_SOURCE_HASH=\"${analysis_source_hash}\"")
  find_package(ADIOS2 REQUIRED COMPONENTS CXX MPI)
  target_link_libraries(energy-transfer PRIVATE Parthenon::parthenon adios2::cxx_mpi MPI::MPI_CXX)

  if(PARTHENON_ENABLE_TESTING AND PARTHENON_ENABLE_REGRESSION_TESTS)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy, adios2, openpmd_api"
                    RESULT_VARIABLE test_python_status OUTPUT_QUIET ERROR_QUIET)
    if(test_python_status EQUAL 0)
      foreach(test IN ITEMS flux mhd spectra checkpoint snapshot_diagnostics local_spectra state_joint
                   pair_statistics dealiasing dissipation)
        set(test_args ${CMAKE_CURRENT_SOURCE_DIR}/test_${test}.py $<TARGET_FILE:energy-transfer>)
        if(PARTHENON_SINGLE_PRECISION)
          list(APPEND test_args --single)
        endif()
        add_test(NAME energy_transfer_${test} COMMAND ${Python3_EXECUTABLE} ${test_args})
        set_tests_properties(energy_transfer_${test} PROPERTIES
          LABELS "regression;energy_transfer"
          ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
      endforeach()
    else()
      message(STATUS "Skipping energy transfer tests: requires numpy, adios2, openpmd_api")
    endif()
  endif()
endif()
