#ifndef EXAMPLE_ENERGY_TRANSFER_MHD_LOCAL_SPECTRA_HPP_
#define EXAMPLE_ENERGY_TRANSFER_MHD_LOCAL_SPECTRA_HPP_

#include "mhd_snapshot_diagnostics.hpp"

namespace energy_transfer {

// Sum squared, spatially tapered Fourier coefficients in the frame of the
// weighted mean field of each window. Window starts are global mesh indices.
AnalysisCheckpoint::Values LocalSpectra(const SpectralOperators &ops,
                                        const SnapshotFields &fields, int window,
                                        int bins, double bin_width, double rho0,
                                        double field_floor, double min_coherence,
                                        AnalysisCheckpoint &checkpoint);

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_MHD_LOCAL_SPECTRA_HPP_
