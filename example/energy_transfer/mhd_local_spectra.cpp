#include "mhd_local_spectra.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include "basic_types.hpp"
#include "globals.hpp"

namespace energy_transfer {
namespace {

using parthenon::Box3D;
using parthenon::FFTManager;
using Index = Kokkos::Array<int, 3>;
using RealFields = Kokkos::Array<Field, 3>;

constexpr int components = 9;
constexpr int spectrum_moments = 7;
constexpr int window_moments = 7;
constexpr int shards = 32;

KOKKOS_INLINE_FUNCTION
std::size_t Volume(const Box3D &box) {
  return std::size_t(box.size[0]) * box.size[1] * box.size[2];
}

KOKKOS_INLINE_FUNCTION
Index Cell(const Box3D &box, std::size_t i) {
  return {int(i % box.size[0]) + box.low[0],
          int(i / box.size[0] % box.size[1]) + box.low[1],
          int(i / (std::size_t(box.size[0]) * box.size[1])) + box.low[2]};
}

KOKKOS_INLINE_FUNCTION
bool Contains(const Box3D &box, const Index &cell) {
  return cell[0] >= box.low[0] && cell[0] <= box.high[0] && cell[1] >= box.low[1] &&
         cell[1] <= box.high[1] && cell[2] >= box.low[2] && cell[2] <= box.high[2];
}

KOKKOS_INLINE_FUNCTION
std::size_t Flat(const Box3D &box, const Index &cell) {
  return ((std::size_t(cell[2] - box.low[2]) * box.size[1] + cell[1] - box.low[1]) *
          box.size[0]) +
         cell[0] - box.low[0];
}

// A window is owned by the rank containing its first cell. The starts are on
// the same lattice for every MPI decomposition.
Box3D Starts(const Box3D &cells, int hop) {
  Box3D starts{};
  for (int d = 0; d < 3; ++d) {
    starts.low[d] = (cells.low[d] + hop - 1) / hop;
    starts.high[d] = cells.high[d] / hop;
    starts.size[d] = starts.high[d] - starts.low[d] + 1;
  }
  return starts;
}

struct HaloBrick {
  Box3D box; // Intersection in the destination's unwrapped coordinates.
  Index shift;
  std::size_t offset;
};

struct HaloLayout {
  std::vector<std::vector<HaloBrick>> peers;
  std::size_t size = 0;
};

// Both peers form the same ordered set of intersections with the requested
// window footprint. A bit in image selects the periodic image along that axis.
void Intersect(HaloLayout &layout, int peer, const Box3D &source, const Box3D &starts,
               int side, int window) {
  if (Volume(starts) == 0) return;
  const auto hop = window / 2;
  for (int image = 0; image < 8; ++image) {
    HaloBrick brick{{}, {}, layout.size};
    for (int d = 0; d < 3; ++d) {
      auto &b = brick.box;
      const auto shift = ((image >> d) & 1) * side;
      brick.shift[d] = shift;
      b.low[d] = std::max(starts.low[d] * hop, source.low[d] + shift);
      b.high[d] = std::min(starts.high[d] * hop + window - 1, source.high[d] + shift);
      b.size[d] = std::max(0, b.high[d] - b.low[d] + 1);
    }
    const auto points = Volume(brick.box);
    if (points > 0) {
      layout.peers[peer].push_back(brick);
      layout.size += components * points;
    }
  }
}

struct WindowHalo {
  Field values;
  Kokkos::View<HaloBrick *> bricks;
};

WindowHalo ExchangeHalo(const RealFields &fields, const Box3D &local, const Box3D &starts,
                        int side, int window) {
  const int rank = parthenon::Globals::my_rank, ranks = parthenon::Globals::nranks;
  std::array<int, 6> bounds{local.low[0],  local.low[1],  local.low[2],
                            local.high[0], local.high[1], local.high[2]};
  std::vector<std::array<int, 6>> boxes(ranks);
  PARTHENON_MPI_CHECK(MPI_Allgather(bounds.data(), bounds.size(), MPI_INT, boxes.data(),
                                    bounds.size(), MPI_INT, MPI_COMM_WORLD));
  HaloLayout send{std::vector<std::vector<HaloBrick>>(ranks)};
  HaloLayout receive{std::vector<std::vector<HaloBrick>>(ranks)};
  for (int peer = 0; peer < ranks; ++peer) {
    if (peer == rank) continue;
    Box3D other{};
    for (int d = 0; d < 3; ++d) {
      other.low[d] = boxes[peer][d];
      other.high[d] = boxes[peer][3 + d];
      other.size[d] = other.high[d] - other.low[d] + 1;
    }
    Intersect(send, peer, local, Starts(other, window / 2), side, window);
    Intersect(receive, peer, other, starts, side, window);
  }

  const auto nr = Volume(local);
  Field packed("local spectrum outgoing halo", send.size);
  for (const auto &bricks : send.peers) {
    for (const auto &brick : bricks) {
      const auto points = Volume(brick.box);
      Kokkos::parallel_for(
          "Pack local spectrum halo", Policy(0, points), KOKKOS_LAMBDA(std::size_t i) {
            auto cell = Cell(brick.box, i);
            for (int d = 0; d < 3; ++d)
              cell[d] -= brick.shift[d];
            const auto idx = Flat(local, cell);
            for (int c = 0; c < components; ++c)
              packed(brick.offset + c * points + i) = fields[c / 3](idx + (c % 3) * nr);
          });
    }
  }
  WindowHalo halo;
  halo.values = Field("local spectrum incoming halo", receive.size);
  auto outgoing = packed.GetHostMirrorAndCopy();
  auto incoming = halo.values.GetHostMirror();
  std::vector<MPI_Request> requests;
  // Post receives first. Messages carry cells, with chunks for MPI's int count.
  const auto exchange = [&](const HaloLayout &layout, Real *base, bool recv) {
    const auto type = MPI_PARTHENON_REAL;
    constexpr auto max_count = std::numeric_limits<int>::max();
    for (int peer = 0; peer < ranks; ++peer) {
      const auto &bricks = layout.peers[peer];
      if (bricks.empty()) continue;
      const auto &last = bricks.back();
      const auto end = last.offset + components * Volume(last.box);
      for (auto begin = bricks.front().offset; begin < end;) {
        const int count = std::min<std::size_t>(max_count, end - begin);
        requests.push_back(MPI_REQUEST_NULL);
        if (recv)
          PARTHENON_MPI_CHECK(MPI_Irecv(base + begin, count, type, peer, 0,
                                        MPI_COMM_WORLD, &requests.back()));
        else
          PARTHENON_MPI_CHECK(MPI_Isend(base + begin, count, type, peer, 0,
                                        MPI_COMM_WORLD, &requests.back()));
        begin += count;
      }
    }
  };
  exchange(receive, incoming.data(), true);
  exchange(send, outgoing.data(), false);
  if (!requests.empty())
    PARTHENON_MPI_CHECK(
        MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE));
  Kokkos::deep_copy(halo.values, incoming);

  std::vector<HaloBrick> bricks;
  for (const auto &peer : receive.peers)
    bricks.insert(bricks.end(), peer.begin(), peer.end());
  halo.bricks = Kokkos::View<HaloBrick *>("local spectrum halo boxes", bricks.size());
  auto host_bricks = Kokkos::create_mirror_view(halo.bricks);
  std::copy(bricks.begin(), bricks.end(), host_bricks.data());
  Kokkos::deep_copy(halo.bricks, host_bricks);
  return halo;
}

struct Guide {
  Kokkos::Array<double, 3> axis{};
  bool usable = false;
};

struct Taper {
  int window;

  KOKKOS_INLINE_FUNCTION
  double operator()(const Index &cell) const {
    double weight = 1;
    for (int d = 0; d < 3; ++d)
      weight *= Kokkos::sin(M_PI * (cell[d] + 0.5) / window);
    return weight;
  }
};

struct Power {
  double uu = 0, ww = 0, bb = 0, plus = 0, minus = 0, cross = 0;

  KOKKOS_INLINE_FUNCTION
  void Add(Kokkos::complex<double> u, Kokkos::complex<double> b,
           Kokkos::complex<double> w, double inverse_ref_rho) {
    const auto alfven = b * inverse_ref_rho;
    uu += Kokkos::norm(u);
    ww += Kokkos::norm(w);
    bb += Kokkos::norm(b);
    plus += Kokkos::norm(u + alfven);
    minus += Kokkos::norm(u - alfven);
    cross += u.real() * alfven.real() + u.imag() * alfven.imag();
  }

  KOKKOS_INLINE_FUNCTION
  Kokkos::Array<double, spectrum_moments> Moments(double rho0) const {
    return {uu,   0.5 * ww, 0.5 * bb, 0.25 * plus, 0.25 * minus, 0.5 * (uu - bb / rho0),
            cross};
  }
};

KOKKOS_INLINE_FUNCTION
int Bin(double mode, double width, int count) {
  // Avoid placing exactly axial modes on the wrong side of an integer bin
  // boundary due to rounding in the normalization of the guide.
  const double index = mode / width;
  constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();
  return Kokkos::min(count - 1, int(index + roundoff * Kokkos::max(1., index)));
}

} // namespace

AnalysisCheckpoint::Values LocalSpectra(const SpectralOperators &ops,
                                        const SnapshotFields &fields, int window,
                                        int bins, double bin_width, double rho0,
                                        double field_floor, double min_coherence,
                                        AnalysisCheckpoint &checkpoint) {
  const auto local = ops.geometry.grid.real_box;
  const auto side = ops.geometry.grid.nx1;
  const auto starts = Starts(local, window / 2);
  const auto windows = Volume(starts);
  const RealFields real_fields{fields.velocity, fields.magnetic, fields.weighted};
  auto halo = ExchangeHalo(real_fields, local, starts, side, window);
  const auto nr = ops.nr;

  // Directional rows followed by unresolved-guide and Nyquist radial bins.
  const int directional_rows = bins * bins;
  using Histogram = Kokkos::View<double ***, Kokkos::LayoutRight>;
  Histogram histogram("windowed local spectra", directional_rows + 2 * bins, shards,
                      spectrum_moments);
  Kokkos::View<double *> coverage("local spectrum window statistics", window_moments);
  Kokkos::View<double *> mean_power("local spectrum window mean power", spectrum_moments);
  if (windows > 0) {
    const Box3D in{
        {0, 0, 0}, {window - 1, window - 1, window - 1}, {window, window, window}};
    const auto points = Volume(in);
    // Keep the batched transforms bounded independently of the global grid.
    // Larger windows still fit into the minimum batch of one window.
    const std::size_t batch =
        std::min(windows, std::max(std::size_t{1},
                                   (std::size_t{1} << 21) / (components * points)));
    FFTManager fft(window, batch * components);
    const auto ft = fft.GetKernelHelper();
    const auto modes = fft.size_fourier_space_box();
    Field input("local spectrum tapered batch", batch * components * points);
    FourierField spectral("local spectrum Fourier batch", batch * components * modes);
    Kokkos::View<Guide *> guides("local spectrum window axes", batch);
    Kokkos::View<double *[components]> means("local spectrum weighted window means",
                                             batch);
    const auto bricks = halo.bricks;
    const auto ghosts = halo.values;
    const Taper taper{window};
    const int hop = window / 2;
    const double mean_weight = 8. / points;
    const auto scale = double(side) / window;
    const auto volume_fraction = 1. / (scale * scale * scale);
    const auto inverse_ref_rho = 1. / std::sqrt(rho0);
    using Teams = Kokkos::TeamPolicy<>;
    for (std::size_t first = 0; first < windows; first += batch) {
      const auto count = std::min(batch, windows - first);
      if (parthenon::Globals::my_rank == 0)
        checkpoint.Report("Local spectrum on rank 0: processed " + std::to_string(first) +
                          "/" + std::to_string(windows) + " windows");
      Kokkos::parallel_for(
          "Gather local FFT windows", Policy(0, count * points),
          KOKKOS_LAMBDA(std::size_t j) {
            const auto tile = j / points;
            const auto i = j % points;
            const auto start = Cell(starts, first + tile);
            const auto inner = Cell(in, i);
            Index cell, wrapped;
            for (int d = 0; d < 3; ++d) {
              cell[d] = start[d] * hop + inner[d];
              wrapped[d] = cell[d] < side ? cell[d] : cell[d] - side;
            }
            const auto dst = tile * components * points + i;
            if (Contains(local, wrapped)) {
              const auto src = Flat(local, wrapped);
              for (int c = 0; c < components; ++c)
                input(dst + c * points) = real_fields[c / 3](src + (c % 3) * nr);
            } else {
              for (std::size_t b = 0; b < bricks.extent(0); ++b) {
                if (!Contains(bricks(b).box, cell)) continue;
                const auto &brick = bricks(b);
                const auto offset = brick.offset + Flat(brick.box, cell);
                const auto n = Volume(brick.box);
                for (int c = 0; c < components; ++c)
                  input(dst + c * points) = ghosts(offset + c * n);
                return;
              }
              Kokkos::abort("Missing local spectrum window halo cell");
            }
          });

      Kokkos::parallel_for(
          "Measure local FFT window means", Teams(count * components, Kokkos::AUTO),
          KOKKOS_LAMBDA(const Teams::member_type &team) {
            const auto component = team.league_rank();
            const auto start = std::size_t(component) * points;
            double sum = 0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, points),
                [&](const std::size_t i, double &sum) {
                  const auto w = taper(Cell(in, i));
                  sum += w * w * input(start + i);
                },
                sum);
            Kokkos::single(Kokkos::PerTeam(team), [&] {
              means(component / components, component % components) = mean_weight * sum;
            });
          });

      Kokkos::parallel_for(
          "Measure local FFT window guide coherence and removed power",
          Teams(count, Kokkos::AUTO), KOKKOS_LAMBDA(const Teams::member_type &team) {
            const auto tile = team.league_rank();
            const auto start = (std::size_t(tile) * components + 3) * points;
            double power = 0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, points),
                [&](const std::size_t i, double &power) {
                  const auto w = taper(Cell(in, i));
                  const double bx = input(start + i), by = input(start + points + i);
                  const double bz = input(start + 2 * points + i);
                  power += w * w * (bx * bx + by * by + bz * bz);
                },
                power);
            Kokkos::single(Kokkos::PerTeam(team), [&] {
              const auto x = means(tile, 3), y = means(tile, 4), z = means(tile, 5);
              const auto mean2 = x * x + y * y + z * z;
              const auto guide = Kokkos::sqrt(mean2);
              const auto magnetic_power = power * mean_weight;
              const auto coherence = magnetic_power > 0 ? mean2 / magnetic_power : 0.;
              const bool strong = guide > field_floor;
              const bool usable = strong && coherence >= min_coherence;
              guides(tile) = Guide{};
              if (usable) {
                const auto inverse_norm = 1. / guide;
                guides(tile) = {{x * inverse_norm, y * inverse_norm, z * inverse_norm},
                                true};
              }
              const double result[]{
                  1.,    double(usable), double(!strong), double(strong && !usable),
                  guide, magnetic_power, coherence};
              for (int c = 0; c < window_moments; ++c)
                Kokkos::atomic_add(&coverage(c), result[c]);

              Power mean;
              for (int c = 0; c < 3; ++c)
                mean.Add(means(tile, c), means(tile, c + 3), means(tile, c + 6),
                         inverse_ref_rho);
              const auto moments = mean.Moments(rho0);
              for (int c = 0; c < spectrum_moments; ++c)
                Kokkos::atomic_add(&mean_power(c), (volume_fraction / 8.) * moments[c]);
            });
          });
      Kokkos::parallel_for(
          "Subtract weighted window means and taper", Policy(0, count * points),
          KOKKOS_LAMBDA(std::size_t j) {
            const auto tile = j / points;
            const auto i = j % points;
            const auto weight = taper(Cell(in, i));
            const auto start = tile * components * points + i;
            for (int c = 0; c < components; ++c) {
              auto &value = input(start + c * points);
              value = weight * (static_cast<double>(value) - means(tile, c));
            }
          });
      Kokkos::fence();
      fft.ForwardBatch(count * components, input.data(), spectral.data());
      Kokkos::fence();

      Kokkos::parallel_for(
          "Bin local parallel and perpendicular Fourier power", Policy(0, count * modes),
          KOKKOS_LAMBDA(std::size_t j) {
            const auto tile = j / modes;
            const auto i = j % modes;
            const auto p = Cell(ft.fourier_box, i);
            const auto mode = ft.Wavevector(p[2], p[1], p[0]);
            const double x = mode[2] * scale, y = mode[1] * scale, z = mode[0] * scale;
            const auto radius2 = x * x + y * y + z * z;
            const auto radius = Kokkos::sqrt(radius2);
            const auto direction = guides(tile);
            const bool nyquist = 2 * Kokkos::abs(mode[0]) == window ||
                                 2 * Kokkos::abs(mode[1]) == window || 2 * p[0] == window;
            int bin;
            if (nyquist || !direction.usable) {
              bin =
                  directional_rows + (nyquist ? bins : 0) + Bin(radius, bin_width, bins);
            } else {
              const auto axis = direction.axis;
              const auto par = Kokkos::abs(x * axis[0] + y * axis[1] + z * axis[2]);
              const auto perp = Kokkos::sqrt(Kokkos::max(0., radius2 - par * par));
              bin = Bin(par, bin_width, bins) * bins + Bin(perp, bin_width, bins);
            }

            const auto start = tile * components * modes + i;
            Power power;
            for (int c = 0; c < 3; ++c) {
              const auto u = spectral(start + c * modes);
              const auto b = spectral(start + (c + 3) * modes);
              const auto w = spectral(start + (c + 6) * modes);
              power.Add({u.real(), u.imag()}, {b.real(), b.imag()}, {w.real(), w.imag()},
                        inverse_ref_rho);
            }
            const auto weight =
                volume_fraction * (p[0] == 0 || p[0] * 2 == window ? 1. : 2.);
            const auto values = power.Moments(rho0);
            for (int c = 0; c < spectrum_moments; ++c)
              Kokkos::atomic_add(&histogram(bin, (j / 32) % shards, c),
                                 weight * values[c]);
          });
    }
  }

  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, histogram);
  const auto host_coverage =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, coverage);
  std::vector<double> results((directional_rows + 2 * bins) * spectrum_moments);
  for (std::size_t row = 0; row < host.extent(0); ++row)
    for (int shard = 0; shard < shards; ++shard)
      for (int c = 0; c < spectrum_moments; ++c)
        results[row * spectrum_moments + c] += host(row, shard, c);
  std::vector<double> statistics(host_coverage.data(),
                                 host_coverage.data() + window_moments);
  const auto host_mean =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mean_power);
  std::vector<double> means(host_mean.data(), host_mean.data() + spectrum_moments);
  Sum(results.data(), results.size());
  Sum(statistics.data(), statistics.size());
  Sum(means.data(), means.size());
  const auto unassigned = results.begin() + directional_rows * spectrum_moments;
  const auto nyquist = unassigned + bins * spectrum_moments;
  AnalysisCheckpoint::Values values;
  values.emplace("local_frame_spectra", std::vector<double>(results.begin(), unassigned));
  values.emplace("local_unassigned_spectra", std::vector<double>(unassigned, nyquist));
  values.emplace("local_nyquist_spectra", std::vector<double>(nyquist, results.end()));
  values.emplace("local_mean_power", std::move(means));
  values.emplace("local_window_moments", std::move(statistics));
  return values;
}

} // namespace energy_transfer
