//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

#ifndef EXAMPLE_ENERGY_TRANSFER_TRANSFER_TERMS_HPP_
#define EXAMPLE_ENERGY_TRANSFER_TRANSFER_TERMS_HPP_

#include <compare>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace parthenon {
class ParameterInput;
}

namespace energy_transfer {

struct MhdDiagnostics;

// Operators on a donor field X, with b = B/sqrt(rho) and g = (gamma - 1)/2. With the
// suffix `deviation`, 1/sqrt(rho) - 1/sqrt(<rho>) replaces 1/sqrt(rho).
namespace form {
inline constexpr auto advect_u = "advect_u";                         // (u.grad) X
inline constexpr auto advect_b = "advect_b";                         // (b.grad) X
inline constexpr auto conserve_u = "conserve_u";                     // div(u X)
inline constexpr auto conserve_b = "conserve_b";                     // div(b X)
inline constexpr auto dilate_u = "dilate_u";                         // X div(u)
inline constexpr auto dilate_b = "dilate_b";                         // X div(b)
inline constexpr auto magnetic_gradient = "magnetic_gradient";       // -grad(B.X)/2r
inline constexpr auto magnetic_compression = "magnetic_compression"; // -B div(X/r)/2
inline constexpr auto thermal_gradient = "thermal_gradient";         // -grad(g S X)/r
inline constexpr auto thermal_compression = "thermal_compression";   // -g S div(X/r)
inline constexpr auto pressure_gradient = "pressure_gradient";       // -grad(X)/r
inline constexpr auto forcing = "forcing";                           // r X
inline constexpr auto deviation = "_deviation";
} // namespace form

// Contraction <receiver_K, form(donor_Q)> for all receiver shells K. The fields are
// W = r u, B, S = sqrt(2 p/(gamma - 1)), r = sqrt(rho), p, and the acceleration a.
struct ShellProduct {
  std::string form;
  char donor, receiver;
  auto operator<=>(const ShellProduct &) const = default;
  std::string Name() const { return form + "/" + donor + receiver; }
};

// Every exported transfer is a linear combination of shell products. The plan collects
// the products that the selected transfers need.
//
// The discrete derivative is skew-adjoint. If all shells are donors, the products of the
// conservative and compressive forms thus follow from the transpose of the advective and
// gradient forms, e.g., <Y_K, div(v X_Q)> = -<X_Q, (v.grad) Y_K>.
class TransferPlan {
 public:
  using Matrices = std::map<std::string, std::vector<double>>;

  TransferPlan() = default;
  static TransferPlan Pairs(parthenon::ParameterInput &input, const MhdDiagnostics &out,
                            bool has_forcing);
  static TransferPlan Triads(parthenon::ParameterInput &input, const MhdDiagnostics &out);

  const std::vector<ShellProduct> &Products() const { return products_; }
  // Index of a product or -1
  int Find(const std::string &form, char donor, char receiver) const;
  bool Needs(const std::string &form, char donor) const;
  bool Needs(const std::string &form) const;
  bool HasDonor(char field) const;
  bool Uses(char field) const;
  bool Selected(const std::string &term) const { return terms_.count(term) > 0; }

  // Combine products, stored as [mediator][receiver][donor], to the transfers.
  Matrices Assemble(const Matrices &products, int shells, int donors) const;

  bool dissipation = false;
  bool pressure_donors = false;
  bool elsasser = false;

 private:
  using Expression = std::map<ShellProduct, double>;
  using Weights = std::vector<std::pair<char, double>>;
  static void Add(Expression &sum, const std::string &form, const Weights &donors,
                  const Weights &receivers, double factor);
  void AddStandard(bool legacy_split, bool inverse_density);
  void AddElsasser(const MhdDiagnostics &out, bool triads, bool totals);
  void CollectProducts(bool all_donors);

  std::set<std::string> terms_;
  std::map<std::string, Expression> transfers_;
  std::vector<ShellProduct> products_;
};

} // namespace energy_transfer
#endif // EXAMPLE_ENERGY_TRANSFER_TRANSFER_TERMS_HPP_
