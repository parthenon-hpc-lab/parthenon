//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

#include "transfer_terms.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

#include "analysis_options.hpp"
#include "mhd_diagnostics.hpp"
#include "parameter_input.hpp"
#include "utils/error_checking.hpp"

namespace energy_transfer {
namespace {

struct Term {
  const char *name;
  char donor, receiver;
  std::vector<std::pair<const char *, double>> forms;
  // Part of the kinetic or magnetic energy equation, and its Elsasser channel
  bool mechanical;
  const char *channel;

  bool Magnetic() const { return donor == 'B' || receiver == 'B'; }
};

const std::vector<Term> &Terms() {
  static const std::vector<Term> terms{
      {"UU", 'W', 'W', {{form::advect_u, -0.5}, {form::conserve_u, -0.5}}, true, ""},
      {"BB", 'B', 'B', {{form::advect_u, -0.5}, {form::conserve_u, -0.5}}, true, ""},
      {"BUT", 'B', 'W', {{form::advect_b, 1.}}, true, ""},
      {"UBTb", 'W', 'B', {{form::conserve_b, 1.}}, true, ""},
      {"BUPbb", 'B', 'W', {{form::magnetic_gradient, 1.}}, true, "magnetic_pressure"},
      {"UBPbb", 'W', 'B', {{form::magnetic_compression, 1.}}, true, "magnetic_pressure"},
      {"PU", 'p', 'W', {{form::pressure_gradient, 1.}}, true, "thermal_pressure"},
      {"FU", 'a', 'W', {{form::forcing, 1.}}, true, "forcing"},
      // The matched internal-energy pair is an alternative donor decomposition of the
      // thermal pressure work, so it is not part of the mechanical total.
      {"SUP", 'S', 'W', {{form::thermal_gradient, 1.}}, false, ""},
      {"USP", 'W', 'S', {{form::thermal_compression, 1.}}, false, ""},
      {"SS", 'S', 'S', {{form::advect_u, -0.5}, {form::conserve_u, -0.5}}, false, ""},
      {"RR", 'r', 'r', {{form::advect_u, -0.5}, {form::conserve_u, -0.5}}, false, ""}};
  return terms;
}

bool Incompressible(const std::string &name) {
  return name == "UU" || name == "BB" || name == "BUT" || name == "UBTb";
}

constexpr std::pair<const char *, const char *> adjoint_forms[]{
    {form::conserve_u, form::advect_u},
    {form::conserve_b, form::advect_b},
    {form::magnetic_compression, form::magnetic_gradient},
    {form::thermal_compression, form::thermal_gradient}};

// The product whose negative transpose equals the given one, or the product itself
ShellProduct Adjoint(const ShellProduct &product) {
  for (const auto &[from, to] : adjoint_forms) {
    for (const std::string suffix : {"", form::deviation})
      if (product.form == from + suffix)
        return {to + suffix, product.receiver, product.donor};
  }
  return product;
}

std::set<std::string> SelectTerms(const std::string &text, const char *block,
                                  const std::set<std::string> &available) {
  std::set<std::string> result;
  std::istringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    token.erase(0, token.find_first_not_of(" \t"));
    token.erase(token.find_last_not_of(" \t") + 1);
    if (token == "all") {
      result = available;
    } else if (token == "incompressible") {
      std::copy_if(available.begin(), available.end(),
                   std::inserter(result, result.end()), Incompressible);
    } else {
      PARTHENON_REQUIRE_THROWS(available.count(token) > 0,
                               std::string(block) + "/terms: '" + token +
                                   "' is unknown or not available for this input");
      result.insert(token);
    }
  }
  PARTHENON_REQUIRE_THROWS(!result.empty(),
                           std::string(block) + "/terms selects no transfer");
  return result;
}

std::set<std::string> AvailableTerms(bool hydro, bool triads, bool has_forcing) {
  std::set<std::string> result;
  for (const auto &term : Terms()) {
    if (hydro && term.Magnetic()) continue;
    // The donors of these terms have no mediator.
    if (triads && (term.donor == 'p' || term.donor == 'a')) continue;
    if (term.donor == 'a' && !has_forcing) continue;
    result.insert(term.name);
  }
  return result;
}

constexpr auto terms_help =
    "Comma-separated transfers, `incompressible` (UU, BB, BUT, UBTb), or `all`";

} // namespace

TransferPlan TransferPlan::Pairs(parthenon::ParameterInput &input,
                                 const MhdDiagnostics &out, bool has_forcing) {
  const auto block = transfers_block;
  const bool hydro = out.IsHydro();
  const auto available = AvailableTerms(hydro, false, has_forcing);
  TransferPlan plan;
  plan.terms_ = SelectTerms(input.GetOrAddString(block, "terms", "all", terms_help),
                            block, available);
  // A selection of terms computes only these unless the input requests more.
  const bool all = plan.terms_ == available;
  plan.elsasser = input.GetOrAddBoolean(
      block, "elsasser", all && !hydro,
      "Transfers of the Elsasser energies. Default: with all terms");
  plan.dissipation = input.GetOrAddBoolean(
      block, "dissipation",
      all || input.GetReal(input_block, "viscosity") > 0 ||
          input.GetReal(input_block, "resistivity") > 0,
      "Shell rates of viscosity, resistivity, and divergence cleaning. Default: with all "
      "terms or a nonzero coefficient");
  const bool legacy_split = input.GetOrAddBoolean(
      block, "legacy_split", all,
      "Product-rule splits of the selected advection terms. Default: with all terms");
  const bool inverse_density = input.GetOrAddBoolean(block, "inverse_density", false);
  plan.pressure_donors = input.GetOrAddBoolean(block, "pressure_donors", false);
  PARTHENON_REQUIRE_THROWS(
      !hydro || !(plan.elsasser || plan.pressure_donors || inverse_density),
      "Hydro analysis cannot use inverse density or Elsasser options");
  PARTHENON_REQUIRE_THROWS(
      !plan.pressure_donors ||
          (plan.elsasser && plan.Selected("BUPbb") && plan.Selected("UBPbb")),
      "theory/transfers/pressure_donors requires elsasser, BUPbb, and UBPbb");

  plan.AddStandard(legacy_split, inverse_density);
  const bool totals = std::all_of(Terms().begin(), Terms().end(), [&](const Term &term) {
    return !term.mechanical || !available.count(term.name) || plan.Selected(term.name);
  });
  if (totals) {
    auto &total = plan.transfers_["mechanical_total"];
    for (const auto &term : Terms())
      if (term.mechanical && plan.Selected(term.name))
        for (const auto &[name, factor] : term.forms)
          Add(total, name, {{term.donor, 1.}}, {{term.receiver, 1.}}, factor);
  }
  if (plan.elsasser) plan.AddElsasser(out, false, totals);
  plan.CollectProducts(true);
  return plan;
}

TransferPlan TransferPlan::Triads(parthenon::ParameterInput &input,
                                  const MhdDiagnostics &out) {
  const auto block = mediators_block;
  TransferPlan plan;
  plan.terms_ = SelectTerms(input.GetOrAddString(block, "terms", "all", terms_help),
                            block, AvailableTerms(out.IsHydro(), true, false));
  plan.elsasser = input.GetOrAddBoolean(block, "elsasser", false);
  PARTHENON_REQUIRE_THROWS(!out.IsHydro() || !plan.elsasser,
                           "Hydro analysis cannot use Elsasser options");
  plan.AddStandard(false, false);
  if (plan.elsasser) plan.AddElsasser(out, true, false);
  plan.CollectProducts(out.mediator_donors.size() + 1 == out.edges.size());
  return plan;
}

void TransferPlan::Add(Expression &sum, const std::string &form, const Weights &donors,
                       const Weights &receivers, double factor) {
  for (const auto &[donor, a] : donors)
    for (const auto &[receiver, b] : receivers)
      sum[{form, donor, receiver}] += factor * a * b;
}

void TransferPlan::AddStandard(bool legacy_split, bool inverse_density) {
  for (const auto &term : Terms()) {
    if (!Selected(term.name)) continue;
    const Weights donor{{term.donor, 1.}}, receiver{{term.receiver, 1.}};
    for (const auto &[name, factor] : term.forms) {
      Add(transfers_[term.name], name, donor, receiver, factor);
      // Only the forms with b or 1/r depend on the inverse density.
      const std::string form = name;
      if (inverse_density && form != form::advect_u && form != form::conserve_u &&
          form != form::forcing)
        Add(transfers_[std::string(term.name) + "_inverse_density"],
            form + form::deviation, donor, receiver, factor);
    }
  }
  if (!legacy_split) return;
  constexpr std::pair<const char *, char> advected[]{{"UU", 'W'}, {"BB", 'B'}};
  for (const auto &[name, field] : advected) {
    if (!Selected(name)) continue;
    auto &split = transfers_[std::string(name) + "_legacy"];
    Add(split, form::advect_u, {{field, 1.}}, {{field, 1.}}, -1.);
    Add(split, form::dilate_u, {{field, 1.}}, {{field, 1.}}, -0.5);
  }
  if (Selected("UBTb")) {
    auto &split = transfers_["UBTb_split"];
    Add(split, form::advect_b, {{'W', 1.}}, {{'B', 1.}}, 1.);
    Add(split, form::dilate_b, {{'W', 1.}}, {{'B', 1.}}, 1.);
  }
}

// With s = +-1 and Z^s = W + s B, the receiver is Z^s/2. The cascade is
// -A_(u - s b) Z^s and the coupling is s M_b Z^-s, with A = (J + D)/2 and M = (D - J)/2.
void TransferPlan::AddElsasser(const MhdDiagnostics &out, bool triads, bool totals) {
  for (const int s : {1, -1}) {
    const std::string stem = s == 1 ? "z_plus_" : "z_minus_";
    const Weights donor{{'W', 1.}, {'B', s}}, other{{'W', 1.}, {'B', -s}};
    const Weights same{{'W', 0.5}, {'B', 0.5 * s}}, opposite{{'W', 0.5}, {'B', -0.5 * s}};
    const auto cascade = [&](Expression &sum, const Weights &receiver) {
      Add(sum, form::advect_u, donor, receiver, -0.5);
      Add(sum, form::conserve_u, donor, receiver, -0.5);
      Add(sum, form::advect_b, donor, receiver, 0.5 * s);
      Add(sum, form::conserve_b, donor, receiver, 0.5 * s);
    };
    const auto coupling = [&](Expression &sum, const Weights &receiver) {
      Add(sum, form::advect_b, other, receiver, -0.5 * s);
      Add(sum, form::conserve_b, other, receiver, 0.5 * s);
    };
    const auto standard = [&](Expression &sum, const Term &term,
                              const Weights &receiver) {
      for (const auto &[name, factor] : term.forms)
        Add(sum, name, {{term.donor, 1.}}, receiver,
            term.receiver == 'W' ? factor : s * factor);
    };
    cascade(transfers_[stem + "cascade"], same);
    coupling(transfers_[stem + "coupling"], same);
    if (triads) continue;

    if (out.formulation == "incompressible") {
      auto &classical = transfers_[stem + "classical"];
      Add(classical, form::advect_u, donor, same, -1.);
      Add(classical, form::advect_b, donor, same, s);
    }
    for (const auto &term : Terms()) {
      const std::string channel = term.channel;
      if (channel.empty() || !Selected(term.name)) continue;
      // The magnetic pressure needs both of its terms.
      if (channel == "magnetic_pressure" && !(Selected("BUPbb") && Selected("UBPbb")))
        continue;
      standard(transfers_[stem + channel], term, same);
    }
    if (totals) {
      auto &total = transfers_[stem + "total"], &mixed = transfers_[stem + "mixed"];
      cascade(total, same);
      coupling(total, same);
      cascade(mixed, opposite);
      coupling(mixed, opposite);
      for (const auto &term : Terms()) {
        if (!term.mechanical || !Selected(term.name)) continue;
        standard(transfers_[stem + "transformed"], term, same);
        if (std::string(term.channel).empty()) continue;
        standard(total, term, same);
        standard(mixed, term, opposite);
      }
    }
    if (pressure_donors) {
      // A single polarity t contributes Z^t_Q/2 to W_Q and t Z^t_Q/2 to B_Q.
      for (const int t : {1, -1}) {
        auto &sum =
            transfers_[stem + "magnetic_pressure_from_" + (t == 1 ? "plus" : "minus")];
        const Weights polarity{{'W', 0.5}, {'B', 0.5 * t}};
        Add(sum, form::magnetic_gradient, polarity, same, t);
        Add(sum, form::magnetic_compression, polarity, same, s);
      }
    }
  }
}

void TransferPlan::CollectProducts(bool all_donors) {
  std::set<ShellProduct> needed;
  for (auto &[name, sum] : transfers_) {
    std::erase_if(sum, [](const auto &item) { return item.second == 0; });
    for (const auto &[product, factor] : sum)
      needed.insert(all_donors ? Adjoint(product) : product);
  }
  products_.assign(needed.begin(), needed.end());
}

int TransferPlan::Find(const std::string &form, char donor, char receiver) const {
  const ShellProduct product{form, donor, receiver};
  const auto it = std::lower_bound(products_.begin(), products_.end(), product);
  return it != products_.end() && *it == product ? it - products_.begin() : -1;
}

bool TransferPlan::Needs(const std::string &form, char donor) const {
  return std::any_of(products_.begin(), products_.end(), [&](const auto &product) {
    return product.form == form && product.donor == donor;
  });
}

bool TransferPlan::Needs(const std::string &form) const {
  return std::any_of(products_.begin(), products_.end(),
                     [&](const auto &product) { return product.form == form; });
}

bool TransferPlan::HasDonor(char field) const {
  return std::any_of(products_.begin(), products_.end(),
                     [&](const auto &product) { return product.donor == field; });
}

bool TransferPlan::Uses(char field) const {
  return HasDonor(field) ||
         std::any_of(products_.begin(), products_.end(),
                     [&](const auto &product) { return product.receiver == field; });
}

TransferPlan::Matrices TransferPlan::Assemble(const Matrices &products, int shells,
                                              int donors) const {
  Matrices result;
  const std::size_t nk = shells, nq = donors;
  for (const auto &[name, sum] : transfers_) {
    auto &values = result[name];
    for (const auto &[product, factor] : sum) {
      const bool computed = Find(product.form, product.donor, product.receiver) >= 0;
      const auto &source = products.at((computed ? product : Adjoint(product)).Name());
      values.resize(source.size());
      for (std::size_t block = 0; block < source.size(); block += nk * nq)
        for (std::size_t k = 0; k < nk; ++k)
          for (std::size_t q = 0; q < nq; ++q)
            values[block + k * nq + q] += computed ? factor * source[block + k * nq + q]
                                                   : -factor * source[block + q * nq + k];
    }
  }
  return result;
}

} // namespace energy_transfer
