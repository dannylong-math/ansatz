// Compares solving for the temperature of many points in batches of Simd and one after the other.
//
//   temperature_O3_native            times and iterations, as Markdown tables
//   temperature_O3_native --check    only checks that all ways find the right temperatures
//
// In a batch, all lanes wait for the one that needs the most iterations.
#include "timing.hpp"

#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <ansatz/eos/peng_robinson.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/random.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/bracketed.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "../tests/eos/nasa_7_reference.hpp"
#include "../tests/eos/nasa_9_reference.hpp"

namespace {

using namespace ansatz::benchmarks;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace nonlin = ansatz::nonlin;
using ansatz::linalg::SmallVector;

constexpr eos::TemperatureRange range{.lower = 300, .upper = 3500};

// Many, as the processor could learn by heart how many iterations each of a few points needs.
constexpr std::size_t point_count = 1024;

// How the states and the guesses of the points differ.
struct States {
  std::string_view name;
  bool random;              // neighbors have nothing in common, instead of nearly the same state
  double coldest;           // [K]
  double hottest;           // [K]
  double guess_error;       // largest error of the guesses, as a fraction of the temperature
  std::size_t poor_guesses; // one of so many points has the guess below, 0 for none
  double poor_guess;        // [K]
};

template <class T> struct Points {
  std::array<std::vector<T>, 3> rho; // [mol/m^3]
  std::vector<T> energy;             // [J/m^3]
  std::vector<T> guess;              // [K]
  std::vector<double> solution;      // [K]
};

double random_between_0_and_1(std::uint64_t seed, std::size_t i) {
  return (ansatz::linalg::detail::random_number(ansatz::linalg::detail::random_seed(seed, 0), i) +
          1) /
         2;
}

// `densest` is the largest concentration of a species [mol/m^3].
template <class T, class Fluid>
Points<T> make_points(const Fluid& fluid, const States& states, double densest) {
  Points<T> points;
  for (std::size_t i = 0; i < point_count; ++i) {
    // From 0 to 1: random numbers, or one wave over all points.
    const auto vary = [&](std::uint64_t seed) {
      if (states.random) return random_between_0_and_1(seed, i);
      const double angle = static_cast<double>(i) / point_count + static_cast<double>(seed) / 5;
      return (1 + std::sin(2 * std::numbers::pi * angle)) / 2;
    };
    SmallVector<double, 3> rho;
    for (std::size_t j = 0; j < 3; ++j) {
      // Over two decades if they are random.
      const double share = states.random ? std::pow(10, -2 * vary(j)) : 0.5 + vary(j) / 2;
      const T rounded = static_cast<T>(densest * share);
      points.rho[j].push_back(rounded);
      rho[j] = rounded;
    }
    const double solution = states.coldest + (states.hottest - states.coldest) * vary(3);
    const double error = states.guess_error * (2 * random_between_0_and_1(4, i) - 1);
    // One in each group of points, but not always the first one.
    const std::size_t group = states.poor_guesses == 0 ? 0 : i / states.poor_guesses;
    const bool is_poor =
        states.poor_guesses > 0 &&
        i % states.poor_guesses ==
            static_cast<std::size_t>(random_between_0_and_1(5, group) *
                                     static_cast<double>(states.poor_guesses));
    points.solution.push_back(solution);
    points.guess.push_back(static_cast<T>(is_poor ? states.poor_guess : solution * (1 + error)));
    points.energy.push_back(static_cast<T>(
        fluid.evaluate(eos::prop::internal_energy, rho, solution).internal_energy()));
  }
  return points;
}

template <class Real> inline constexpr std::size_t lanes = 1;
template <class T, int N>
inline constexpr std::size_t lanes<core::Simd<T, N>> = static_cast<std::size_t>(N);

template <class Real, class T> Real load(const std::vector<T>& from, std::size_t i) {
  if constexpr (std::same_as<Real, T>) {
    return from[i];
  } else {
    return Real([&](int lane) { return from[i + static_cast<std::size_t>(lane)]; });
  }
}

template <class Real, class T> void store(std::vector<T>& to, std::size_t i, const Real& x) {
  if constexpr (std::same_as<Real, T>) {
    to[i] = x;
  } else {
    for (int lane = 0; lane < Real::size; ++lane) to[i + static_cast<std::size_t>(lane)] = x[lane];
  }
}

// Solves for all temperatures: for one point after the other if Real is a plain number, and
// otherwise in batches. Where a solve fails, the temperatures are NaN.
template <class Real, class Fluid, class T>
[[gnu::noinline]] void solve_all(const Fluid& fluid, const Points<T>& points, std::vector<T>& out) {
  for (std::size_t i = 0; i < point_count; i += lanes<Real>) {
    SmallVector<Real, 3> rho;
    for (std::size_t j = 0; j < 3; ++j) rho[j] = load<Real>(points.rho[j], i);
    Real temperature = load<Real>(points.guess, i);
    const auto error = eos::temperature_from_energy(fluid, rho, load<Real>(points.energy, i), range,
                                                    temperature);
    if (error != nonlin::PointSolveError::none) {
      temperature = std::numeric_limits<T>::quiet_NaN();
    }
    store(out, i, temperature);
  }
}

// The largest relative error, or infinity if a solve failed.
template <class T> double largest_error(const std::vector<T>& got, const Points<T>& points) {
  double largest = 0;
  for (std::size_t i = 0; i < point_count; ++i) {
    const double error = std::abs(static_cast<double>(got[i]) / points.solution[i] - 1);
    if (std::isnan(error)) return std::numeric_limits<double>::infinity();
    largest = std::max(largest, error);
  }
  return largest;
}

struct Iterations {
  double mean = 0;            // of all points
  double mean_of_slowest = 0; // of the points that need the most in their batch
};

// Repeats what eos::temperature_from_energy does, as that does not tell how many it needed.
template <class T, class Fluid>
Iterations count_iterations(const Fluid& fluid, const Points<T>& points, std::size_t batch_size) {
  Iterations iterations;
  for (std::size_t first = 0; first < point_count; first += batch_size) {
    int slowest = 0;
    for (std::size_t i = first; i < first + batch_size; ++i) {
      const SmallVector<T, 3> rho{points.rho[0][i], points.rho[1][i], points.rho[2][i]};
      int count = 0;
      const auto excess = [&](const T& at) {
        ++count;
        const auto found =
            fluid.evaluate(eos::prop::internal_energy + eos::prop::heat_capacity_v, rho, at);
        return core::ValueAndDerivative<T>{found.internal_energy() - points.energy[i],
                                           found.heat_capacity_v()};
      };
      T solution = points.guess[i];
      const auto error = nonlin::solve_increasing(excess, T(range.lower), T(range.upper), solution);
      if (error != nonlin::PointSolveError::none) core::fatal("a solve failed");
      iterations.mean += static_cast<double>(count) / point_count;
      slowest = std::max(slowest, count);
    }
    iterations.mean_of_slowest +=
        slowest * static_cast<double>(batch_size) / static_cast<double>(point_count);
  }
  return iterations;
}

// One table. Returns whether all relative errors are at most `accepted_error`.
template <class T, class Fluid>
bool compare(std::string_view type, std::string_view fluid_name, const Fluid& fluid, double densest,
             bool only_check, double accepted_error) {
  using Batch = core::Simd<T>;
  constexpr std::size_t batch_size = lanes<Batch>;
  // No guess is exact, as the plain function also makes the energies. It would find an excess of 0
  // and stop at once, which hardly happens in a simulation.
  const std::array all_states{
      States{"smooth, good guesses", false, 500, 3000, 1e-3, 0, 0},
      States{"smooth, guesses 30% off", false, 500, 3000, 0.3, 0, 0},
      States{"smooth, all guesses 300 K", false, 500, 3000, 0, 1, 300},
      States{"smooth around 1000 K, guesses 1% off", false, 990, 1010, 0.01, 0, 0},
      States{"random, good guesses", true, 500, 3000, 1e-3, 0, 0},
      States{"random, guesses 30% off", true, 500, 3000, 0.3, 0, 0},
      States{"random, all guesses 300 K", true, 500, 3000, 0, 1, 300},
      States{"smooth, one guess of 64 is 300 K", false, 500, 3000, 1e-3, 64, 300},
      States{"smooth, one guess per batch is 300 K", false, 500, 3000, 1e-3, batch_size, 300},
      States{"the same, all others off by 1e-9", false, 500, 3000, 1e-9, batch_size, 300}};

  std::cout << "\n| " << type << ", " << fluid_name << " | iterations | slowest lane | " << type
            << " | Simd of " << batch_size << " |\n| --- | --- | --- | --- | --- |\n";
  double error = 0;
  std::vector<T> out(point_count);
  for (const States& states : all_states) {
    const Points<T> points = make_points<T>(fluid, states, densest);
    std::vector<Variant> variants;
    const auto add = [&]<class Real>(std::string_view name) {
      variants.push_back({.name = std::string(name), .run = [&] {
                            solve_all<Real>(fluid, points, out);
                            keep(out.data());
                          }});
      std::ranges::fill(out, T(0));
      variants.back().run();
      error = std::max(error, largest_error(out, points));
    };
    add.template operator()<T>("one after the other");
    add.template operator()<Batch>("Simd");

    const Iterations iterations = count_iterations(fluid, points, batch_size);
    std::ostringstream name;
    name << states.name << std::fixed << std::setprecision(2) << " | " << iterations.mean << " | "
         << iterations.mean_of_slowest;
    const Repeats repeats{.rounds = only_check ? 1UZ : 800UZ};
    print_row(std::cout, name.str(), time_in_turns(variants, repeats), point_count);
  }
  std::cout << "\nLargest relative error: " << std::scientific << error << '\n';
  return error <= accepted_error;
}

template <class T>
bool compare_fluids(std::string_view type, bool only_check, double accepted_error) {
  const eos::Nasa7 nasa_7{nasa_7_reference::species};
  // Nitrogen, carbon dioxide and oxygen, too.
  const eos::PengRobinson residual{std::array{
      eos::PengRobinsonSpecies{.critical_temperature = 126.192,
                               .critical_pressure = 3.3958e6,
                               .acentric_factor = 0.0372},
      eos::PengRobinsonSpecies{.critical_temperature = 304.1282,
                               .critical_pressure = 7.3773e6,
                               .acentric_factor = 0.22394},
      eos::PengRobinsonSpecies{.critical_temperature = 154.581,
                               .critical_pressure = 5.043e6,
                               .acentric_factor = 0.0222}}};
  bool is_accurate = true;
  const auto add = [&](std::string_view name, const auto& fluid, double densest) {
    is_accurate = compare<T>(type, name, fluid, densest, only_check, accepted_error) && is_accurate;
  };
  add("NASA-7", eos::EquationOfState{nasa_7}, 10);
  add("NASA-9", eos::EquationOfState{eos::Nasa9{nasa_9_reference::species}}, 10);
  add("NASA-7 and Peng-Robinson", eos::EquationOfState{nasa_7, residual}, 3000);
  return is_accurate;
}

} // namespace

int main(int argc, char** argv) {
  const bool only_check = argc == 2 && std::string_view(argv[1]) == "--check";
  if (argc > 1 && !only_check) {
    std::cerr << "Use " << argv[0] << " [--check]\n";
    return 2;
  }
  std::cout << "Clang " << __clang_version__ << ", " << BENCHMARK_OPTIONS
            << "\n\nTime per point [ns], best (median):\n";
  const bool is_accurate = compare_fluids<double>("double", only_check, 1e-9);
  return compare_fluids<float>("float", only_check, 1e-4) && is_accurate ? 0 : 1;
}
