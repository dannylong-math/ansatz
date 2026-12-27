// Runs the program examples/flow.cpp with small settings and reads what it prints. The environment
// variable FLOW_COMMAND says how to start it, with or without mpirun.
#include <boost/ut.hpp>

#include <sys/wait.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;

struct Outcome {
  int exit_code = -1;
  std::string text;  // what it printed, also about errors
};

Outcome flow(const std::string& arguments) {
  const char* const command = std::getenv("FLOW_COMMAND");
  expect(command != nullptr) << "FLOW_COMMAND is not set" << fatal;
  // Without a file of its memory if it fails, which would take seconds.
  const std::string line = "ulimit -c 0; " + std::string(command) + " " + arguments + " 2>&1";
  std::FILE* const output = popen(line.c_str(), "r");
  expect(output != nullptr) << fatal;
  Outcome outcome;
  std::array<char, 4096> part{};
  while (std::fgets(part.data(), part.size(), output) != nullptr) { outcome.text += part.data(); }
  const int status = pclose(output);
  if (WIFEXITED(status)) { outcome.exit_code = WEXITSTATUS(status); }
  return outcome;
}

// The numbers behind `label`, for each line that starts with it.
std::vector<std::vector<double>> numbers_after(const std::string& text, std::string_view label) {
  std::vector<std::vector<double>> found;
  std::istringstream lines(text);
  for (std::string line; std::getline(lines, line);) {
    if (!line.starts_with(label)) { continue; }
    std::istringstream rest(line.substr(label.size()));
    found.emplace_back();
    for (double number = 0; rest >> number;) { found.back().push_back(number); }
  }
  return found;
}

// The only number behind a label.
double number_after(const Outcome& outcome, std::string_view label) {
  const auto found = numbers_after(outcome.text, label);
  expect(that % found.size() == 1UZ) << label << "in" << outcome.text << fatal;
  expect(that % found[0].size() >= 1UZ) << label << "in" << outcome.text << fatal;
  return found[0][0];
}

// The history has a line for each time that starts with "t =".
double last_kinetic_energy(const Outcome& outcome) {
  constexpr std::string_view label = "s, kinetic energy ";
  const std::size_t line = outcome.text.rfind("t = ");
  expect(line != std::string::npos) << outcome.text << fatal;
  const std::size_t start = outcome.text.find(label, line);
  expect(start != std::string::npos) << outcome.text << fatal;
  return std::stod(outcome.text.substr(start + label.size()));
}

// Each start of mpiexec takes much longer than the runs, so one run checks several things.
void expect_success(const Outcome& outcome, double molar_mass) {
  expect(that % outcome.exit_code == 0) << outcome.text << fatal;
  for (const std::string total : {"mass", "x-momentum", "y-momentum", "z-momentum", "energy"}) {
    const auto lines = numbers_after(outcome.text, total);
    expect(that % lines.size() == 1UZ) << total << outcome.text << fatal;
    expect(that % lines[0].size() == 2UZ) << "the total and its relative change" << fatal;
    expect(that % std::abs(lines[0][0]) > 0) << total << "is not 0 by symmetry";
    expect(that % std::abs(lines[0][1]) < 1e-11) << total;
  }
  // 1 m^3 of an ideal gas at 1 bar and 300 K, on all ranks together.
  const double mass = 1e5 * molar_mass / (8.31446 * 300);
  expect(approx(numbers_after(outcome.text, "mass")[0][0], mass, 2e-3 * mass));
  expect(outcome.text.contains("MiB in total")) << "the memory plan" << outcome.text;
}

constexpr double air = 0.028965;  // [kg/mol]

const suite<"the flow example"> flow_suite = [] {
  // Another program, with a Fourier method on 24^3 points, gives 3553.303 J. Heat conduction changes
  // that by only 0.009 J, so the tolerance is small.
  tag("fn:examples::flow") / tag("slow") / "explicit steps give the right flow"_test = [] {
    const Outcome outcome = flow("--degree 4 --cells 5");
    expect_success(outcome, air);
    expect(approx(last_kinetic_energy(outcome), 3553.303, 0.004));
    expect(that % number_after(outcome, "steps:") == 28.0);
    expect(that % number_after(outcome, "residuals:") == 84.0) << "three for each step";
    expect(not outcome.text.contains("GMRES")) << "an explicit method has no solver";
  };

  // The stated energies are those of explicit runs with 20 times smaller steps than the default.
  tag("fn:examples::flow") / tag("slow") / "implicit steps approach explicit ones"_test = [] {
    const Outcome euler = flow(
        "--method backward_euler --courant 0.5 --degree 2 --cells 3 --end-time 2e-4 "
        "--sharing shared_copy");
    expect_success(euler, air);
    const double loss = 3628.422 - last_kinetic_energy(euler);
    expect(that % loss > 1.0) << "steps of order 1 lose too much energy";
    expect(that % loss < 10.0);
    expect(euler.text.contains("sharing: shared_copy")) << euler.text;

    // One step. With 2 nodes instead of 3, the energy would be wrong by 0.14 J.
    const Outcome slab = flow(
        "--method radau_slab --nodes 3 --courant 8 --cells 2 --end-time 2e-4 --sharing in_place");
    expect_success(slab, air);
    expect(approx(last_kinetic_energy(slab), 3673.701, 0.01));
    expect(slab.text.contains("sharing: in_place")) << slab.text;
    for (const Outcome& outcome : {euler, slab}) {
      expect(that % number_after(outcome, "Newton iterations:") > 0);
      expect(that % number_after(outcome, "GMRES iterations:") > 0);
    }
  };

  tag("fn:examples::flow") / tag("slow") / "other gases, and steps that are too large"_test = [] {
    expect_success(flow("--degree 1 --cells 3 --end-time 2e-5 --gas argon"), 0.039948);
    const Outcome unstable = flow("--degree 4 --cells 3 --courant 4 --gas helium");
    expect_success(unstable, 0.0040026);
    expect(that % numbers_after(unstable.text, "steps:").size() == 1UZ) << fatal;
    const std::string_view label = "repeated after a failure: ";
    const std::size_t place = unstable.text.find(label);
    expect(place != std::string::npos) << unstable.text << fatal;
    expect(that % std::stoi(unstable.text.substr(place + label.size())) >= 1);
  };

  tag("fn:examples::flow") / tag("slow") / "a run that fails says why"_test = [] {
    const Outcome outcome = flow(
        "--method backward_euler --tolerance 1e-17 --degree 2 --cells 2 --end-time 1e-5");
    expect(that % outcome.exit_code != 0) << outcome.text;
    expect(outcome.text.contains("failed, also with the smallest size")) << outcome.text;
  };

  tag("fn:examples::flow") / tag("slow") / "says once that a setting is wrong"_test = [] {
    const Outcome outcome = flow("--degree 5");
    expect(that % outcome.exit_code == 2);
    const std::string message = "--degree has to be from 1 to 4, not '5'";
    const std::size_t first = outcome.text.find(message);
    expect(first != std::string::npos) << outcome.text;
    expect(outcome.text.find(message, first + 1) == std::string::npos) << "only rank 0 prints";
  };
};
}  // namespace
