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

void expect_success(const Outcome& outcome) {
  expect(that % outcome.exit_code == 0) << outcome.text << fatal;
  for (const std::string total : {"mass", "x-momentum", "y-momentum", "z-momentum", "energy"}) {
    const auto lines = numbers_after(outcome.text, total);
    expect(that % lines.size() == 1UZ) << total << outcome.text << fatal;
    expect(that % lines[0].size() == 2UZ) << "the total and its relative change" << fatal;
    expect(that % std::abs(lines[0][0]) > 0) << total << "is not 0 by symmetry";
    expect(that % std::abs(lines[0][1]) < 1e-13) << total;
  }
  // 1 m^3 of an ideal gas at 1 bar and 300 K, on all ranks together.
  const double mass = 1e5 * 0.028965 / (8.31446 * 300);
  expect(approx(numbers_after(outcome.text, "mass")[0][0], mass, 2e-3 * mass));
  expect(outcome.text.contains("MiB in total")) << "the memory plan" << outcome.text;
}

const suite<"the flow example"> flow_suite = [] {
  // Another program, with a Fourier method on 24^3 points, gives a loss of 0.0286.
  tag("fn:examples::flow") / tag("slow") / "explicit steps give the right flow"_test = [] {
    const Outcome outcome = flow("--degree 4 --cells 5");
    expect_success(outcome);
    const auto kinetic = numbers_after(outcome.text, "kinetic energy");
    expect(approx(kinetic.at(0).at(1), -0.0286, 0.0006));
    expect(that % number_after(outcome, "steps:") == 28.0);
    expect(that % number_after(outcome, "residuals:") == 84.0) << "three for each step";
  };

  tag("fn:examples::flow") / tag("slow") / "other degrees, and steps that are too large"_test = [] {
    expect_success(flow("--degree 1 --cells 3 --end-time 2e-5"));
    const Outcome unstable = flow("--degree 4 --cells 3 --courant 4");
    expect_success(unstable);
    const std::string_view label = "repeated after a failure: ";
    const std::size_t place = unstable.text.find(label);
    expect(place != std::string::npos) << unstable.text << fatal;
    expect(that % std::stoi(unstable.text.substr(place + label.size())) >= 1);
  };

  tag("fn:examples::flow") / tag("slow") / "says once that a setting is wrong"_test = [] {
    const Outcome outcome = flow("--degree 5");
    expect(that % outcome.exit_code == 2);
    const std::string message = "--degree has to be from 1 to 4, not '5'";
    expect(outcome.text.contains(message)) << outcome.text;
    expect(that % outcome.text.find(message) == outcome.text.rfind(message)) << "only rank 0 prints";
  };
};
}  // namespace
