// The settings of flow.cpp, and how they are read from the command line.
#pragma once

#include <ansatz/core/memory.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>

struct Settings {
  ansatz::ode::Method method = ansatz::ode::Method::ssprk3;
  int nodes = 2;           // of a time slab
  int degree = 3;          // of the polynomials in each cell
  int cells = 8;           // along each side of the box
  double end_time = 1e-3;  // [s]
  double courant = 0;      // size of a step, see node_time in flow.cpp. 0 stands for the default
  double tolerance = 1e-6; // of implicit steps, relative to the size of each unknown
  ansatz::core::Sharing sharing = ansatz::core::Sharing::messages;
  std::string gas = "air";
};

inline constexpr const char* usage = R"(Usage: flow [--setting value]...

  --method     ssprk3 (explicit), backward_euler or radau_slab (both implicit)  [ssprk3]
  --nodes      times at which radau_slab solves for the state in each step, 1 to 5  [2]
  --degree     degree of the polynomials in each cell, 1 to 4  [3]
  --cells      number of cells along each side of the box  [8]
  --end-time   in seconds  [1e-3]
  --courant    size of the steps: how many nodes the fastest wave passes in one. ssprk3 is stable
               up to about 0.6, and larger steps can give wrong results without an error. The
               others are always stable, but less accurate with large steps  [0.4 for ssprk3,
               2 for the others]
  --tolerance  relative error that the solver of an implicit step may leave  [1e-6]
  --sharing    how ranks on one computer exchange values: messages, shared_copy or in_place
               [messages]
  --gas        air, argon or helium  [air]
)";

// Throws std::invalid_argument if a setting is wrong.
inline Settings read_settings(std::span<const char* const> arguments) {
  using ansatz::core::Sharing;
  using ansatz::ode::Method;
  Settings settings;
  for (std::size_t i = 0; i < arguments.size(); i += 2) {
    const std::string name = arguments[i];
    const std::string text = i + 1 < arguments.size() ? arguments[i + 1] : "";

    const auto require = [&](bool condition, const std::string& allowed) {
      if (condition) return;
      if (text.empty()) throw std::invalid_argument(name + " needs a value");
      throw std::invalid_argument(std::format("{} has to be {}, not '{}'", name, allowed, text));
    };
    const auto read_number = [&](auto& number) {
      std::istringstream stream(text);
      return static_cast<bool>(stream >> number) && stream.eof();
    };
    const auto read_integer = [&](int& number, int largest) {
      require(read_number(number) && number >= 1 && number <= largest,
              std::format("from 1 to {}", largest));
    };
    const auto read_positive = [&](double& number) {
      require(read_number(number) && number > 0 && std::isfinite(number), "a positive number");
    };

    if (name == "--method") {
      if (text == "ssprk3") settings.method = Method::ssprk3;
      else if (text == "backward_euler") settings.method = Method::backward_euler;
      else if (text == "radau_slab") settings.method = Method::radau_slab;
      else require(false, "ssprk3, backward_euler or radau_slab");
    } else if (name == "--sharing") {
      if (text == "messages") settings.sharing = Sharing::messages;
      else if (text == "shared_copy") settings.sharing = Sharing::shared_copy;
      else if (text == "in_place") settings.sharing = Sharing::in_place;
      else require(false, "messages, shared_copy or in_place");
    } else if (name == "--gas") {
      require(text == "air" || text == "argon" || text == "helium", "air, argon or helium");
      settings.gas = text;
    } else if (name == "--nodes") {
      read_integer(settings.nodes, 5);
    } else if (name == "--degree") {
      read_integer(settings.degree, 4);
    } else if (name == "--cells") {
      read_integer(settings.cells, 1000);
    } else if (name == "--end-time") {
      read_positive(settings.end_time);
    } else if (name == "--courant") {
      read_positive(settings.courant);
    } else if (name == "--tolerance") {
      read_positive(settings.tolerance);
    } else {
      throw std::invalid_argument(std::format("there is no setting '{}'\n\n{}", name, usage));
    }
  }
  if (settings.courant == 0) settings.courant = settings.method == Method::ssprk3 ? 0.4 : 2;
  return settings;
}
