// The settings of flow.cpp, and how they are read from the command line.
#pragma once

#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>

struct Settings {
  int degree = 3;          // of the polynomials in each cell
  int cells = 8;           // along each side of the box
  double end_time = 1e-3;  // [s]
  double courant = 0.4;    // size of a step, see node_time in flow.cpp
};

inline constexpr const char* usage = R"(Usage: flow [--setting value]...

  --degree     degree of the polynomials in each cell, 1 to 4  [3]
  --cells      number of cells along each side of the box  [8]
  --end-time   in seconds  [1e-3]
  --courant    size of the steps: how many nodes the fastest wave passes in one, stable up to about
               0.6. Larger steps can give wrong results without an error  [0.4]
)";

// Throws std::invalid_argument if a setting is wrong.
inline Settings read_settings(std::span<const char* const> arguments) {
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

    if (name == "--degree") {
      read_integer(settings.degree, 4);
    } else if (name == "--cells") {
      read_integer(settings.cells, 1000);
    } else if (name == "--end-time") {
      read_positive(settings.end_time);
    } else if (name == "--courant") {
      read_positive(settings.courant);
    } else {
      throw std::invalid_argument(std::format("there is no setting '{}'\n\n{}", name, usage));
    }
  }
  return settings;
}
