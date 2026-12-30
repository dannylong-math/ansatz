// The command line of the program examples/flow.cpp.
#include <boost/ut.hpp>

#include "../../examples/settings.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;

const suite<"settings of the flow example"> settings_suite = [] {
  tag("fn:read_settings") / "every setting is read"_test = [] {
    const std::array arguments{"--degree",   "4",      "--cells",   "12",
                               "--end-time", "2.5e-3", "--courant", "0.5"};
    const Settings settings = read_settings(arguments);
    expect(that % settings.degree == 4);
    expect(that % settings.cells == 12);
    expect(that % settings.end_time == 2.5e-3);
    expect(that % settings.courant == 0.5);
  };

  tag("fn:read_settings") / "a wrong setting is named, with what is allowed"_test = [] {
    struct Case {
      std::vector<const char*> arguments;
      std::string message;
    };
    for (const auto& [arguments, message] : std::vector<Case>{
             {{"--degree", "5"}, "--degree has to be from 1 to 4, not '5'"},
             {{"--cells", "-8"}, "--cells has to be from 1 to 1000, not '-8'"},
             {{"--cells", "2.5"}, "--cells has to be from 1 to 1000, not '2.5'"},
             {{"--end-time", "0"}, "--end-time has to be a positive number, not '0'"},
             {{"--courant", "nan"}, "--courant has to be a positive number, not 'nan'"},
             {{"--degree", "2", "--cells"}, "--cells needs a value"},
             {{"--speed", "3"}, "there is no setting '--speed'"}}) {
      std::string got;
      try {
        read_settings(arguments);
      } catch (const std::invalid_argument& error) { got = error.what(); }
      expect(got.starts_with(message)) << message << "but got" << got;
    }
  };
};
}  // namespace
