// The command line of the program examples/flow.cpp.
#include <boost/ut.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../../examples/settings.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;

const suite<"settings of the flow example"> settings_suite = [] {
  tag("fn:read_settings") / "every setting is read"_test = [] {
    const std::array arguments{"--method", "radau_slab", "--nodes",     "5",        "--degree",
                               "4",        "--cells",    "12",          "--end-time", "2.5e-3",
                               "--courant", "0.5",       "--tolerance", "1e-4",     "--sharing",
                               "in_place", "--gas",      "helium"};
    const Settings settings = read_settings(arguments);
    expect(settings.method == ansatz::ode::Method::radau_slab);
    expect(that % settings.nodes == 5);
    expect(that % settings.degree == 4);
    expect(that % settings.cells == 12);
    expect(that % settings.end_time == 2.5e-3);
    expect(that % settings.courant == 0.5);
    expect(that % settings.tolerance == 1e-4);
    expect(settings.sharing == ansatz::core::Sharing::in_place);
    expect(that % settings.gas == "helium"sv);
  };

  tag("fn:read_settings") / "the other names of methods and ways to share are known"_test = [] {
    using ansatz::core::Sharing;
    using ansatz::ode::Method;
    expect(read_settings({}).method == Method::ssprk3) << "the default";
    expect(read_settings({}).sharing == Sharing::messages) << "the default";
    const auto method = [](const char* name) {
      return read_settings(std::array{"--method", name}).method;
    };
    expect(method("ssprk3") == Method::ssprk3);
    expect(method("backward_euler") == Method::backward_euler);
    expect(read_settings(std::array{"--sharing", "shared_copy"}).sharing == Sharing::shared_copy);
    expect(read_settings(std::array{"--sharing", "messages"}).sharing == Sharing::messages);
  };

  tag("fn:read_settings") / "the default size of the steps depends on the method"_test = [] {
    expect(that % read_settings({}).courant == 0.4);
    expect(that % read_settings(std::array{"--method", "radau_slab"}).courant == 2.0);
    const std::array chosen{"--courant", "1", "--method", "backward_euler"};
    expect(that % read_settings(chosen).courant == 1.0);
  };

  tag("fn:read_settings") / "a wrong setting is named, with what is allowed"_test = [] {
    struct Case {
      std::vector<const char*> arguments;
      std::string message;
    };
    for (const auto& [arguments, message] : std::vector<Case>{
             {{"--method", "euler"},
              "--method has to be ssprk3, backward_euler or radau_slab, not 'euler'"},
             {{"--sharing", "all"},
              "--sharing has to be messages, shared_copy or in_place, not 'all'"},
             {{"--gas", "water"}, "--gas has to be air, argon or helium, not 'water'"},
             {{"--degree", "5"}, "--degree has to be from 1 to 4, not '5'"},
             {{"--nodes", "0"}, "--nodes has to be from 1 to 5, not '0'"},
             {{"--cells", "-8"}, "--cells has to be from 1 to 1000, not '-8'"},
             {{"--cells", "2.5"}, "--cells has to be from 1 to 1000, not '2.5'"},
             {{"--end-time", "0"}, "--end-time has to be a positive number, not '0'"},
             {{"--courant", "nan"}, "--courant has to be a positive number, not 'nan'"},
             {{"--tolerance", "1e-6x"}, "--tolerance has to be a positive number, not '1e-6x'"},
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
