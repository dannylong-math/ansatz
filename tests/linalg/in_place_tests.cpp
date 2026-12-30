// Passes that read the ghost values of ranks on the same node where their owners have them.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "ring.hpp"
#include "ring_pass.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Sharing;

static_assert(core::InPlaceField<Ring::Vector<double>>);

double number(int entry, int component) { return (10.0 * entry) + component + 1; }

template <class T>
void fill_owned(const Ring& ring, Ring::Vector<T>& v) {
  std::size_t i = 0;
  const std::span<T> values = v.owned_values();
  for (const int entry : ring.owned(ring.rank())) {
    for (int c = 0; c < Ring::components; ++c) { values[i++] = static_cast<T>(number(entry, c)); }
  }
}

// Checks the result of RingCells::combine_neighbors(1, 100, factor * numbers, v).
template <class Result>
void expect_neighbors(const Ring& ring, Result& result, double factor, const std::string& what) {
  const auto values = result.values();
  std::size_t i = 0;
  for (const int entry : ring.owned(ring.rank())) {
    const int before = (entry + Ring::entries - 1) % Ring::entries;
    const int behind = (entry + 1) % Ring::entries;
    for (int c = 0; c < Ring::components; ++c) {
      const double want = factor * (number(before, c) + 100 * number(behind, c));
      expect(that % static_cast<double>(values[i++]) == want) << what << "entry" << entry;
    }
  }
}

// What an action reports, if it ends with a fatal error.
template <class Action>
std::string error_of(const Action& action) {
  try {
    action();
  } catch (const core::FatalError& error) {
    return std::string(error.message());
  }
  return "no error";
}

struct Setup {
  bool some_ranks_empty;
  int nodes;
};
constexpr std::array setups{Setup{false, 1}, Setup{true, 1}, Setup{false, 2}, Setup{true, 2}};

const suite<"values in place"> in_place_suite = [] {
  tag("fn:ansatz::linalg::Vector::start_reading") /
      "one map finds the values of float and double vectors and of a basis"_test = [](const Setup& setup) {
    const Ring ring(setup.some_ranks_empty, Sharing::in_place, setup.nodes);
    const RingCells cells(ring);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<float>();
    auto out = ring.create_vector<double>();
    linalg::Basis basis = ring.layout().create_basis<float>(3);
    fill_owned(ring, u);
    fill_owned(ring, v);
    for (int j = 0; j < 3; ++j) { basis.set(j, j + 1, u); }
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out)));
    expect_neighbors(ring, out, 1, "double");
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, v, out)));
    expect_neighbors(ring, out, 1, "float");
    for (int j = 0; j < 3; ++j) {
      expect(static_cast<bool>(cells.combine_neighbors(1, 100, basis[j], out)));
      expect_neighbors(ring, out, j + 1, "basis vector " + std::to_string(j));
    }
    // The ghost places are looked up in one table, which all of them share.
    const core::LocalIndex* const table = u.ghost_places().data();
    expect(v.ghost_places().data() == table);
    expect(out.ghost_places().data() == table);
    expect(basis[2].ghost_places().data() == table);
  } | setups;

  tag("fn:ansatz::linalg::Vector::start_reading") / "a pass copies no values within a node"_test = [] {
    const Ring ring(false, Sharing::in_place);
    auto u = ring.create_vector<double>();
    auto out = ring.create_vector<double>();
    fill_owned(ring, u);
    const std::size_t owned = u.owned_values().size();
    for (double& ghost : u.values().subspan(owned)) { ghost = -1; }
    expect(static_cast<bool>(RingCells(ring).combine_neighbors(1, 100, u, out)));
    for (const double ghost : std::as_const(u).values().subspan(owned)) {
      expect(that % ghost == -1.0);
    }
    u.refresh_ghosts();  // for other loops, which do not know the places
    std::size_t i = owned;
    for (const int entry : ring.ghosts(ring.rank())) {
      expect(that % std::as_const(u).values()[i] == number(entry, 0));
      i += Ring::components;
    }
  };

  tag("fn:ansatz::linalg::Vector::values") / tag("fn:ansatz::linalg::Vector::start_reading") /
      "every change waits until the others have read"_test = [](int nodes) {
    const Ring ring(false, Sharing::in_place, nodes);
    const RingCells cells(ring);
    auto u = ring.create_vector<double>();
    LocalResults out(ring);
    auto ones = ring.create_vector<double>();
    for (double& value : ones.owned_values()) { value = 1; }
    linalg::Basis basis = ring.layout().create_basis<double>(1);
    basis.set(0, 1, ones);
    const std::array one{1.0};
    const auto check = [&](const auto& change, int line) {
      fill_owned(ring, u);
      u.reset_ghosts(core::Combine::add);
      // Each rank is late once, and the others change their values at once.
      for (int late = 0; late < ring.size(); ++late) {
        fill_owned(ring, u);
        const auto pass = cells.combine_neighbors(1, 100, u, out, [&] {
          if (ring.rank() == late) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        });
        change();
        expect(static_cast<bool>(pass));
        expect_neighbors(ring, out, 1, "line " + std::to_string(line));
      }
    };
    check([&] { u.zero(); }, __LINE__);
    check([&] { u = ones; }, __LINE__);
    check([&] { u *= 2.0; }, __LINE__);
    check([&] { u += 2.0 * ones; }, __LINE__);
    check([&] { u = ones + 2.0 * ones; }, __LINE__);
    check([&] { u.set_product(u, u); }, __LINE__);
    check([&] { u.set_quotient(ones, u); }, __LINE__);
    check([&] { u.add_scaled_basis(one, basis); }, __LINE__);
    check([&] { u.owned_values()[0] = 0; }, __LINE__);
    check([&] { u.combine_ghosts(core::Combine::add); }, __LINE__);
    check([&] { expect(static_cast<bool>(cells.combine_neighbors(1, 1, ones, u))); }, __LINE__);
    // Two passes that read it before it changes.
    check([&] { expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out))); u.zero(); }, __LINE__);
  } | std::array{1, 2};

  // The ranks outgrow their memory by different amounts, so their values move away from each other.
  tag("fn:ansatz::linalg::Vector::ghost_places") / tag("fn:ansatz::core::MemoryRegistry::resize") /
      "ghost values are found again after the memory changed"_test = [](const Setup& setup) {
    Ring ring(setup.some_ranks_empty, Sharing::in_place, setup.nodes);
    const RingCells cells(ring);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<float>();
    auto out = ring.create_vector<double>();
    for (const int size : {5000, 20000, 1}) {
      fill_owned(ring, u);
      fill_owned(ring, v);
      expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out)));
      expect_neighbors(ring, out, 1, "double before " + std::to_string(size));
      expect(static_cast<bool>(cells.combine_neighbors(1, 100, v, out)));
      expect_neighbors(ring, out, 1, "float before " + std::to_string(size));
      if (ring.rank() == 0) { u.zero(); }  // the others have not waited for the readers yet
      ring.resize_and_back(size * (ring.rank() + 1));
    }
    fill_owned(ring, u);
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out)));
    expect_neighbors(ring, out, 1, "at the end");
  } | setups;

  tag("fn:ansatz::linalg::Vector::ghost_places") / "depend on the number of components"_test = [](const Setup& setup) {
    Ring ring(setup.some_ranks_empty, Sharing::in_place, setup.nodes);
    auto u = ring.create_vector<double>();
    (void)u.start_reading();
    expect(that % u.ghost_places().size() == Ring::components * ring.ghosts(ring.rank()).size());
    ring.set_components(1);  // the values stay where they are
    std::size_t i = 0;
    for (const int entry : ring.owned(ring.rank())) { u.owned_values()[i++] = entry; }
    auto reading = u.start_reading();
    reading.wait();
    const std::vector<int> ghosts = ring.ghosts(ring.rank());
    const std::span<const core::LocalIndex> places = u.ghost_places();
    expect(that % places.size() == ghosts.size()) << fatal;
    for (std::size_t ghost = 0; ghost < ghosts.size(); ++ghost) {
      expect(that % std::as_const(u).values().data()[places[ghost]] == ghosts[ghost]);
    }
  } | setups;

  tag("fn:ansatz::linalg::Vector::start_reading") / "a pass can read several vectors"_test = [](const Setup& setup) {
    const Ring ring(setup.some_ranks_empty, Sharing::in_place, setup.nodes);
    const RingCells cells(ring);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<double>();
    auto out = ring.create_vector<double>();
    fill_owned(ring, u);
    for (const double factor : {1.0, 2.0}) {  // the second pass waits for the readers of the first
      v = u;
      expect(static_cast<bool>(cells.combine_two(u, v, out)));
      expect_neighbors(ring, out, factor, "pass " + std::to_string(factor));
      u *= 2.0;
    }
  } | setups;

  tag("fn:ansatz::linalg::Vector::values") / "a change that others may still read is found"_test = [](const Setup& setup) {
    if (not has_assertions) {
      expect(true);
      return;
    }
    const Ring ring(setup.some_ranks_empty, Sharing::in_place, setup.nodes);
    const RingCells cells(ring);
    auto u = ring.create_vector<double>();
    auto out = ring.create_vector<double>();
    fill_owned(ring, u);
    const std::string changed = "a vector was changed";
    std::string error = "no error";
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out, [&] {
      error = error_of([&] { u.zero(); });
    })));
    const bool has_cells = not u.owned_values().empty();
    expect(error.starts_with(has_cells ? changed : "no error")) << error;
    expect_neighbors(ring, out, 1, "it was not changed");

    // Values from before the pass do not wait for anybody.
    const std::span<double> kept = u.owned_values();
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out)));
    if (has_cells) { kept[0] = -1; }
    error = error_of([&] { u.zero(); });
    expect(error.starts_with(has_cells ? changed : "no error")) << error;
    expect(static_cast<bool>(cells.combine_neighbors(1, 100, u, out)));
    if (has_cells) { kept[0] = -2; }
    error = error_of([&] { (void)u.start_reading(); });
    expect(error.starts_with(has_cells ? changed : "no error")) << error;
    if (has_cells) { (void)u.start_reading(); }  // which it did not get to
    expect(that % error_of([&] { u.zero(); }) == std::string("no error"));
  } | setups;
};
}  // namespace
