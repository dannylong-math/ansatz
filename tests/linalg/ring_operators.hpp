// An operator on the vectors of Ring that exchanges ghost values, for tests of what is made of it.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>

#include "ring.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

// For each component: y_i = 4 x_i - x_(i - 1) - 2 x_(i + 1). It fails on the last rank only, in the
// application with the number `failing`, after it has sent its messages.
class RingTransport {
 public:
  explicit RingTransport(const Ring& ring, int failing = 0)
      : failing_(failing), is_last_rank_(ring.rank() + 1 == ring.size()),
        own_(ring.owned(ring.rank())), here_(own_) {
    here_.append_range(ring.ghosts(ring.rank()));
  }

  template <class In, class Out>
  ansatz::core::Result<void, ansatz::core::EvaluationError> apply(const In& x, Out& y) {
    x.refresh_ghosts();
    for (const int entry : own_) {
      const std::size_t before = place((entry + Ring::entries - 1) % Ring::entries);
      const std::size_t behind = place((entry + 1) % Ring::entries);
      for (std::size_t c = 0; c < Ring::components; ++c) {
        const auto value = [&](std::size_t at) { return x.values()[(at * Ring::components) + c]; };
        y.values()[(place(entry) * Ring::components) + c] =
            4 * value(place(entry)) - value(before) - 2 * value(behind);
      }
    }
    if (++applications == failing_ && is_last_rank_) {
      return ansatz::core::recoverable(ansatz::core::EvaluationError::invalid_state, "no density");
    }
    return ansatz::core::ok();
  }

  int applications = 0;

 private:
  // The local number of an entry. With one rank, it can also be that of a ghost, which comes later.
  [[nodiscard]] std::size_t place(int entry) const {
    return static_cast<std::size_t>(std::ranges::find(here_, entry) - here_.begin());
  }

  int failing_;
  bool is_last_rank_;
  std::vector<int> own_;
  std::vector<int> here_;  // the own entries and the ghosts, in their local order
};

// The same matrix for one component, on all entries.
inline std::vector<double> ring_transport(const std::vector<double>& x) {
  const std::size_t n = x.size();
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) { y[i] = 4 * x[i] - x[(i + n - 1) % n] - 2 * x[(i + 1) % n]; }
  return y;
}
