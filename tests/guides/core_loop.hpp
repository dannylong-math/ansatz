// Code shown in website/src/content/docs/guides/core.mdx, between the markers //! [tag]. The tests
// with and without alpaka run it.
#pragma once

//! [own-loop]
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>

#include <span>

using ansatz::core::LocalIndex;

// Doubles all numbers, on the backend of any context.
template <class Context>
void double_all(const Context& context, std::span<double> numbers) {
  const auto& backend = context.backend();
  const auto size = static_cast<LocalIndex>(numbers.size());
  backend.for_each({.begin = 0, .end = size}, [x = numbers.data()](LocalIndex i) { x[i] *= 2; });
  backend.wait();
}
//! [own-loop]
