// Counts the calls of operator new in a test program. Include it in one source file only, as it
// replaces the operators for the whole program.
//
// Memory with a larger alignment than usual, such as that of a backend, is not counted.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

inline std::atomic<int> allocations = 0;

// ThreadSanitizer has operators of its own, which cannot be replaced. There the count stays 0.
#ifdef __SANITIZE_THREAD__
inline constexpr bool counts_allocations = false;
#else
inline constexpr bool counts_allocations = true;

void* operator new(std::size_t size) {
  ++allocations;
  if (void* const memory = std::malloc(size == 0 ? 1 : size)) { return memory; }
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t /*size*/) noexcept { std::free(memory); }
#endif

// How often a function allocates memory.
template <class Body>
int count_allocations(const Body& body) {
  const int before = allocations;
  body();
  return allocations - before;
}
