// Replaces malloc in a test program by one whose memory is aligned to 16 bytes and never to more,
// as the standard allows. Code that wrongly expects more then crashes each time, not by chance.
//
// A test uses it by linking to misaligned_malloc. Nothing is freed, so it only suits small tests
// with one thread. It does nothing with other C libraries than glibc.
#include <cstddef>
#include <cstdlib>

#ifdef __GLIBC__
#include <sys/mman.h>

#include <algorithm>
#include <cstring>

namespace {

constexpr std::size_t line = 64;    // aligned to all vectors
constexpr std::size_t offset = 16;  // from there to the memory that is handed out
constinit std::size_t left = 0;
constinit char* next = nullptr;

// Zeroed, as it comes from the system and is used once. The size is stored in front of it.
void* allocate(std::size_t size) noexcept {
  const std::size_t needed = (size + offset + line - 1) / line * line;
  if (needed < size) { return nullptr; }
  if (needed > left) {
    const std::size_t block = std::max(needed, std::size_t{1} << 26);
    void* memory = mmap(nullptr, block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) { return nullptr; }
    next = static_cast<char*>(memory);
    left = block;
  }
  char* start = next;
  next += needed;
  left -= needed;
  std::memcpy(start, &size, sizeof(size));
  return start + offset;
}

}  // namespace

extern "C" {
void* malloc(std::size_t size) noexcept { return allocate(size); }
void free(void* /*memory*/) noexcept {}
void* calloc(std::size_t count, std::size_t size) noexcept {
  std::size_t total = 0;
  if (__builtin_mul_overflow(count, size, &total)) { return nullptr; }
  return allocate(total);
}
void* realloc(void* memory, std::size_t size) noexcept {
  void* larger = allocate(size);
  if (memory != nullptr && larger != nullptr) {
    std::size_t old = 0;
    std::memcpy(&old, static_cast<char*>(memory) - offset, sizeof(old));
    std::memcpy(larger, memory, std::min(old, size));
  }
  return larger;
}
}
#endif
