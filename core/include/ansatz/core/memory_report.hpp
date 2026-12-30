/// @file
/// What the memory of a run is used for.
#pragma once

#include <cstddef>
#include <format>
#include <string>
#include <vector>

namespace ansatz::core {

/// The arrays of one client of a `MemoryRegistry`, such as a solver.
struct ClientMemory {
  std::string client;         ///< Name of the client.
  std::size_t arrays = 0;     ///< How many arrays it has.
  std::size_t persistent = 0; ///< Bytes in arrays that survive a change of size.
  std::size_t scratch = 0;    ///< Bytes in arrays whose contents are only used for a while.
};

/// What the arrays of a `MemoryRegistry` need on this rank, with their room to grow.
struct MemoryReport {
  /// The arrays that no client created come first, if there are any. The clients follow in the
  /// order in which they were connected, without disconnected ones that have no arrays left.
  std::vector<ClientMemory> clients;

  /// Bytes in spare arrays, into which persistent ones are converted when a size changes. There
  /// is one for each layout and number type that has persistent arrays.
  std::size_t spare = 0;

  /// The memory of all arrays.
  ///
  /// @return The number of bytes.
  [[nodiscard]] std::size_t bytes() const noexcept {
    std::size_t sum = spare;
    for (const ClientMemory& client : clients) sum += client.persistent + client.scratch;
    return sum;
  }
};

/// Describes the use of memory for a log: one line with the total, one for each client, and one for
/// the spare arrays, if there are any.
///
/// @param report What to describe.
/// @return The lines, without a line break at the end. Sizes are in MiB, which is 1024 * 1024
///   bytes.
[[nodiscard]] inline std::string to_string(const MemoryReport& report) {
  const auto mebibytes = [](std::size_t bytes) { return static_cast<double>(bytes) / (1 << 20); };
  std::string text = std::format("{:.1f} MiB in total", mebibytes(report.bytes()));
  for (const auto& [client, arrays, persistent, scratch] : report.clients) {
    text += std::format("\n  {}: {:.1f} MiB persistent, {:.1f} MiB scratch, arrays: {}", client,
                        mebibytes(persistent), mebibytes(scratch), arrays);
  }
  if (report.spare > 0) {
    text += std::format("\n  spare arrays for changes of size: {:.1f} MiB",
                        mebibytes(report.spare));
  }
  return text;
}

} // namespace ansatz::core
