/// @file
/// How much memory this process can still get.
#pragma once

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace ansatz::core::detail {

// The unit in which the operating system places memory near a core.
[[nodiscard]] inline std::size_t page_size() {
  return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

// The bytes that all processes of this computer together can still get as shared memory. Empty if
// that is not known. MPI libraries on Linux use this folder unless they are told otherwise.
[[nodiscard]] inline std::optional<std::size_t> available_shared_memory() {
  std::error_code error;
  const std::filesystem::space_info space = std::filesystem::space("/dev/shm", error);
  if (error) return std::nullopt;
  return space.available;
}

// The number behind a name in a file with lines like "MemAvailable:   16384 kB".
[[nodiscard]] inline std::optional<std::size_t> read_entry(const std::filesystem::path& file,
                                                           std::string_view name) {
  std::ifstream lines(file);
  std::string word;
  for (std::size_t number = 0; lines >> word; std::getline(lines, word)) {
    if (word == name && lines >> number) return number;
    lines.clear();
  }
  return std::nullopt;
}

// Empty if the file is missing or holds a word, such as "max".
[[nodiscard]] inline std::optional<std::size_t> read_number(const std::filesystem::path& file) {
  std::ifstream numbers(file);
  if (std::size_t number = 0; numbers >> number) return number;
  return std::nullopt;
}

// The files that describe the memory of a control group, which differ between the versions.
struct ControlGroupFiles {
  std::string_view limit;
  std::string_view used;
  std::string_view cached; // an entry in memory.stat
};

[[nodiscard]] inline std::optional<std::size_t>
available_in_control_group(const std::filesystem::path& group, const ControlGroupFiles& files) {
  const std::optional<std::size_t> limit = read_number(group / files.limit);
  const std::optional<std::size_t> used = read_number(group / files.used);
  if (!limit || !used) return std::nullopt;
  // The system drops files that nobody has used lately when it needs their memory.
  const std::size_t cached = read_entry(group / "memory.stat", files.cached).value_or(0);
  const std::size_t needed = *used - std::min(*used, cached);
  return *limit - std::min(*limit, needed);
}

// The bytes that the control groups of a process still allow, through which batch systems and
// containers limit the memory of a run on Linux. Empty if there is no limit.
//
// `groups` is the file /proc/self/cgroup or one like it. Its lines are "0::/path" in version 2, and
// "number:controllers:/path" in version 1. The path starts at the folder `mount`, in version 1 at
// its folder `memory`.
[[nodiscard]] inline std::optional<std::size_t>
available_in_control_groups(const std::filesystem::path& groups,
                            const std::filesystem::path& mount) {
  std::optional<std::size_t> available;
  std::ifstream lines(groups);
  for (std::string line; std::getline(lines, line);) {
    const std::size_t first = line.find(':');
    const std::size_t second = line.find(':', first + 1);
    if (first == std::string::npos || second == std::string::npos) continue;
    const std::string controllers = "," + line.substr(first + 1, second - first - 1) + ",";
    const bool is_version_2 = controllers == ",,";
    if (!is_version_2 && !controllers.contains(",memory,")) continue;
    const ControlGroupFiles files =
        is_version_2
            ? ControlGroupFiles{"memory.max", "memory.current", "inactive_file"}
            : ControlGroupFiles{"memory.limit_in_bytes", "memory.usage_in_bytes",
                                "total_inactive_file"};

    // The limits of all groups above it hold as well.
    std::filesystem::path group = is_version_2 ? mount : mount / "memory";
    const auto respect = [&] {
      const std::optional<std::size_t> here = available_in_control_group(group, files);
      if (here) available = std::min(*here, available.value_or(*here));
    };
    respect();
    for (const auto& name : std::filesystem::path(line.substr(second + 1)).relative_path()) {
      group /= name;
      respect();
    }
  }
  // Version 1 writes a huge number instead of "max".
  constexpr std::size_t no_limit = std::size_t{1} << 60;
  return available < no_limit ? available : std::nullopt;
}

} // namespace ansatz::core::detail
