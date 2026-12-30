#include <boost/ut.hpp>
#include <ansatz/core/available_memory.hpp>
#include <ansatz/core/backend.hpp>

#include <unistd.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace {
using namespace boost::ut;
using ansatz::core::detail::available_in_control_groups;
using Bytes = std::optional<std::size_t>;

// A folder with files like those in which Linux describes control groups.
class Groups {
 public:
  Groups() { std::filesystem::create_directories(folder_); }
  Groups(const Groups&) = delete;
  Groups& operator=(const Groups&) = delete;
  ~Groups() { std::filesystem::remove_all(folder_); }

  void write(const std::string& file, const std::string& text) const {
    std::filesystem::create_directories((folder_ / file).parent_path());
    std::ofstream(folder_ / file) << text;
  }
  // Version 2 of control groups.
  void limit(const std::string& group, const std::string& max, std::size_t used,
             std::size_t cached) const {
    write(group + "/memory.max", max + "\n");
    write(group + "/memory.current", std::to_string(used) + "\n");
    write(group + "/memory.stat", "anon 1\nactive_file 70\ninactive_file " +
                                      std::to_string(cached) + "\ntotal_inactive_file 9000\n");
  }
  [[nodiscard]] Bytes available() const {
    return available_in_control_groups(folder_ / "self", folder_);
  }

 private:
  std::filesystem::path folder_ = std::filesystem::temp_directory_path() /
                                  ("ansatz_available_memory_" + std::to_string(getpid()));
};

const suite<"available memory"> available_memory_suite = [] {
  tag("fn:ansatz::core::detail::available_in_control_groups") /
      "is what the limit leaves, and files that are cached count as free"_test = [] {
    const Groups groups;
    groups.write("self", "0::/job\n");
    groups.limit("job", "1000", 700, 200);
    expect(groups.available() == Bytes(500));
  };

  tag("fn:ansatz::core::detail::available_in_control_groups") /
      "the tightest limit counts, also that of a group further up"_test = [] {
    const Groups groups;
    groups.write("self", "0::/slurm/job/task\n");
    groups.limit("slurm", "9000", 1000, 0);
    groups.limit("slurm/job", "2000", 1700, 0);
    groups.limit("slurm/job/task", "max", 100, 0);
    expect(groups.available() == Bytes(300));
    groups.limit("slurm/job/task", "150", 100, 0);
    expect(groups.available() == Bytes(50));
  };

  tag("fn:ansatz::core::detail::available_in_control_groups") /
      "is 0 if the limit is exceeded already"_test = [] {
    const Groups groups;
    groups.write("self", "0::/\n");
    groups.limit(".", "1000", 1200, 0);
    expect(groups.available() == Bytes(0));
  };

  tag("fn:ansatz::core::detail::available_in_control_groups") / "knows version 1"_test = [] {
    const Groups groups;
    groups.write("self", "5:cpu,cpuacct:/other\n4:hugetlb,memory:/job\n1:name=systemd:/x\n");
    groups.write("memory/job/memory.limit_in_bytes", "1000\n");
    groups.write("memory/job/memory.usage_in_bytes", "600\n");
    groups.write("memory/job/memory.stat", "inactive_file 7\ntotal_inactive_file 50\n");
    groups.write("memory/memory.limit_in_bytes", "9223372036854771712\n");  // no limit
    groups.write("memory/memory.usage_in_bytes", "100\n");
    expect(groups.available() == Bytes(450));
  };

  tag("fn:ansatz::core::detail::available_in_control_groups") / "is not known without a limit"_test = [] {
    const Groups groups;
    expect(groups.available() == Bytes()) << "no groups";
    groups.write("self", "0::/job\n");
    expect(groups.available() == Bytes()) << "no files";
    groups.limit("job", "max", 700, 200);
    expect(groups.available() == Bytes()) << "no limit";
  };

  tag("fn:ansatz::core::detail::available_shared_memory") / "is not more than the whole folder"_test = [] {
    const std::filesystem::path folder = "/dev/shm";
    const Bytes available = ansatz::core::detail::available_shared_memory();
    expect(available.has_value() == std::filesystem::exists(folder));
    if (available) { expect(that % *available <= std::filesystem::space(folder).capacity); }
  };

#ifdef __linux__
  tag("fn:ansatz::core::backend::Serial::available_memory") / "respects the limits of this process"_test =
      [] {
        const Bytes limit = available_in_control_groups("/proc/self/cgroup", "/sys/fs/cgroup");
        const Bytes available = ansatz::core::backend::Serial::available_memory();
        expect(available.has_value()) << fatal;
        constexpr std::size_t used_in_between = 64 << 20;
        if (limit) { expect(that % *available <= *limit + used_in_between); }
      };
#endif
};
}  // namespace
