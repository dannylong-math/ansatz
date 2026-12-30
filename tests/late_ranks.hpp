// Ranks that start only once all others are done, to test that these do not wait for them.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>

#include <mpi.h>

#include <chrono>

class LateRanks {
 public:
  // The last `count` ranks are late. If there are no others, nobody waits.
  LateRanks(const ansatz::core::comm::Mpi& run, int count)
      : size_(run.size()), first_(size_ - count), rank_(run.rank()) {}

  [[nodiscard]] bool is_late() const { return rank_ >= first_; }

  // Tells the late ranks that this one is done. An empty message waits for nobody.
  void tell_done() const {
    for (int late = first_; late < size_; ++late) {
      MPI_Send(nullptr, 0, MPI_INT, late, tag, MPI_COMM_WORLD);
    }
  }

  // Fails after a while if the others are not done, as they then wait for this rank.
  void wait_for_others() const {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (int missing = first_; missing > 0;) {
      int is_there = 0;
      MPI_Iprobe(MPI_ANY_SOURCE, tag, MPI_COMM_WORLD, &is_there, MPI_STATUS_IGNORE);
      if (is_there != 0) {
        MPI_Recv(nullptr, 0, MPI_INT, MPI_ANY_SOURCE, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        --missing;
      }
      if (std::chrono::steady_clock::now() > give_up) {
        boost::ut::expect(boost::ut::that % missing == 0) << "ranks waited for one that is late";
        return;
      }
    }
  }

 private:
  static constexpr int tag = 21;
  int size_;
  int first_;
  int rank_;
};
