// The main of every test executable. Test files contain only a suite.
#include "runner.hpp"

int main(int argc, const char** argv) {
  return boost::ut::cfg<boost::ut::override>.run_all(argc, argv);
}
