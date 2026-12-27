// The backend of a test file that is built twice, see ALPAKA in CMakeLists.txt.
#pragma once

#ifdef ON_ALPAKA
#include "held_alpaka.hpp"
using TestedBackend = HeldAlpaka;
#else
#include <ansatz/core/backend.hpp>
using TestedBackend = ansatz::core::backend::Serial;
#endif
