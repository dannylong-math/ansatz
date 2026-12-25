/// @file
/// Markers for functions that kernels call.
#pragma once

/// Marks a function that a kernel calls, so that it can also run on a GPU.
///
/// It goes in front of the declaration: `ANSATZ_FUNCTION double f(double x);`. In a CPU build
/// it is empty.
// TODO: expand to the attributes that a device compiler needs, once kernels run on GPUs.
#define ANSATZ_FUNCTION

/// Marks a function without any influence on results, such as a counter, so that differentiating
/// its callers leaves it alone.
#define ANSATZ_NOT_DIFFERENTIATED __attribute__((annotate("enzyme_inactive")))
