/// @file
/// Markers for functions that kernels call.
#pragma once

/// Marks a function that a kernel calls, so that it can also run on a GPU.
///
/// It goes in front of the declaration: `ANSATZ_FUNCTION double f(double x);`. In a CPU build
/// it is empty.
// TODO: expand to the attributes that a device compiler needs, once kernels run on GPUs.
#define ANSATZ_FUNCTION
