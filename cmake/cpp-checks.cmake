# Builds a CMake project for one kind of check. Set CPP_CHECKS to choose it:
#
#   asan      AddressSanitizer and UndefinedBehaviorSanitizer
#   tsan      ThreadSanitizer
#   valgrind  plain debug build, tests run under Valgrind
#   coverage  records which lines and branches the tests run
#   analyze   compiler warnings, clang-tidy and cppcheck during the build
#
# Without CPP_CHECKS this file does nothing, so the normal build is unchanged.
#
# Third-party code is left out: targets and headers outside the repository, fetched
# into the build directory, in a git submodule, or in a directory with one of the
# names below. Correct that in the top-level CMakeLists.txt, relative to it:
#
#   set(CPP_CHECKS_THIRD_PARTY libs/copied)    also third-party
#   set(CPP_CHECKS_OWN external/ours)          not third-party after all
#
# From the cpp-checks plugin, https://github.com/dannylong-math/claude-plugins.

set(CPP_CHECKS "" CACHE STRING "Check to build for: asan, tsan, valgrind, coverage or analyze")
set_property(CACHE CPP_CHECKS PROPERTY STRINGS "" asan tsan valgrind coverage analyze)

# The plugin's script includes its own copy first; then this one has nothing to do.
get_property(cpp_checks_loaded GLOBAL PROPERTY CPP_CHECKS_LOADED)
if(NOT CPP_CHECKS OR cpp_checks_loaded)
  return()
endif()
set_property(GLOBAL PROPERTY CPP_CHECKS_LOADED ON)

if(CMAKE_VERSION VERSION_LESS 3.25)
  message(FATAL_ERROR "cpp-checks needs CMake 3.25 or newer to mark libraries as SYSTEM")
endif()

set(cpp_checks_launcher "")
set(cpp_checks_third_party_names
    third_party third-party thirdparty 3rdparty external extern vendor deps _deps)

# Used when the project has no .clang-tidy: checks that find bugs, not style.
# Left out are the ones that mostly flag correct code.
string(CONCAT cpp_checks_tidy_checks
  "-*,bugprone-*,clang-analyzer-*,concurrency-*,performance-*,clang-diagnostic-*"
  ",-bugprone-easily-swappable-parameters,-bugprone-implicit-widening-of-multiplication-result"
  ",-bugprone-narrowing-conversions,-bugprone-exception-escape,-performance-enum-size"
  ",-performance-avoid-endl,-concurrency-mt-unsafe")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(cpp_checks_c_cxx "$<COMPILE_LANGUAGE:C,CXX>")

# For all targets. cpp_checks_finish gives them to the project's own targets once more,
# as a project can overwrite the options of a target; CMake drops the duplicates.
function(cpp_checks_flags)
  foreach(flag IN LISTS ARGN)
    add_compile_options("$<${cpp_checks_c_cxx}:${flag}>")
    set_property(GLOBAL APPEND PROPERTY CPP_CHECKS_FLAGS "$<${cpp_checks_c_cxx}:${flag}>")
  endforeach()
endfunction()

function(cpp_checks_link_flags)
  add_link_options(${ARGN})
  set_property(GLOBAL APPEND PROPERTY CPP_CHECKS_LINK_FLAGS ${ARGN})
endfunction()

if(CPP_CHECKS STREQUAL "asan")
  cpp_checks_flags(-g -fno-omit-frame-pointer -fsanitize=address,undefined)
  cpp_checks_link_flags("-fsanitize=address,undefined")
  # Bounds checks in the standard library, which see v[i] past size() but within capacity()
  add_compile_definitions(
    "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_ASSERTIONS>"
    "$<$<COMPILE_LANGUAGE:CXX>:_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE>")
elseif(CPP_CHECKS STREQUAL "tsan")
  cpp_checks_flags(-g -fno-omit-frame-pointer -fsanitize=thread)
  cpp_checks_link_flags(-fsanitize=thread)
  # Older versions of its runtime cannot start with much address randomisation.
  find_program(CPP_CHECKS_SETARCH setarch)
  if(CPP_CHECKS_SETARCH)
    execute_process(COMMAND "${CPP_CHECKS_SETARCH}" -R true RESULT_VARIABLE cpp_checks_setarch_failed ERROR_QUIET)
    if(NOT cpp_checks_setarch_failed)
      set(cpp_checks_launcher "${CPP_CHECKS_SETARCH}" -R)
    endif()
  endif()
elseif(CPP_CHECKS STREQUAL "valgrind")
  cpp_checks_flags(-g -fno-omit-frame-pointer)
  find_program(CPP_CHECKS_VALGRIND valgrind REQUIRED)
  set(cpp_checks_launcher "${CPP_CHECKS_VALGRIND}" ${CPP_CHECKS_VALGRIND_ARGS})
elseif(CPP_CHECKS STREQUAL "coverage")
  # Clang's own format, as in GCC's it counts hidden exception paths as branches.
  # Each run of a test writes one file to the profile directory.
  set(cpp_checks_profile_dir "${CMAKE_BINARY_DIR}/cpp-checks-profiles")
  set(cpp_checks_is_clang "$<OR:$<CXX_COMPILER_ID:Clang,AppleClang>,$<C_COMPILER_ID:Clang,AppleClang>>")
  cpp_checks_flags(-g -O0 -fprofile-update=atomic)
  cpp_checks_flags("$<IF:${cpp_checks_is_clang},-fprofile-instr-generate=${cpp_checks_profile_dir}/%p-%m.profraw,--coverage>")
  cpp_checks_flags("$<${cpp_checks_is_clang}:-fcoverage-mapping>")
  cpp_checks_link_flags("$<IF:${cpp_checks_is_clang},-fprofile-instr-generate,--coverage>")
elseif(CPP_CHECKS STREQUAL "analyze")
  # Some GCC warnings need the optimizer
  cpp_checks_flags(-g -O1 -Wall -Wextra -Wshadow -Wnull-dereference)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wnon-virtual-dtor>"
                      "$<$<COMPILE_LANGUAGE:CXX>:-Woverloaded-virtual>")
else()
  message(FATAL_ERROR "CPP_CHECKS is '${CPP_CHECKS}'; use asan, tsan, valgrind, coverage or analyze")
endif()

# What runs the test programs. CMake has a setting for this since 3.29; before that
# the emulator did the same.
if(cpp_checks_launcher AND CMAKE_VERSION VERSION_LESS 3.29)
  set(CMAKE_CROSSCOMPILING_EMULATOR "${cpp_checks_launcher}")
elseif(cpp_checks_launcher)
  set(CMAKE_TEST_LAUNCHER "${cpp_checks_launcher}")
endif()

# The project is the whole repository, also when its CMakeLists.txt is in a subdirectory.
set(cpp_checks_root "${CMAKE_SOURCE_DIR}")
set(cpp_checks_dir "${CMAKE_SOURCE_DIR}")
while(TRUE)
  if(EXISTS "${cpp_checks_dir}/.git")
    set(cpp_checks_root "${cpp_checks_dir}")
    break()
  endif()
  cmake_path(GET cpp_checks_dir PARENT_PATH cpp_checks_parent)
  if(cpp_checks_parent STREQUAL cpp_checks_dir)
    break()
  endif()
  set(cpp_checks_dir "${cpp_checks_parent}")
endwhile()

# cpp_checks_is_third_party(<result> <absolute path>)
function(cpp_checks_is_third_party result path)
  set(${result} OFF PARENT_SCOPE)
  foreach(own IN LISTS cpp_checks_own_dirs)
    cmake_path(IS_PREFIX own "${path}" NORMALIZE inside)
    if(inside)
      return()
    endif()
  endforeach()
  foreach(third IN LISTS cpp_checks_third_party_dirs)
    cmake_path(IS_PREFIX third "${path}" NORMALIZE inside)
    if(inside)
      set(${result} ON PARENT_SCOPE)
      return()
    endif()
  endforeach()
  cmake_path(IS_PREFIX cpp_checks_root "${path}" NORMALIZE inside)
  if(NOT inside)
    set(${result} ON PARENT_SCOPE)
    return()
  endif()
  # Names above the CMake project do not count, or a project in external/ would have no own code.
  set(base "${cpp_checks_root}")
  cmake_path(IS_PREFIX CMAKE_SOURCE_DIR "${path}" NORMALIZE inside)
  if(inside)
    set(base "${CMAKE_SOURCE_DIR}")
  endif()
  cmake_path(RELATIVE_PATH path BASE_DIRECTORY "${base}" OUTPUT_VARIABLE relative)
  string(REPLACE "/" ";" parts "${relative}")
  foreach(name IN LISTS cpp_checks_third_party_names)
    if(name IN_LIST parts)
      set(${result} ON PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()

# Adds every buildable or header-only target below <dir> to the global property
# CPP_CHECKS_TARGETS. A property, as a recursive function would mix up its variables.
function(cpp_checks_collect_targets dir)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  set_property(GLOBAL APPEND PROPERTY CPP_CHECKS_TARGETS ${targets})
  get_property(children DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    cpp_checks_collect_targets("${child}")
  endforeach()
endfunction()

# Finds a tool that may be installed only with a version in its name, and prefers
# the version of the compiler, which matters for coverage data.
macro(cpp_checks_find_tool variable name)
  string(REGEX MATCH "^[0-9]+" cpp_checks_major "${CMAKE_CXX_COMPILER_VERSION}")
  set(cpp_checks_names ${name}-${cpp_checks_major} ${name})
  foreach(version RANGE 40 14 -1)
    list(APPEND cpp_checks_names ${name}-${version})
  endforeach()
  find_program(${variable} NAMES ${cpp_checks_names} REQUIRED)
endmacro()

# Adds the target coverage-report, and lists what holds the code for llvm-cov.
function(cpp_checks_coverage_report binaries)
  list(TRANSFORM binaries PREPEND "\"-object=")
  list(TRANSFORM binaries APPEND "\"")
  list(JOIN binaries "\n" objects)
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/cpp-checks-objects.txt" CONTENT "${objects}\n")
  if(CPP_CHECKS_SCRIPTED)
    return()
  endif()
  list(JOIN cpp_checks_third_party_names "|" third_party)
  set(third_party ".*/(${third_party})/.*")
  foreach(dir IN LISTS cpp_checks_third_party_dirs)
    string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" dir "${dir}")
    string(APPEND third_party "|${dir}/.*")
  endforeach()
  if("${CMAKE_CXX_COMPILER_ID}${CMAKE_C_COMPILER_ID}" MATCHES "Clang")
    cpp_checks_find_tool(CPP_CHECKS_LLVM_COV llvm-cov)
    cpp_checks_find_tool(CPP_CHECKS_LLVM_PROFDATA llvm-profdata)
    add_custom_target(coverage-report
      COMMAND "${CPP_CHECKS_LLVM_PROFDATA}" merge -sparse "${cpp_checks_profile_dir}" -o coverage.profdata
      COMMAND "${CPP_CHECKS_LLVM_COV}" report -instr-profile=coverage.profdata
              "-ignore-filename-regex=${third_party}" @cpp-checks-objects.txt
      COMMAND "${CPP_CHECKS_LLVM_COV}" show -format=html -output-dir=coverage -show-branches=count
              -instr-profile=coverage.profdata "-ignore-filename-regex=${third_party}" @cpp-checks-objects.txt
      WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" VERBATIM)
  else()
    find_program(CPP_CHECKS_GCOVR gcovr REQUIRED)
    cpp_checks_find_tool(CPP_CHECKS_GCOV gcov)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/coverage")
    add_custom_target(coverage-report
      COMMAND "${CPP_CHECKS_GCOVR}" --root "${CMAKE_SOURCE_DIR}" --exclude "${third_party}"
              --gcov-executable "${CPP_CHECKS_GCOV}"
              --exclude-throw-branches --exclude-unreachable-branches
              --txt - --html-details coverage/index.html "${CMAKE_BINARY_DIR}"
      WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" VERBATIM)
  endif()
endfunction()

# Changes options of a target that get in the way of the checks.
function(cpp_checks_adapt_options target)
  foreach(property COMPILE_OPTIONS INTERFACE_COMPILE_OPTIONS)
    get_target_property(options ${target} ${property})
    if(options)
      # -Wno-error does not cancel -Werror=<name>
      string(REPLACE "-Werror=" "-W" adapted "${options}")
      # Reports have to name the real files. -g stands in, as it is used anyway.
      string(REGEX REPLACE "-f[a-z]+-prefix-map=[^;>]*" "-g" adapted "${adapted}")
      if(NOT adapted STREQUAL options)
        set_property(TARGET ${target} PROPERTY ${property} "${adapted}")
      endif()
    endif()
  endforeach()
endfunction()

# Runs after the project's own CMake code, when all targets exist.
function(cpp_checks_finish)
  set(cpp_checks_own_dirs "")
  foreach(dir IN LISTS CPP_CHECKS_OWN)
    cmake_path(ABSOLUTE_PATH dir BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE)
    list(APPEND cpp_checks_own_dirs "${dir}")
  endforeach()
  set(cpp_checks_third_party_dirs "${CMAKE_BINARY_DIR}")
  set(submodules "")
  if(EXISTS "${cpp_checks_root}/.gitmodules")
    file(STRINGS "${cpp_checks_root}/.gitmodules" submodules REGEX "^[ \t]*path[ \t]*=")
    list(TRANSFORM submodules REPLACE "^[ \t]*path[ \t]*=[ \t]*" "${cpp_checks_root}/")
  endif()
  foreach(dir IN LISTS CPP_CHECKS_THIRD_PARTY submodules)
    cmake_path(ABSOLUTE_PATH dir BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE)
    list(APPEND cpp_checks_third_party_dirs "${dir}")
  endforeach()

  # C++20 projects are scanned for modules even when they have none, which adds
  # compiler flags that clang-tidy does not understand.
  cpp_checks_collect_targets("${CMAKE_SOURCE_DIR}")
  get_property(targets GLOBAL PROPERTY CPP_CHECKS_TARGETS)
  set(uses_modules OFF)
  foreach(target IN LISTS targets)
    get_target_property(sets ${target} CXX_MODULE_SETS)
    get_target_property(std ${target} CXX_MODULE_STD)
    if(sets OR std)
      set(uses_modules ON)
    endif()
  endforeach()

  if(CPP_CHECKS STREQUAL "analyze" AND NOT CPP_CHECKS_SCRIPTED)
    cpp_checks_find_tool(CPP_CHECKS_CLANG_TIDY clang-tidy)
    find_program(CPP_CHECKS_CPPCHECK cppcheck REQUIRED)
    set(tidy "${CPP_CHECKS_CLANG_TIDY}" --extra-arg=-Wno-unknown-warning-option)
    # A project without its own .clang-tidy gets the checks above.
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/.clang-tidy" AND NOT EXISTS "${cpp_checks_root}/.clang-tidy")
      list(APPEND tidy "--checks=${cpp_checks_tidy_checks}")
    endif()
  endif()

  # Linked last, so that its options come after any -Werror from another library.
  # target_link_libraries would fail in projects that use its form without PRIVATE.
  add_library(cpp_checks_last INTERFACE)
  target_compile_options(cpp_checks_last INTERFACE "$<${cpp_checks_c_cxx}:-Wno-error>")

  set(binaries "")
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "UTILITY")
      continue()
    endif()
    get_target_property(dir ${target} SOURCE_DIR)
    cpp_checks_is_third_party(third_party "${dir}")
    if(third_party)
      set_target_properties(${target} PROPERTIES SYSTEM ON)
    endif()
    cpp_checks_adapt_options(${target})
    if(type STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()

    if(NOT uses_modules)
      set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    endif()
    # Each build does one job; the project's own linters would slow it down, and
    # -Werror would stop it on warnings that only appear with these flags.
    set_target_properties(${target} PROPERTIES
      C_CLANG_TIDY "" CXX_CLANG_TIDY "" C_CPPCHECK "" CXX_CPPCHECK ""
      C_INCLUDE_WHAT_YOU_USE "" CXX_INCLUDE_WHAT_YOU_USE "" CXX_CPPLINT ""
      COMPILE_WARNING_AS_ERROR OFF)
    set_property(TARGET ${target} APPEND PROPERTY LINK_LIBRARIES cpp_checks_last)
    if(NOT third_party)
      get_property(flags GLOBAL PROPERTY CPP_CHECKS_FLAGS)
      set_property(TARGET ${target} APPEND PROPERTY COMPILE_OPTIONS ${flags})
      get_property(flags GLOBAL PROPERTY CPP_CHECKS_LINK_FLAGS)
      set_property(TARGET ${target} APPEND PROPERTY LINK_OPTIONS ${flags})
      # Files are chosen and judged one by one
      set_property(TARGET ${target} PROPERTY UNITY_BUILD OFF)
    endif()

    if(third_party)
      target_compile_options(${target} PRIVATE "$<${cpp_checks_c_cxx}:-w>")
      if(CPP_CHECKS STREQUAL "asan")
        target_compile_options(${target} PRIVATE "$<${cpp_checks_c_cxx}:-fno-sanitize=all>")
      elseif(CPP_CHECKS STREQUAL "coverage")
        target_compile_options(${target} PRIVATE
          "$<${cpp_checks_c_cxx}:$<IF:${cpp_checks_is_clang},-fno-profile-instr-generate,-fno-profile-arcs>>"
          "$<${cpp_checks_c_cxx}:$<IF:${cpp_checks_is_clang},-fno-coverage-mapping,-fno-test-coverage>>")
      endif()
      # ThreadSanitizer keeps libraries instrumented: it has to see their locks.
    elseif(CPP_CHECKS STREQUAL "coverage" AND type MATCHES "^(EXECUTABLE|(STATIC|SHARED|MODULE)_LIBRARY)$")
      list(APPEND binaries "$<TARGET_FILE:${target}>")
    elseif(CPP_CHECKS STREQUAL "analyze" AND NOT CPP_CHECKS_SCRIPTED)
      set_target_properties(${target} PROPERTIES
        CXX_CLANG_TIDY "${tidy}"
        CXX_CPPCHECK "${CPP_CHECKS_CPPCHECK};--enable=warning,performance,portability;--inline-suppr;--quiet;--suppress=*:${CMAKE_BINARY_DIR}/*")
    endif()
  endforeach()

  if(CPP_CHECKS STREQUAL "coverage")
    cpp_checks_coverage_report("${binaries}")
  endif()

  # For the plugin's script
  set(language CXX)
  if(NOT CMAKE_CXX_COMPILER_ID)
    set(language C)
  endif()
  file(WRITE "${CMAKE_BINARY_DIR}/cpp-checks.txt"
    "compiler_id=${CMAKE_${language}_COMPILER_ID}\n"
    "compiler=${CMAKE_${language}_COMPILER}\n"
    "compiler_version=${CMAKE_${language}_COMPILER_VERSION}\n"
    "root=${cpp_checks_root}\n"
    "own=${cpp_checks_own_dirs}\n"
    "third_party=${cpp_checks_third_party_dirs}\n"
    "third_party_names=${cpp_checks_third_party_names}\n"
    "tidy_checks=${cpp_checks_tidy_checks}\n")
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL cpp_checks_finish)
