# Configures and builds this directory from scratch, so that no cached setting survives.
#   cmake -D BUILD_DIR=<dir> -D GENERATOR=<name> -D OPTIONS=<list> -P build.cmake
execute_process(
  COMMAND "${CMAKE_COMMAND}" --fresh -G "${GENERATOR}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${BUILD_DIR}" ${OPTIONS}
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD_DIR}" COMMAND_ERROR_IS_FATAL ANY)
