import { execFileSync } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { defineConfig } from "varde";

// Every namespace has its own include folder, <name>/include. Finding them here means that
// the headers of a new namespace are checked and shown without a change to this file.
const root = new URL("../", import.meta.url);
const includes = readdirSync(root, { withFileTypes: true })
  .filter((entry) => entry.isDirectory() && existsSync(new URL(`${entry.name}/include/ansatz`, root)))
  .map((entry) => `../${entry.name}/include`);

// core/mpi.hpp includes <mpi.h>. The compiler wrapper of any MPI library tells where it is.
const mpi = execFileSync("mpicxx", ["-show"], { encoding: "utf8" });
const mpiIncludes = [...mpi.matchAll(/-I\s*(\S+)/g)].map((match) => match[1]);

export default defineConfig({
  headers: includes.map((folder) => `${folder}/ansatz/**/*.hpp`),
  namespaces: ["ansatz"],
  compile: {
    includes: [...includes, ...mpiIncludes, ".varde/alpaka/include"], // the last from setup.sh, for core/alpaka.hpp
    // CMake sets these, see core/CMakeLists.txt. The site shows the default sizes.
    defines: [
      "ANSATZ_GLOBAL_INDEX_BITS=64",
      "ANSATZ_LOCAL_INDEX_BITS=32",
      "ALPAKA_DISABLE_HWLOC",
      "ALPAKA_DISABLE_TBB",
      "ALPAKA_DISABLE_STD_SIMD",
    ],
  },
  // Guides show parts of tests/guides/ and of a whole program, so that their code is compiled and run.
  examples: ["../tests", "../examples"],
  repo: "https://github.com/dannylong-math/ansatz",
  lint: { undocumented: true },
  strict: "always", // the same result on every computer as in CI
});
