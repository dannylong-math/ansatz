import { existsSync, readdirSync } from "node:fs";
import { defineConfig } from "varde";

// Every namespace has its own include folder, <name>/include. Finding them here means that
// the headers of a new namespace are checked and shown without a change to this file.
const root = new URL("../", import.meta.url);
const includes = readdirSync(root, { withFileTypes: true })
  .filter((entry) => entry.isDirectory() && existsSync(new URL(`${entry.name}/include/ansatz`, root)))
  .map((entry) => `../${entry.name}/include`);
includes.push("../include");

export default defineConfig({
  headers: includes.map((folder) => `${folder}/ansatz/**/*.hpp`),
  namespaces: ["ansatz"],
  compile: {
    includes: [...includes, ".varde/alpaka/include"], // for core/alpaka.hpp, from setup.sh
    // CMake sets these, see core/CMakeLists.txt. The site shows the default sizes.
    defines: [
      "ANSATZ_GLOBAL_INDEX_BITS=64",
      "ANSATZ_LOCAL_INDEX_BITS=32",
      "ALPAKA_DISABLE_HWLOC",
      "ALPAKA_DISABLE_TBB",
      "ALPAKA_DISABLE_STD_SIMD",
    ],
  },
  examples: ["../tests"], // guides show parts of tests/guides/, so that their code is compiled and run
  repo: "https://github.com/dannylong-math/ansatz",
  lint: { undocumented: true },
  strict: "always", // the same result on every computer as in CI
});
