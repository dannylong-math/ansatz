#!/usr/bin/env bash
# Installs what the site needs, in this folder only. Run it again after a pull that changes
# this file or package-lock.json.
#
# varde, which reads the headers, is not on npm. This builds the commit below into
# .varde/package, where package.json expects it. Needs Node.js, and Bun to build varde.
set -euo pipefail

varde_commit=abe2106b062ed489f3a58388b23cc23b464852b8

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "$(cat .varde/commit 2>/dev/null)" != "$varde_commit" ]]; then
  rm -rf .varde
  git init --quiet .varde/source
  (
    cd .varde/source
    git fetch --quiet --depth 1 https://github.com/dannylong-math/varde.git "$varde_commit"
    git checkout --quiet FETCH_HEAD
    bun install --frozen-lockfile
    node scripts/build.js
    npm pack --silent --pack-destination ..
  )
  # Only the packed files: varde's own node_modules has a second copy of Astro.
  tar -xzf .varde/varde-*.tgz -C .varde
  rm -rf .varde/source .varde/varde-*.tgz
  echo "$varde_commit" > .varde/commit
fi

npm ci
