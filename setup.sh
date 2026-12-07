#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 1. Verify C++ build prerequisites (OS-agnostic check with optional auto-install)
check_cxx_deps() {
  local missing=()
  command -v cmake >/dev/null 2>&1 || missing+=("cmake")
  command -v protoc >/dev/null 2>&1 || missing+=("protobuf-compiler")

  # Check if Protobuf C++ headers exist in standard include paths
  if [ ! -f /usr/include/google/protobuf/message.h ] &&
    [ ! -f /usr/local/include/google/protobuf/message.h ] &&
    [ ! -f /opt/homebrew/include/google/protobuf/message.h ]; then
    missing+=("libprotobuf-dev")
  fi

  if [ ${#missing[@]} -eq 0 ]; then
    return 0
  fi

  echo "Missing C++ build dependencies: ${missing[*]}"
  local SUDO=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"

  if command -v apt-get >/dev/null 2>&1; then
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq cmake protobuf-compiler libprotobuf-dev libboost-all-dev
  elif command -v dnf >/dev/null 2>&1; then
    $SUDO dnf install -y cmake protobuf-compiler protobuf-devel boost-devel
  elif command -v brew >/dev/null 2>&1; then
    brew install cmake protobuf boost
  else
    echo "Error: Please install CMake, protoc, Protobuf C++ headers, and Boost via your system package manager or module system."
    exit 1
  fi
}

check_cxx_deps

# 2. Ensure Python 3.12 virtual environment exists via uv (cross-platform, no root needed)
if [ ! -d "$ROOT/.venv" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --python 3.12 "$ROOT/.venv"
fi

# 3. Clone repositories and submodules (rewriting git@github.com: to HTTPS without altering global git config)
GIT_HTTPS=(git -c url."https://github.com".insteadOf="git@github.com:")

while IFS=',' read -r name relpath url revision; do
  [ -z "$name" ] && continue
  echo "Setting up $name"
  if [ ! -d "$ROOT/$relpath/.git" ]; then
    mkdir -p "$(dirname "$ROOT/$relpath")"
    "${GIT_HTTPS[@]}" clone "$url" "$ROOT/$relpath"
  fi
  "${GIT_HTTPS[@]}" -C "$ROOT/$relpath" checkout --detach "$revision"
  "${GIT_HTTPS[@]}" -C "$ROOT/$relpath" submodule update --init --recursive
done <"$ROOT/dependencies.lock"

# 4. Apply ASTRA-sim PR & patches (skipping if already applied)
echo "Applying PR #343 to ASTRA-sim"
git -C "$ROOT/astra-sim" fetch origin pull/343/head
if ! git -C "$ROOT/astra-sim" merge-base --is-ancestor FETCH_HEAD HEAD 2>/dev/null; then
  git -C "$ROOT/astra-sim" -c user.name="Build" -c user.email="build@local" merge --no-edit FETCH_HEAD
fi

echo "Applying allgather constructor patch to ASTRA-sim"
if git -C "$ROOT/astra-sim" apply --check "$ROOT/patches/allgather-local-shard-sizing.patch" 2>/dev/null; then
  git -C "$ROOT/astra-sim" apply "$ROOT/patches/allgather-local-shard-sizing.patch"
fi

echo "Applying allgather fractional mib patch to ASTRA-sim"
if git -C "$ROOT/astra-sim" apply --check "$ROOT/patches/allgather-fractional-mib.patch" 2>/dev/null; then
  git -C "$ROOT/astra-sim" apply "$ROOT/patches/allgather-fractional-mib.patch"
fi

# 5. Allow NS-3 build inside root-only containers (e.g. Docker / Colab)
NS3_SCRIPT="$ROOT/astra-sim/extern/network_backend/ns-3/ns3"
if [ "$(id -u)" -eq 0 ] && [ -f "$NS3_SCRIPT" ]; then
  sed -i.bak 's/^\([[:space:]]*\)refuse_run_as_root()/\1pass # refuse_run_as_root()/g' "$NS3_SCRIPT" && rm -f "${NS3_SCRIPT}.bak"
fi

echo "Setup complete. Run ./build.sh next."
