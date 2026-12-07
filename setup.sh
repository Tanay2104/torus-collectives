#!/bin/bash

ROOT="$(pwd)"

while IFS=',' read -r name relpath url revision; do
  echo "Cloning $name"
  mkdir -p "$(dirname "$relpath")"
  git clone "$url" "$relpath"
  git -C "./$relpath" checkout --detach "$revision"
  git -C "$relpath" submodule update --init --recursive
done <"./dependencies.lock"

echo "Applying PR #343 to ASTRA-sim"
git -C ./astra-sim fetch origin pull/343/head
git -C ./astra-sim -c user.name="Build" -c user.email="build@local" merge --no-edit FETCH_HEAD

echo "Applying allgather constructor patch to ASTRA-sim"
git -C "$ROOT/astra-sim" apply "$ROOT/patches/allgather-local-shard-sizing.patch"

echo "Applying allgather fractional mib patch to ASTRA-sim"
git -C "$ROOT/astra-sim" apply "$ROOT/patches/allgather-fractional-mib.patch"
