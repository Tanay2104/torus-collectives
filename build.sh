#!/bin/bash

ROOT="$(pwd)"
source "$ROOT/.venv/bin/activate"

if [[ "$(python3 --version)" != Python\ 3.12.* && "$(python3 --version)" != Python\ 3.13.* ]]; then
  echo "Need Python 3.13"
  exit 1
fi

ASTRA_ROOT="$ROOT/astra-sim"
NS3_DIR="$ASTRA_ROOT/extern/network_backend/ns-3"
CHAKRA_PROTO_DIR="$ASTRA_ROOT/extern/graph_frontend/chakra/schema/protobuf"

protoc "$CHAKRA_PROTO_DIR/et_def.proto" \
  --proto_path="$CHAKRA_PROTO_DIR" \
  --cpp_out="$CHAKRA_PROTO_DIR"

cd "$NS3_DIR"
./ns3 configure --enable-mpi
./ns3 build AstraSimNetwork --jobs 4

python -m pip install \
  grpcio-tools==1.70.0 \
  networkx \
  "$ROOT/astra-sim/extern/graph_frontend/chakra" \
  "$ROOT/tools/collectiveapi/msccl-tools"
