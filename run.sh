#!/bin/bash
set -euo pipefail

ROOT="$(pwd)"
cd "$ROOT"
source "$ROOT/.venv/bin/activate"

DIMS="4 4"
BANDWIDTHS="50 50"
LATENCIES="100 100"
COLL_SIZE_MB=1
COLL_SIZE_BYTES=1048576
PIPELINE_Q=""
CHANNELS=""
NPU_COUNT=1
CSV_FILE="results.csv"
SIM_TIMEOUT_SECONDS=${SIM_TIMEOUT_SECONDS:-600}
RUNS_DIR=${RUNS_DIR:-"$ROOT/runs"}
RATE_RETRY_MAX=5
RATE_RETRY_FACTOR=1.05

export PYTHONPATH="$ROOT/tools/collectiveapi/msccl-tools:$ROOT:$ROOT/astra-sim:$ROOT/astra-sim/extern/graph_frontend${PYTHONPATH:+:$PYTHONPATH}"

while [[ $# -gt 0 ]]; do
  case $1 in
  --dims)
    DIMS=$2
    shift 2
    ;;
  --bandwidths)
    BANDWIDTHS=$2
    shift 2
    ;;
  --latencies)
    LATENCIES=$2
    shift 2
    ;;
  --coll-size)
    COLL_SIZE_MB=$2
    COLL_SIZE_BYTES=$(awk -v mib="$COLL_SIZE_MB" 'BEGIN { printf "%.0f", mib * 1048576 }')
    shift 2
    ;;
  --coll-size-bytes)
    COLL_SIZE_BYTES=$2
    COLL_SIZE_MB=$(python -c 'from decimal import Decimal; import sys; print(format(Decimal(sys.argv[1])/Decimal(1048576), "f"))' "$COLL_SIZE_BYTES")
    shift 2
    ;;
  --pipeline-q)
    PIPELINE_Q=$2
    shift 2
    ;;
  --channels)
    CHANNELS=$2
    shift 2
    ;;
  --csv)
    CSV_FILE=$2
    shift 2
    ;;
  -h | --help)
    echo 'Usage: ./run.sh [--dims "4 4"] [--bandwidths "50 50"] [--latencies "100 100"] [--coll-size MiB | --coll-size-bytes BYTES] [--pipeline-q Q] [--channels N] [--csv FILE]'
    exit 0
    ;;
  *)
    echo "Unknown argument: $1" >&2
    exit 2
    ;;
  esac
done

if [[ -n "$PIPELINE_Q" && ! "$PIPELINE_Q" =~ ^[1-9][0-9]*$ ]]; then
  echo "--pipeline-q must be a positive integer (got '$PIPELINE_Q')" >&2
  exit 2
fi
if [[ -n "$CHANNELS" && ! "$CHANNELS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--channels must be a positive integer (got '$CHANNELS')" >&2
  exit 2
fi

SOLVE_Q_ARGS=()
if [[ -n "$PIPELINE_Q" ]]; then
  SOLVE_Q_ARGS+=(--pipeline-q "$PIPELINE_Q")
fi
if [[ -n "$CHANNELS" ]]; then
  SOLVE_Q_ARGS+=(--channels "$CHANNELS")
fi

for dim in $DIMS; do
  NPU_COUNT=$((NPU_COUNT * dim))
done

mkdir -p "$RUNS_DIR"
RUN_DIR=$(mktemp -d "$RUNS_DIR/run-XXXXXX")
mkdir -p "$RUN_DIR/scratch" "$RUN_DIR/workload" \
  "$RUN_DIR/spst-torus-et" "$RUN_DIR/forestcoll-torus-et" \
  "$RUN_DIR/optccl-torus-et"
PREFIX_XML="$RUN_DIR/torus"

printf 'Run files: %s\n' "$RUN_DIR"
printf 'Config: dims=[%s] bandwidths=[%s] GB/s per link latencies=[%s] ns/hop npus=%s coll-size=%s bytes (%s MiB)\n' \
  "$DIMS" "$BANDWIDTHS" "$LATENCIES" "$NPU_COUNT" "$COLL_SIZE_BYTES" "$COLL_SIZE_MB"

OPTCCL_TOPOLOGY="$RUN_DIR/optccl-topology.json"
OPTCCL_CONFIG="$RUN_DIR/optccl.toml"
OPTCCL_RESULT="$RUN_DIR/optccl-result.json"
OPTCCL_LOG="$RUN_DIR/optccl.log"
OPTCCL_CACHE_DIR="${TMPDIR:-/tmp}/torus-collectives-optccl-cache"
read -r -a DIM_ARRAY <<<"$DIMS"
read -r -a BW_ARRAY <<<"$BANDWIDTHS"
OPTCCL_TIME_STEPS=0
for dim in "${DIM_ARRAY[@]}"; do
  OPTCCL_TIME_STEPS=$((OPTCCL_TIME_STEPS + dim / 2))
done
python "$ROOT/tools/torus_topo_to_optccl_topo.py" --dims "${DIM_ARRAY[@]}" \
  --bandwidths "${BW_ARRAY[@]}" --output "$OPTCCL_TOPOLOGY"
OPTCCL_TOTAL_KIB=$(((COLL_SIZE_BYTES + 1023) / 1024))
OPTCCL_CHUNK_DIV=${OPTCCL_CHUNK_DIV:-128}
OPTCCL_CHUNK_KIB=$((OPTCCL_TOTAL_KIB / OPTCCL_CHUNK_DIV))
((OPTCCL_CHUNK_KIB < 1)) && OPTCCL_CHUNK_KIB=1
OPTCCL_STEP_SCHEDULE_K=${OPTCCL_STEP_SCHEDULE_K:-20}
cat >"$OPTCCL_CONFIG" <<SETTINGS
[algorithm]
time_steps = $OPTCCL_TIME_STEPS
n_workers = 1

[solver]
rate_retry_max = $RATE_RETRY_MAX
rate_retry_factor = $RATE_RETRY_FACTOR

[output]
total_data_size = $OPTCCL_TOTAL_KIB
uniform_chunk_size = $OPTCCL_CHUNK_KIB
step_schedule_K = $OPTCCL_STEP_SCHEDULE_K
expand_schedule_symmetry = true

[topology]
topology_cache_dir = "$OPTCCL_CACHE_DIR"
SETTINGS
if ! GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-"$HOME/gurobi.lic"} \
  "$ROOT/.venv/bin/optccl" run all_gather "$OPTCCL_TOPOLOGY" 1 \
  --config "$OPTCCL_CONFIG" --write-schedule -o "$OPTCCL_RESULT" \
  >"$OPTCCL_LOG" 2>&1; then
  cat "$OPTCCL_LOG" >&2
  exit 1
fi
python "$ROOT/tools/optccl_schedule_to_msccl.py" \
  "$OPTCCL_RESULT" "$RUN_DIR/torus-optccl.xml"

(
  cd "$RUN_DIR"
  python "$ROOT/tools/solve.py" \
    --dims $DIMS \
    --bandwidths $BANDWIDTHS \
    --latencies $LATENCIES \
    --coll-size-mb "$COLL_SIZE_MB" \
    "${SOLVE_Q_ARGS[@]}"
)

PROTO_DIR="$ROOT/astra-sim/extern/graph_frontend/chakra/schema/protobuf"
PROTO_OUT="$RUN_DIR/python/chakra/schema/protobuf"
PROTO_ASTRA_OUT="$RUN_DIR/python/extern/graph_frontend/chakra/schema/protobuf"
mkdir -p "$PROTO_OUT"
python -m grpc_tools.protoc \
  --proto_path="$PROTO_DIR" \
  --python_out="$PROTO_OUT" \
  "$PROTO_DIR/et_def.proto"
mkdir -p "$PROTO_ASTRA_OUT"
cp "$PROTO_OUT/et_def_pb2.py" "$PROTO_ASTRA_OUT/"
export PYTHONPATH="$RUN_DIR/python:$PYTHONPATH"

python "$ROOT/tools/collectiveapi/chakra_converter/et_converter.py" \
  --input_filename "$PREFIX_XML-spst.xml" \
  --output_filename "$RUN_DIR/spst-torus-et/spst-torus" \
  --log_filename "$RUN_DIR/spst-converter.log" &
python "$ROOT/tools/collectiveapi/chakra_converter/et_converter.py" \
  --input_filename "$PREFIX_XML-forestcoll.xml" \
  --output_filename "$RUN_DIR/forestcoll-torus-et/forestcoll-torus" \
  --log_filename "$RUN_DIR/forestcoll-converter.log" &
python "$ROOT/tools/collectiveapi/chakra_converter/et_converter.py" \
  --input_filename "$RUN_DIR/torus-optccl.xml" \
  --output_filename "$RUN_DIR/optccl-torus-et/optccl-torus" \
  --log_filename "$RUN_DIR/optccl-converter.log" &

wait

python "$ROOT/tools/gen_physical_topo.py" \
  --dims $DIMS --bandwidths $BANDWIDTHS --latencies $LATENCIES \
  --output "$RUN_DIR/topo.txt"
python "$ROOT/tools/gen_logical_topo.py" \
  --dims $DIMS \
  --output "$RUN_DIR/logical.json"

printf '0\n' >"$RUN_DIR/scratch/flow.txt"

{
  echo "$NPU_COUNT"
  for ((rank = 0; rank < NPU_COUNT; rank++)); do printf '%s ' "$rank"; done
  echo
} >"$RUN_DIR/scratch/trace.txt"

# ASTRA-Sim's fractional-MiB patch keeps the requested byte count for this workload.
(
  cd "$RUN_DIR/workload"
  python "$ROOT/astra-sim/examples/workload/microbenchmarks/generator_scripts/all_gather.py" \
    --npus-count "$NPU_COUNT" --coll-size "$COLL_SIZE_MB"
)
WORKLOAD="$RUN_DIR/workload/all_gather/${NPU_COUNT}npus_$(printf '%g' "$COLL_SIZE_MB")MB/all_gather"

for algorithm in spst forestcoll native-ring; do
  sed \
    -e "s|@OUTPUT_DIR@|$RUN_DIR|g" \
    -e "s|scratch/mix.tr|scratch/$algorithm-mix.tr|g" \
    -e "s|scratch/fct.txt|scratch/$algorithm-fct.txt|g" \
    -e "s|scratch/pfc.txt|scratch/$algorithm-pfc.txt|g" \
    -e "s|scratch/qlen.txt|scratch/$algorithm-qlen.txt|g" \
    "$ROOT/settings/config.txt.in" >"$RUN_DIR/config-$algorithm.txt"
done
sed \
  -e "s|@OUTPUT_DIR@|$RUN_DIR|g" \
  -e 's|/spst-torus-et/spst-torus|/optccl-torus-et/optccl-torus|' \
  "$ROOT/settings/system-spst.json.in" >"$RUN_DIR/system-optccl.json"
sed \
  -e "s|@OUTPUT_DIR@|$RUN_DIR|g" \
  -e 's|scratch/mix.tr|scratch/optccl-mix.tr|g' \
  -e 's|scratch/fct.txt|scratch/optccl-fct.txt|g' \
  -e 's|scratch/pfc.txt|scratch/optccl-pfc.txt|g' \
  -e 's|scratch/qlen.txt|scratch/optccl-qlen.txt|g' \
  "$ROOT/settings/config.txt.in" >"$RUN_DIR/config-optccl.txt"
sed "s|@OUTPUT_DIR@|$RUN_DIR|g" "$ROOT/settings/system-spst.json.in" >"$RUN_DIR/system-spst.json"
sed "s|@OUTPUT_DIR@|$RUN_DIR|g" "$ROOT/settings/system-forestcoll.json.in" >"$RUN_DIR/system-forestcoll.json"
DIM_COUNT=$(wc -w <<<"$DIMS")
RING_IMPL=$(printf '"ring", %.0s' $(seq 1 "$DIM_COUNT"))
RING_IMPL=${RING_IMPL%, }
sed -e "s|@OUTPUT_DIR@|$RUN_DIR|g" -e "s|@RING_IMPL@|$RING_IMPL|g" \
  "$ROOT/settings/system-native-ring.json.in" >"$RUN_DIR/system-native-ring.json"

NS_SIMULATOR="$ROOT/astra-sim/extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-default"

run_ns_simulator() {
  local system_config=$1 network_config=$2 log_file=$3
  (
    cd "$RUN_DIR"
    timeout "${SIM_TIMEOUT_SECONDS}s" "$NS_SIMULATOR" \
      --workload-configuration="$WORKLOAD" \
      --system-configuration="$RUN_DIR/$system_config" \
      --network-configuration="$RUN_DIR/$network_config" \
      --logical-topology-configuration=$RUN_DIR/logical.json \
      --remote-memory-configuration="$ROOT/settings/no_mem_expansion.json" \
      >"$RUN_DIR/$log_file"
  )
}

run_ns_simulator system-spst.json config-spst.txt spst-ns3.log &
SPST_PID=$!
run_ns_simulator system-forestcoll.json config-forestcoll.txt forestcoll-ns3.log &
FORESTCOLL_PID=$!
run_ns_simulator system-native-ring.json config-native-ring.txt native-ring-ns3.log &
NATIVE_RING_PID=$!
run_ns_simulator system-optccl.json config-optccl.txt optccl-ns3.log &
OPTCCL_PID=$!

wait "$SPST_PID"
wait "$FORESTCOLL_PID"
wait "$NATIVE_RING_PID"
wait "$OPTCCL_PID"

get_max_wall_time() {
  awk '/Wall time:/ && $NF + 0 > max {max=$NF + 0} END {if (max > 0) print max}' "$1"
}
SPST_NS3_TIME=$(get_max_wall_time "$RUN_DIR/spst-ns3.log")
FORESTCOLL_NS3_TIME=$(get_max_wall_time "$RUN_DIR/forestcoll-ns3.log")
NATIVE_RING_NS3_TIME=$(get_max_wall_time "$RUN_DIR/native-ring-ns3.log")
OPTCCL_NS3_TIME=$(get_max_wall_time "$RUN_DIR/optccl-ns3.log")

printf 'NS3\n\tSPST: %s cycles\n\tForestColl: %s cycles\n\tNative ring: %s cycles\n' \
  "$SPST_NS3_TIME" "$FORESTCOLL_NS3_TIME" "$NATIVE_RING_NS3_TIME"
printf '\tOptCCL dependency replay: %s cycles\n' "$OPTCCL_NS3_TIME"

if [[ ! -f "$CSV_FILE" ]]; then
  echo 'algorithm,sim_backend,dims,bandwidths,latencies,collsize,time' >"$CSV_FILE"
fi
printf 'spst,ns3,"%s","%s","%s",%s,%s\n' "$DIMS" "$BANDWIDTHS" "$LATENCIES" "$COLL_SIZE_MB" "$SPST_NS3_TIME" >>"$CSV_FILE"
printf 'forestcoll,ns3,"%s","%s","%s",%s,%s\n' "$DIMS" "$BANDWIDTHS" "$LATENCIES" "$COLL_SIZE_MB" "$FORESTCOLL_NS3_TIME" >>"$CSV_FILE"
printf 'native_ring,ns3,"%s","%s","%s",%s,%s\n' "$DIMS" "$BANDWIDTHS" "$LATENCIES" "$COLL_SIZE_MB" "$NATIVE_RING_NS3_TIME" >>"$CSV_FILE"
printf 'optccl_dependency_replay,ns3,"%s","%s","%s",%s,%s\n' \
  "$DIMS" "$BANDWIDTHS" "$LATENCIES" "$COLL_SIZE_MB" "$OPTCCL_NS3_TIME" >>"$CSV_FILE"
