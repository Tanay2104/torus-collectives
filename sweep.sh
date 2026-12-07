#!/bin/bash
# sweep-parallel.sh – Parallel grid sweep over DIMS × BANDWIDTHS × LATENCIES × COLL_SIZES.
#
# Same sweep as sweep.sh, but each configuration is one
# job, and up to --jobs jobs run at once. ns-3 is single-threaded per run, so the
# speedup comes from running many configurations side by side.
#
#   ./sweep-parallel.sh                     # jobs = number of cores
#   ./sweep-parallel.sh --jobs 8            # pick the number of parallel jobs
#   ./sweep-parallel.sh --csv /path/out.csv # custom output file
#   ./sweep-parallel.sh --big-first         # run the largest collectives first
#   ./sweep-parallel.sh --dry-run           # print what would run, don't execute
#
# CHOOSING --jobs: each ASTRA-sim run needs RAM. Measure one large config with
#   /usr/bin/time -v bash run.sh ...    (look at "Maximum resident set size")
# then use jobs <= min(cores, total_RAM / peak_RAM_per_run). Too many jobs gets runs
# OOM-killed, which looks like random failures.
#
# HOW IT AVOIDS RACES: workers never write the shared CSV. Each job writes its own
# shard CSV; shards are merged into the main CSV (via sweep-results.py merge) by this
# script alone, at startup (leftovers from an interrupted run), and again at exit,
# including on Ctrl-C. Re-running the script resumes where it left off.
# Pure bash + awk: no Python helper. The merge writes a temp file and renames it, so
# the main CSV is never left truncated.
# Per-job output goes to <csv>.logs/job-N.log instead of being interleaved.
#
# If SIM_TIMEOUT_SECONDS matters for your large configs, export it before running;
# workers inherit it.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── sweep space (edit these) ──────────────────────────────────────────────────
# Bandwidths are decimal GB/s per directed torus link; latencies are ns per hop.

DIMS_LIST=(
  "4 4"
  "2 8"
  "8 2" # Ideally should be nearly same as 2x8
  "4 8"
  "8 4" # Ideally should be nearly same as 4x8
)

BANDWIDTHS_LIST=(
  "10 10"
  "100 100"
  "1000 1000"
  "50 100"
  "10 100"
  "1 100"
)

LATENCIES_LIST=(
  "10 10"
  "100 100"
  "1000 1000"
  "10000 10000"
)

COLL_SIZE_LIST=(
  # Existing sizes in MiB.
  1
  4
  16
  64
  # 1 KiB, 16 KiB, and 256 KiB expressed exactly as MiB.
  0.0009765625
  0.015625
  0.25
)

# ── options ───────────────────────────────────────────────────────────────────
CSV_FILE="$SCRIPT_DIR/results.csv"
DRY_RUN=false
JOBS="$(nproc 2>/dev/null || echo 4)"
SORT_FLAGS="-g" # cheap (small collectives) first; --big-first reverses

while [[ $# -gt 0 ]]; do
  case $1 in
  --csv)
    CSV_FILE="$2"
    shift 2
    ;;
  --jobs)
    JOBS="$2"
    shift 2
    ;;
  --big-first)
    SORT_FLAGS="-gr"
    shift
    ;;
  --dry-run)
    DRY_RUN=true
    shift
    ;;
  *)
    echo "Unknown argument: $1" >&2
    exit 1
    ;;
  esac
done

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--jobs must be a positive integer (got '$JOBS')" >&2
  exit 1
fi

CSV_HEADER="algorithm,sim_backend,dims,bandwidths,latencies,collsize,time"
SHARD_DIR="${CSV_FILE%.csv}.shards"
LOG_DIR="${CSV_FILE%.csv}.logs"
STATE_DIR="$SHARD_DIR/state"

# Collective sizes, ordered by cost.
mapfile -t SORTED_CS < <(printf '%s\n' "${COLL_SIZE_LIST[@]}" | sort $SORT_FLAGS)

N_DIMS=${#DIMS_LIST[@]}
N_BW=${#BANDWIDTHS_LIST[@]}
N_LAT=${#LATENCIES_LIST[@]}
N_CZ=${#SORTED_CS[@]}
TOTAL=$((N_DIMS * N_BW * N_LAT * N_CZ))

# ── helpers ───────────────────────────────────────────────────────────────────
# Null-delimited job lines: "idx|dims|bw|lat|coll_size". Sizes outermost so cheap
# configurations finish first (or last, with --big-first).
gen_jobs() {
  local idx=0 CS DIMS BW LAT
  for CS in "${SORTED_CS[@]}"; do
    for DIMS in "${DIMS_LIST[@]}"; do
      for BW in "${BANDWIDTHS_LIST[@]}"; do
        for LAT in "${LATENCIES_LIST[@]}"; do
          idx=$((idx + 1))
          printf '%s|%s|%s|%s|%s\0' "$idx" "$DIMS" "$BW" "$LAT" "$CS"
        done
      done
    done
  done
}

# Is this config finished in the CSV?  Prints "<custom> <ring>" as yes/no words.
#   custom = spst and forestcoll each present on both analytical and ns3 (4 rows)
#   ring   = native_ring present on ns3; run.sh produces all five rows.
# Fields are compared as exact strings, so sizes/dims must be written in the CSV the
# same way as in the arrays above (e.g. 0.25, not 0.250). Optional quotes are ignored.
config_status() {
  local csv="$1" dims="$2" bw="$3" lat="$4" cs="$5"
  if [[ ! -s "$csv" ]]; then
    echo "no no"
    return
  fi
  awk -F, -v d="$dims" -v b="$bw" -v l="$lat" -v c="$cs" '
    { for (i = 1; i <= NF; i++) gsub(/"/, "", $i) }
    ($3 "") == (d "") && ($4 "") == (b "") && ($5 "") == (l "") && ($6 "") == (c "") {
      if (($1 == "spst" || $1 == "forestcoll") && ($2 == "analytical" || $2 == "ns3")) seen[$1 "," $2] = 1
      if ($1 == "native_ring" && $2 == "ns3") ring = 1
    }
    END {
      n = 0
      for (k in seen) n++
      print (n == 4 ? "yes" : "no"), (ring ? "yes" : "no")
    }' "$csv"
}
export -f config_status

# Merge CSVs into the first one, deduplicating on (algorithm, backend, dims,
# bandwidths, latencies, collsize); on a clash the later file wins. Writes to a temp
# file and renames it, so an interrupt can never leave a truncated CSV.
merge_csv() {
  local dest="$1"
  shift
  local tmp
  tmp="$(mktemp "$dest.XXXXXX")" || return 1
  awk -F, -v hdr="$CSV_HEADER" '
    BEGIN { print hdr }
    FNR == 1 {
      if ($0 == hdr) next
      print "unexpected CSV header in " FILENAME ": " $0 > "/dev/stderr"
      bad = 1; exit 1
    }
    {
      k = $0; gsub(/"/, "", k); split(k, f, ",")
      key = f[1] "," f[2] "," f[3] "," f[4] "," f[5] "," f[6]
      if (!(key in row)) order[++n] = key
      row[key] = $0
    }
    END {
      if (bad) exit 1
      for (i = 1; i <= n; i++) print row[order[i]]
    }' "$dest" "$@" >"$tmp" && mv "$tmp" "$dest" || {
    rm -f "$tmp"
    return 1
  }
}

# Fold finished shards into the main CSV. Only ever called from the main process.
merge_shards() {
  local shard rows
  shopt -s nullglob
  for shard in "$SHARD_DIR"/job-*.csv; do
    rows=$(($(wc -l <"$shard") - 1))
    if ((rows > 0)); then
      if merge_csv "$CSV_FILE" "$shard"; then
        rm -f "$shard"
      else
        echo "  ! merge failed for $shard (kept for inspection)" >&2
      fi
    else
      rm -f "$shard"
    fi
  done
  shopt -u nullglob
}

# Start runs at least ~1 s apart, in case run.sh names its run directory by timestamp.
stagger() {
  command -v flock >/dev/null 2>&1 || return 0
  (
    flock 9
    sleep 1.1
  ) 9>"$SHARD_DIR/.start.lock"
}

run_one() {
  local IDX="$1" DIMS="$2" BW="$3" LAT="$4" CS="$5"
  local shard="$SHARD_DIR/job-$IDX.csv" log="$LOG_DIR/job-$IDX.log"
  local label="dims=[$DIMS] bw=[$BW] lat=[$LAT] cs=[$CS]"
  local CUSTOM_DONE="" RING_DONE="" failed="" start elapsed done_n

  read -r CUSTOM_DONE RING_DONE < <(config_status "$CSV_FILE" "$DIMS" "$BW" "$LAT" "$CS")

  if [[ "$CUSTOM_DONE" == yes && "$RING_DONE" == yes ]]; then
    echo skipped >"$STATE_DIR/$IDX"
    done_n=$(find "$STATE_DIR" -type f | wc -l)
    printf '[%d/%d] skipped (already complete)  %s\n' "$done_n" "$TOTAL" "$label"
    return 0
  fi

  stagger
  : >"$log"
  echo "$CSV_HEADER" >"$shard"
  start=$(date +%s)

  if [[ "$CUSTOM_DONE" != yes || "$RING_DONE" != yes ]]; then
    bash "$SCRIPT_DIR/run.sh" --dims "$DIMS" --bandwidths "$BW" --latencies "$LAT" \
      --coll-size "$CS" --csv "$shard" >>"$log" 2>&1 || failed="custom"
  fi

  elapsed=$(($(date +%s) - start))
  if [[ -n "$failed" ]]; then
    echo "failed:$failed:$label:log=$log" >"$STATE_DIR/$IDX"
    done_n=$(find "$STATE_DIR" -type f | wc -l)
    printf '[%d/%d] FAILED (%s, %ss)  %s  -> %s\n' "$done_n" "$TOTAL" "$failed" "$elapsed" "$label" "$log" >&2
  else
    echo ok >"$STATE_DIR/$IDX"
    done_n=$(find "$STATE_DIR" -type f | wc -l)
    printf '[%d/%d] ok (%ss)  %s\n' "$done_n" "$TOTAL" "$elapsed" "$label"
  fi
  return 0
}

# ── dry run ───────────────────────────────────────────────────────────────────
if $DRY_RUN; then
  echo "[DRY RUN] $TOTAL configurations, up to $JOBS in parallel, output: $CSV_FILE"
  while IFS= read -r -d '' line; do
    IFS='|' read -r IDX D B L C <<<"$line"
    echo "[$IDX/$TOTAL]"
    echo "  bash $SCRIPT_DIR/run.sh --dims \"$D\" --bandwidths \"$B\" --latencies \"$L\" --coll-size \"$C\" --csv <shard>"
  done < <(gen_jobs)
  exit 0
fi

# ── setup ─────────────────────────────────────────────────────────────────────
mkdir -p "$(dirname "$CSV_FILE")" "$SHARD_DIR" "$LOG_DIR"
if [[ ! -s "$CSV_FILE" ]]; then echo "$CSV_HEADER" >"$CSV_FILE"; fi

# Save anything an earlier interrupted run left in shards, then start a clean state dir.
merge_shards
rm -rf "$STATE_DIR"
mkdir -p "$STATE_DIR"

# Always fold shards back in, even on Ctrl-C, so finished work is never lost.
trap 'merge_shards' EXIT
trap 'echo; echo "Interrupted; merging finished results..." >&2; exit 130' INT TERM

echo "════════════════════════════════════════════════════════════════"
echo " Sweep: $N_DIMS DIMS × $N_BW bandwidths × $N_LAT latencies × $N_CZ coll sizes = $TOTAL configurations"
echo " Parallel jobs: $JOBS   Output: $CSV_FILE   Logs: $LOG_DIR"
echo "════════════════════════════════════════════════════════════════"

export -f run_one stagger
export SCRIPT_DIR CSV_FILE CSV_HEADER SHARD_DIR LOG_DIR STATE_DIR TOTAL

# ── main loop ─────────────────────────────────────────────────────────────────
gen_jobs | xargs -0 -n1 -P "$JOBS" bash -c \
  'IFS="|" read -r IDX D B L C <<<"$1"; run_one "$IDX" "$D" "$B" "$L" "$C"' _ || true

# ── final summary ─────────────────────────────────────────────────────────────
merge_shards
trap - EXIT

SKIPPED=$(grep -lx skipped "$STATE_DIR"/* 2>/dev/null | wc -l)
FAILED=$(grep -l '^failed:' "$STATE_DIR"/* 2>/dev/null | wc -l)
echo "════════════════════════════════════════════════════════════════"
echo " Sweep complete: $((TOTAL - FAILED - SKIPPED)) ran ok, $SKIPPED already complete, $FAILED failed"
if ((FAILED > 0)); then
  echo " Failed configurations (rerun this script to retry just these):"
  grep -h '^failed:' "$STATE_DIR"/* | while IFS=: read -r _ kind label logpath; do
    echo "   - $label  [$kind]  ${logpath#log=}"
  done
fi
echo " Results → $CSV_FILE"
echo " Rows in CSV: $(($(wc -l <"$CSV_FILE") - 1))"
echo "════════════════════════════════════════════════════════════════"
