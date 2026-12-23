# Torus collectives

This repo contains the implementation of an shortest path tree based all-gather algorithm, a MSCCL based lowerer from tree schedules to the MSCCL XML, and the simulation, comparison alongside forestcoll, OptCCL and ASTRA's built-in per-dimension ring algorithms. Note that only OptCCL dependecy replay is done, not exact time based scheduling. For starting a simulation, first do `./setup.sh`, followed by `./build.sh`, and `run.sh` to run the three algorithms on various dimensions, bandwidths, latencies and collective sizes. Use `./sweep.sh` for sweeping various values. Results for a `4x4` torus are already present in results/4x4/results.csv. For continuing other simulation, copy all calculated results into `./results.csv`, and then start sweep. This allows the script to skip over already done simulations.

OptCCL rate retries can be enabled with `RATE_RETRY_MAX` (default `0`, disabled); `RATE_RETRY_FACTOR` defaults to `1.01`. For example, `RATE_RETRY_MAX=5 ./run.sh` retries infeasible Dantzig-Wolfe solves up to five times, multiplying the requested rate by the factor after each Phase 1 infeasibility. The final bumped rate is reported by OptCCL.

## Staged pipeline model

`tools/solve.py` searches integer `q` values using the input tree schedule. For each stage it sums the bytes assigned to each directed link and charges `alpha * ceil(messages / p)` on that link, then takes the slowest link. Here `alpha` is twice the configured one-hop latency, and `p` is the per-peer channel count. The schedule family weight is `Cs[root, family] / k`; each of its `q` copies carries `1/q` of those bytes. The chosen `q` minimizes the sum of stage times.

The channel count is the largest number of messages on one directed link across any window of `min(q, tree_height)` consecutive depths. It is capped at 32 channels per peer and `floor(108 / (2 * degree))` channels per peer. These resource limits are assumptions from the ForestColl implementation. The ASTRA-sim and ns-3 runs do not model GPU threadblock occupancy, so this channel calculation is a schedule-model input, not hardware validation.

To compare calculated q with fixed q=1, 2, and 4 on two representative cases, run:

```bash
./.venv/bin/python tools/compare_pipeline_q.py
```

The cases cover 4×4 at 100 GB/s and 100 ns with 1 and 4 MiB; 4×4 at 1000 GB/s and 10 ns with 1 MiB; 2×16 at 100 GB/s and 1000 ns with 1 MiB; and 2×16 at 10 GB/s and 10000 ns with 1 MiB. The script saves per-run logs and artifacts under a timestamped directory in `runs/pipeline-q-comparison/` and writes `comparison.csv` there. The CSV records requested q, selected q, channel count, and simulated times for SPST and ForestColl. It records the ring and OptCCL baselines once per case; those algorithms do not use this q.
