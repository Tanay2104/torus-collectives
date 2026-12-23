import argparse
from algorithms.spst.torus import (
    rank_schedule,
    torus_topology,
    solve_spst,
)
from algorithms.forestcoll.pipeline_allgather import (
    optimal_pipeline_spanning_trees as solve_forestcoll,
)
from algorithms.spst.msccldsl import allgather_trees
from math import prod
from algorithms.spst.pipelining import (
    choose_pipeline_q,
    needed_channels,
    pipeline_expand_schedule,
    stage_cost,
)


def solve(dims, arc_capacities, latencies, coll_size_mb, solver, filename,
          pipeline_q=None, fixed_channels=None):
    G, compute_nodes = torus_topology(dims, arc_capacities)
    shard_bytes = int(coll_size_mb * 1024**2)
    node_count = prod(dims)

    (U, k), (Ts, Cs) = solver(G, compute_nodes)
    Ts, Cs = rank_schedule(Ts, Cs)
    degree = sum(1 if size == 2 else 2 for size in dims)
    alpha_seconds = 2 * latencies[0] * 1e-9
    if pipeline_q is None:
        q, predicted_seconds = choose_pipeline_q(
            Ts,
            Cs,
            k,
            shard_bytes,
            dims,
            arc_capacities,
            alpha_seconds=alpha_seconds,
            degree=degree,
            fixed_channels=fixed_channels,
        )
        q_source = "calculated"
        channels = (
            fixed_channels if fixed_channels is not None
            else needed_channels(Ts, q, degree=degree)
        )
    else:
        q = pipeline_q
        channels = (
            fixed_channels if fixed_channels is not None
            else needed_channels(Ts, q, degree=degree)
        )
        predicted_seconds, _ = stage_cost(
            Ts, Cs, k, shard_bytes, q, dims, arc_capacities, alpha_seconds,
            channels=channels,
        )
        q_source = "requested"
    print(
        f"{filename}: {q_source} q={q}, per-peer channels={channels}, "
        f"predicted={predicted_seconds * 1e6:.3f} us"
    )
    Ts, Cs, k, _ = pipeline_expand_schedule(
        Ts,
        Cs,
        k,
        shard_bytes=shard_bytes,
        latency_ns=latencies[0],
        aggregate_bandwidth_gigabytes_per_second=float(node_count * k / U),
        pipeline_q=q,
    )

    xml, valid = allgather_trees(
        Ts, Cs, k, pipeline_q=q, channel_budget=channels
    )
    if not valid:
        raise ValueError("MSCCL DSL correctness check rejected the all-gather schedule")

    with open(filename, "w") as f:
        f.write(xml)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dims", type=int, nargs="+", required=True)
    p.add_argument("--bandwidths", type=float, nargs="+", required=True)
    p.add_argument("--coll-size-mb", type=float, default=1.0, required=True)
    p.add_argument("--latencies", type=float, nargs="+", required=True)
    p.add_argument(
        "--pipeline-q", type=int, default=None,
        help="force this q for SPST and ForestColl (default: calculate q per schedule)",
    )
    p.add_argument(
        "--channels", type=int, default=None,
        help="force this per-peer channel count for SPST and ForestColl (default: calculate per schedule)",
    )

    args = p.parse_args()

    dims = tuple(args.dims)
    latencies = tuple(args.latencies)
    arc_capacities = tuple(args.bandwidths)

    if len(dims) != len(arc_capacities) or len(dims) != len(latencies):
        p.error("--dims and --bandwidths and --latencies must have same length")
    if len(set(latencies)) != 1:
        p.error("The alpha-beta pipeline model requires uniform per-hop latency")
    if args.pipeline_q is not None and args.pipeline_q < 1:
        p.error("--pipeline-q must be positive")
    if args.channels is not None and args.channels < 1:
        p.error("--channels must be positive")

    # ForestColl
    solve(
        dims,
        arc_capacities,
        latencies,
        args.coll_size_mb,
        solve_forestcoll,
        "torus-forestcoll.xml",
        args.pipeline_q,
        args.channels,
    )

    # SPST
    solve(
        dims,
        arc_capacities,
        latencies,
        args.coll_size_mb,
        solve_spst,
        "torus-spst.xml",
        args.pipeline_q,
        args.channels,
    )


if __name__ == "__main__":
    main()
