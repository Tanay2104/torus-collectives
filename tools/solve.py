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
from algorithms.spst.pipelining import pipeline_expand_schedule


def solve(dims, arc_capacities, latencies, coll_size_mb, solver, filename):
    G, compute_nodes = torus_topology(dims, arc_capacities)
    shard_bytes = int(coll_size_mb * 1024**2)
    node_count = prod(dims)

    (U, k), (Ts, Cs) = solver(G, compute_nodes)
    Ts, Cs = rank_schedule(Ts, Cs)
    Ts, Cs, k, _ = pipeline_expand_schedule(
        Ts,
        Cs,
        k,
        shard_bytes=shard_bytes,
        latency_ns=latencies[0],
        aggregate_bandwidth_gigabytes_per_second=float(node_count * k / U),
    )

    xml, valid = allgather_trees(Ts, Cs, k)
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

    args = p.parse_args()

    dims = tuple(args.dims)
    latencies = tuple(args.latencies)
    arc_capacities = tuple(args.bandwidths)

    if len(dims) != len(arc_capacities) or len(dims) != len(arc_capacities):
        p.error("--dims and --bandwidths and --latencies must have same length")
    if len(set(latencies)) != 1:
        p.error("The alpha-beta pipeline model requires uniform per-hop latency")

    # ForestColl
    solve(
        dims,
        arc_capacities,
        latencies,
        args.coll_size_mb,
        solve_forestcoll,
        "torus-forestcoll.xml",
    )

    # SPST
    solve(
        dims,
        arc_capacities,
        latencies,
        args.coll_size_mb,
        solve_spst,
        "torus-spst.xml",
    )


if __name__ == "__main__":
    main()
