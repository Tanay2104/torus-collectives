#!/usr/bin/env python3
"""Write an OptCCL topology spec from our torus."""

import argparse
import itertools
import json
from pathlib import Path


def build_topology(dims, bandwidths):
    if len(dims) != len(bandwidths) or not dims or any(n < 2 for n in dims):
        raise ValueError(
            "Provide matching dimensions and bandwidths; each dimension >= 2"
        )
    coords = list(itertools.product(*(range(n) for n in dims)))
    rank = {coord: i for i, coord in enumerate(coords)}
    components = [{"id": ["g", i], "capabilities": ["gpu"]} for i in range(len(coords))]
    edges, constraints = [], []
    seen_edges = set()
    for coord in coords:
        src = rank[coord]
        for axis, (size, bandwidth) in enumerate(zip(dims, bandwidths)):
            for delta in (1, -1):
                dst_coord = list(coord)
                dst_coord[axis] = (dst_coord[axis] + delta) % size
                dst = rank[tuple(dst_coord)]
                if dst == src or (src, dst) in seen_edges:
                    continue
                seen_edges.add((src, dst))
                edges.append({"src": ["g", src], "dst": ["g", dst], "cost": 1})
                constraints.append(
                    {
                        "name": f"dim{axis}_{src}_{dst}",
                        "edges": [[["g", src], ["g", dst]]],
                        "bound": float(bandwidth),
                    }
                )
    return {
        "format": "optccl-topology-spec",
        "components": components,
        "nics": [],
        "edges": edges,
        "bandwidth_constraints": constraints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", required=True)
    parser.add_argument("--bandwidths", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build_topology(args.dims, args.bandwidths), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
