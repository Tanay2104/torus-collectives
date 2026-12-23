# convert optccl's generated allgather schedule to MSCCL DSL XML
# Note that this only replays the transmission dependency DAG. OptCCL also
# outputs start times (global steps) which is not representable in current MSCCL DSL path
# so this is not 100% faithful to OptCCL.

from __future__ import annotations

import argparse
import json
import ast
from collections import defaultdict
from pathlib import Path

from msccl.language import Buffer, MSCCLProgram, chunk, Check
from msccl.language.collectives import AllGather
from msccl.language.ir import ir_to_xml
from msccl.topologies import Topology


def _tuple_node(value):
    return tuple(_tuple_node(v) for v in value) if isinstance(value, list) else value


def _edge_key(value):
    edge = ast.literal_eval(value)
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise ValueError(f"Invalid OptCCL edge key: {value!r}")
    return tuple(_tuple_node(n) for n in edge)


def _rank(node):
    if not (isinstance(node, tuple) and len(node) == 2 and node[0] == "g"):
        raise ValueError(f"Expected OptCCL GPU component, got {node!r}")
    return int(node[1])


def _expand_steps(result):
    schedule = result.get("schedule")
    if not schedule:
        raise ValueError("Processed OptCCL result has no schedule")
    steps = []

    for step_key, item in sorted(schedule.items(), key=lambda pair: int(pair[0])):
        step = int(step_key)
        transmissions = []
        for edge_text, entries in item["transmissions"].items():
            src, dst = _edge_key(edge_text)
            for entry in entries:
                if len(entry) != 6:
                    raise ValueError(f"Unexpected transmission entry: {entry!r}")
                chunk_id, chunk_size, switches, destinations, tree_id, origin = entry
                if switches:
                    raise ValueError(
                        "OptCCL switch-routed transmissions are unsupported"
                    )
                transmissions.append(
                    (tuple(_tuple_node(origin)), int(tree_id), int(chunk_id), src, dst)
                )
        steps.append((step, transmissions))

    if result.get("schedule_expanded", True):
        return steps

    # otherwise we need to expand ourselves.
    expanded = []
    for ec in result.get("ec_expansion", []):
        representative = _tuple_node(ec["representative"])
        rep_rank = _rank(representative)
        shifts = [
            {_tuple_node(src): _tuple_node(dst) for src, dst in shift}
            for shift in ec["shifts"]
        ]
        for step, txs in steps:
            for shift in shifts:
                if shift.get(representative) != representative and rep_rank != _rank(
                    representative
                ):
                    raise ValueError("Malformed shift table")
                expanded.append(
                    (
                        step,
                        [
                            (tid, cid, shift.get(src, src), shift.get(dst, dst))
                            for tid, cid, src, dst in txs
                        ],
                    )
                )
    return expanded


def convert(result_path: Path, output_path: Path):
    result = json.loads(result_path.read_text())
    steps = _expand_steps(result)
    tree_edges = defaultdict(set)
    nodes = set()

    for _, txs in steps:
        for origin, tid, _, src, dst in txs:
            tree_edges[origin, tid].add((src, dst))
            nodes.update((src, dst))

    roots = {}
    for tid, _ in tree_edges.items():
        roots[tid] = tid[0]

    rank_nodes = sorted(nodes, key=_rank)
    n = max(_rank(node) for node in rank_nodes) + 1
    chunk_ids = defaultdict(set)
    for _, txs in steps:
        for root, tid, cid, _, _ in txs:
            chunk_ids[root].add(cid)
    counts = {len(ids) for ids in chunk_ids.values()}
    if len(counts) != 1 or not counts or next(iter(counts)) == 0:
        raise ValueError("Roots do not have one common, non empty chunk count")
    k = next(iter(counts))
    local_index = {}
    for root, ids in chunk_ids.items():
        if len(ids) != k:
            raise ValueError(f"Root {root!r} has a different chunk count")
        for local, cid in enumerate(sorted(ids)):
            local_index[root, cid] = local

    links = [[0] * n for _ in range(n)]
    for edges in tree_edges.values():
        for src, dst in edges:
            links[_rank(src)][_rank(dst)] = 1
            links[_rank(dst)][_rank(src)] = 1
    topo = Topology("optccl_schedule", links)
    ordered = sorted(
        (
            (step, root, tid, cid, src, dst)
            for step, txs in steps
            for root, tid, cid, src, dst in txs
        ),
        key=lambda tx: (tx[0], _rank(tx[1]), tx[2], tx[3], _rank(tx[4]), _rank(tx[5])),
    )
    # Assign channels round-robin per (step, src, dst), resetting at 0 for
    # every step while preserving step order on each channel. Use the same
    # hardware cap as SPST and ForestColl: min(32, 108 // (2 * degree)).
    peers = defaultdict(set)
    tx_per_step_edge = defaultdict(int)
    for step, _root, _tid, _cid, src, dst in ordered:
        peers[_rank(src)].add(_rank(dst))
        tx_per_step_edge[step, _rank(src), _rank(dst)] += 1
    degree = max(map(len, peers.values()), default=1)
    max_tx_per_step_edge = max(tx_per_step_edge.values(), default=1)
    hardware_cap = min(32, 108 // (2 * degree))
    if hardware_cap < 1:
        raise ValueError("topology degree exceeds the assumed threadblock budget")
    channels_per_peer = min(max_tx_per_step_edge, hardware_cap)
    next_slot = defaultdict(int)

    refs = {}

    with MSCCLProgram(
        "optccl_allgather",
        topo,
        AllGather(n, k, True),
        1,
        protocol="Simple",
        instr_fusion=False,
    ):
        for root, ids in chunk_ids.items():
            for cid in ids:
                refs[root, cid, root] = chunk(
                    _rank(root), Buffer.output, _rank(root) * k + local_index[root, cid]
                )

        for step, root, tid, cid, src, dst in ordered:
            key = (root, cid, src)
            if key not in refs:
                raise ValueError(
                    f"Transmission uses unavailable tree chunk at {src!r}: {key}"
                )
            dst_key = (root, cid, dst)
            if dst_key in refs:
                continue
            src_rank, dst_rank = _rank(src), _rank(dst)
            channel = next_slot[step, src_rank, dst_rank] % channels_per_peer
            next_slot[step, src_rank, dst_rank] += 1
            refs[dst_key] = refs[key].copy(
                dst_rank, Buffer.output, _rank(root) * k + local_index[root, cid],
                ch=channel,
            )
        xml = ir_to_xml(
            __import__("msccl.language", fromlist=["_curr"])._curr().lower(),
            pretty_print=False,
        )
        valid = Check()

    if not valid:
        raise ValueError("MSCCL Check rejected schedule")
    print(
        f"{output_path.name}: per-peer channels={channels_per_peer} "
        f"(max_tx_per_step_edge={max_tx_per_step_edge}, cap={hardware_cap}, degree={degree})"
    )
    output_path.write_text(xml)


parser = argparse.ArgumentParser()
parser.add_argument("result", type=Path, help="OptCCL processed JSON")
parser.add_argument("xml", type=Path, help="output MSCCL XML")
args = parser.parse_args()
convert(args.result, args.xml)
