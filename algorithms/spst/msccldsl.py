from collections import defaultdict, deque

from msccl.language import MSCCLProgram, Buffer, chunk, Check, _curr
from msccl.language.collectives import AllGather
from msccl.language.ir import ir_to_xml
from msccl.topologies import Topology


def topology_from_trees(Ts, n, bw=1):
    links = [[0] * n for _ in range(n)]
    for ps in Ts.values():
        for p in ps:
            a, b = p[0][0], p[0][1]
            links[a][b] = links[b][a] = bw
    return Topology("tree_union", links)


def _bfs_edges(root, edges, heavy_first=True):
    """BFS edge order. heavy_first: visit the deepest child first"""
    kids = defaultdict(list)
    for a, b in edges:
        kids[a].append(b)

    if heavy_first:
        height = {}

        def h(u):
            height[u] = 1 + max((h(c) for c in kids.get(u, [])), default=0)
            return height[u]

        h(root)
        for cs in kids.values():
            cs.sort(key=lambda c: -height[c])  # stable: ties keep their existing order
    out, dq = [], deque([root])
    while dq:
        u = dq.popleft()
        for c in kids[u]:
            out.append((u, c))
            dq.append(c)
    return out


def _tree_metadata(root, edges):
    """Return edge depths and each edge's preceding hop in one rooted tree."""
    children = defaultdict(list)
    parent = {}
    for src, dst in edges:
        if dst in parent:
            raise ValueError(f"tree rooted at {root} gives rank {dst} multiple parents")
        parent[dst] = src
        children[src].append(dst)

    depth = {root: 0}
    queue = deque([root])
    while queue:
        src = queue.popleft()
        for dst in children[src]:
            if dst in depth:
                raise ValueError(f"tree rooted at {root} contains a cycle")
            depth[dst] = depth[src] + 1
            queue.append(dst)

    if len(depth) != len(parent) + 1:
        raise ValueError(f"tree rooted at {root} is disconnected")
    return {
        (src, dst): (depth[dst], parent.get(src))
        for src, dst in edges
    }


def allgather_trees(
    Ts, Cs, k, proto="Simple", pipeline_q=1, channel_budget=None
):
    """Lower weighted tree families from the ``Ts``, ``Cs``, ``k`` contract.

    ``Cs[u, i]`` is the number of contiguous chunks assigned to family
    ``(u, i)``. Every root's family weights must sum to ``k``. The DSL groups
    adjacent ranges only when they use the same directed edge, logical pipeline
    stage, and preceding hop. The MSCCL XMLizer may still expand such a group
    into per-chunk steps; this cannot encode a single scatter/gather message
    over disjoint ranges. If ``channel_budget`` is set, its IDs are partitioned
    as the number of channel IDs available independently on each outgoing
    peer. The same IDs are reused for other peers. Tree flows on a peer are
    greedily balanced over its channel slots. This is an experimental
    resource-aware lowering; the budget constrains channel IDs, not hardware
    threadblock occupancy.
    """
    per_root = defaultdict(list)
    for u, i in sorted(Ts):
        per_root[u].append(i)
    n = len(per_root)
    if pipeline_q < 1:
        raise ValueError("pipeline_q must be positive")

    trees = {}
    metadata = {}
    for key, ps in sorted(Ts.items()):
        if not all(p and p[0][2] is None for p in ps):
            raise ValueError("per-edge channel hints are not supported")
        edges = _bfs_edges(key[0], [(p[0][0], p[0][1]) for p in ps])
        trees[key] = edges
        metadata[key] = _tree_metadata(key[0], edges)

    # pipeline_expand_schedule emits pipeline_q consecutive copies of each
    # input family. The repeated tree signature identifies each copy's index.
    copy_index = {}
    for root, indices in sorted(per_root.items()):
        copies_by_signature = defaultdict(int)
        for i in indices:
            signature = tuple(sorted(trees[root, i]))
            copy_index[root, i] = copies_by_signature[signature] % pipeline_q
            copies_by_signature[signature] += 1

    # Keep one transfer per tree-family edge. Do not merge adjacent family
    # ranges: each remains a separate message in the stage model.
    transfers = []
    for root, indices in sorted(per_root.items()):
        offset = 0
        for i in indices:
            key = (root, i)
            count = int(Cs[key])
            if count <= 0:
                raise ValueError(f"family {key} must contain a positive chunk count")
            for src, dst in trees[key]:
                depth, previous_hop = metadata[key][src, dst]
                stage = copy_index[key] + depth - 1
                transfers.append(
                    (stage, root, src, dst, offset, count, previous_hop)
                )
            offset += count
        if offset != k:
            raise ValueError(f"root {root} has {offset} chunks, expected k={k}")

    transfers.sort(key=lambda transfer: (transfer[0], transfer[1], transfer[2], transfer[3], transfer[4]))

    # Assign channels round-robin per (stage, src, dst), resetting at 0 for
    # every stage while preserving stage order on each channel.
    if channel_budget is not None and channel_budget < 1:
        raise ValueError("channel_budget must be positive")
    next_slot = defaultdict(int)

    with MSCCLProgram(
        f"allgather_trees_k{k}",
        topology_from_trees(Ts, n),
        AllGather(n, k, True),
        1,
        protocol=proto,
        instr_fusion=False,
    ):
        for stage, root, src, dst, start, count, _previous_hop in transfers:
            if channel_budget is not None:
                channel = next_slot[stage, src, dst] % channel_budget
                next_slot[stage, src, dst] += 1
            else:
                channel = 0
            chunk(src, Buffer.output, root * k + start, size=count).copy(
                dst,
                Buffer.output,
                root * k + start,
                ch=channel,
            )

        xml = ir_to_xml(_curr().lower(), pretty_print=False)
        ok = Check()
    return xml, ok
