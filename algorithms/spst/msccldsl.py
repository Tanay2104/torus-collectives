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


def allgather_trees(Ts, Cs, k, proto="Simple"):
    """Lower weighted tree families from the ``Ts``, ``Cs``, ``k`` contract.

    ``Cs[u, i]`` is the number of contiguous chunks assigned to family
    ``(u, i)``. Every root's family weights must sum to ``k``. Each family is
    emitted as one message per tree edge; schedule tuning such as pipelining
    must be represented in the input families and weights.
    """
    per_root = defaultdict(list)
    for u, i in sorted(Ts):
        per_root[u].append(i)
    n = len(per_root)

    trees = {}
    for key, ps in sorted(Ts.items()):
        if not all(p and p[0][2] is None for p in ps):
            raise ValueError("per-edge channel hints are not supported")
        trees[key] = _bfs_edges(key[0], [(p[0][0], p[0][1]) for p in ps])

    with MSCCLProgram(
        f"allgather_trees_k{k}",
        topology_from_trees(Ts, n),
        AllGather(n, k, True),
        1,
        protocol=proto,
        instr_fusion=False,
    ):
        for u, indices in sorted(per_root.items()):
            family_start = 0
            for i in indices:
                ref = {
                    u: chunk(
                        u,
                        Buffer.output,
                        u * k + family_start,
                        size=Cs[u, i],
                    )
                }
                for a, b in trees[u, i]:
                    ref[b] = ref[a].copy(
                        b,
                        Buffer.output,
                        u * k + family_start,
                    )
                family_start += Cs[u, i]

        xml = ir_to_xml(_curr().lower(), pretty_print=False)
        ok = Check()
    return xml, ok
