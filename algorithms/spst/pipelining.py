"""Algorithm-independent alpha-beta pipeline expansion for tree schedules."""

from __future__ import annotations

from collections import defaultdict, deque
from math import sqrt


def _family_height(root, paths) -> int:
    children = defaultdict(list)
    for path in paths:
        if not path:
            continue
        first, last = path[0], path[-1]
        children[first[0]].append(last[1])

    nodes = {root, *children.keys()}
    nodes.update(child for descendants in children.values() for child in descendants)
    depths = {root: 0}
    pending = deque([root])
    while pending:
        parent = pending.popleft()
        for child in children[parent]:
            if child not in depths:
                depths[child] = depths[parent] + 1
                pending.append(child)

    return max(depths.values(), default=0)


def pipeline_expand_schedule(
    Ts,
    Cs,
    k: int,
    shard_bytes: int,
    latency_ns: float,
    aggregate_bandwidth_gigabytes_per_second: float,
    q_offset: int = 0,
) -> tuple[dict, dict, int, int]:
    """Duplicate each weighted tree family into alpha-beta pipeline messages.

    This is an explicit schedule transformation, separate from XML lowering.
    Its message count is derived from this schedule's own maximum tree height
    and rate; it never consults another algorithm's schedule.
    """

    root_totals = defaultdict(int)
    for root, family_id in Ts:
        root_totals[root] += Cs[root, family_id]
    roots = set(root_totals)

    max_height = max(_family_height(root, paths) for (root, _), paths in Ts.items())
    if max_height <= 1:
        message_count = 1
    else:
        per_root_bandwidth = aggregate_bandwidth_gigabytes_per_second * 1e9 / len(roots)
        alpha_seconds = latency_ns * 1e-9
        formula_q = max(
            1,
            round(
                sqrt(
                    shard_bytes
                    * (max_height - 1)
                    / (alpha_seconds * per_root_bandwidth)
                )
            ),
        )
        message_count = max(1, formula_q + q_offset)

    expanded_Ts = {}
    expanded_Cs = {}
    family_indices = defaultdict(int)
    for (root, family_id), paths in sorted(Ts.items()):
        for _ in range(message_count):
            index = family_indices[root]
            expanded_Ts[root, index] = paths
            expanded_Cs[root, index] = Cs[root, family_id]
            family_indices[root] += 1

    expanded_totals = defaultdict(int)
    for (root, _), count in expanded_Cs.items():
        expanded_totals[root] += count

    return expanded_Ts, expanded_Cs, next(iter(expanded_totals.values())), message_count
