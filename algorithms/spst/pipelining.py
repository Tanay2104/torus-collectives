"""Algorithm-independent alpha-beta pipeline expansion for tree schedules."""

from __future__ import annotations

from collections import defaultdict, deque
from math import ceil, sqrt
from itertools import product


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
    pipeline_q: int | None = None,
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
    if pipeline_q is not None:
        if pipeline_q < 1:
            raise ValueError("pipeline_q must be positive")
        message_count = pipeline_q
    elif max_height <= 1:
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


def _tree_edges_and_depth(root, paths):
    children = defaultdict(list)
    parent = {}
    for path in paths:
        if not path:
            continue
        src, dst = path[0][0], path[-1][1]
        if dst in parent:
            raise ValueError(f"tree rooted at {root} gives rank {dst} multiple parents")
        parent[dst] = src
        children[src].append(dst)

    depth = {root: 0}
    pending = deque([root])
    while pending:
        src = pending.popleft()
        for dst in children[src]:
            if dst in depth:
                raise ValueError(f"tree rooted at {root} contains a cycle")
            depth[dst] = depth[src] + 1
            pending.append(dst)
    if len(depth) != len(parent) + 1:
        raise ValueError(f"tree rooted at {root} is disconnected")
    return [(path[0][0], path[-1][1], depth[path[-1][1]]) for path in paths]


def _prepare_stage_loads(Ts, Cs, k, shard_bytes, dimensions, bandwidths):
    if k < 1:
        raise ValueError("k must be positive")
    if len(dimensions) != len(bandwidths):
        raise ValueError("dimensions and bandwidths must have equal length")

    coords = list(product(*(range(size) for size in dimensions)))
    rank_coord = {rank: coord for rank, coord in enumerate(coords)}
    by_link_depth = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    height = 0
    for key, paths in Ts.items():
        weight = int(Cs[key]) / k
        for src, dst, depth in _tree_edges_and_depth(key[0], paths):
            by_link_depth[src, dst][depth][0] += shard_bytes * weight
            by_link_depth[src, dst][depth][1] += 1
            height = max(height, depth)

    links = []
    for (src, dst), depths in by_link_depth.items():
        a, b = rank_coord[src], rank_coord[dst]
        dim = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        byte_by_depth = tuple(depths.get(d, [0.0, 0])[0] for d in range(height + 1))
        messages_by_depth = tuple(depths.get(d, [0.0, 0])[1] for d in range(height + 1))
        links.append((bandwidths[dim] * 1e9, byte_by_depth, messages_by_depth))
    return height, links


def _prepared_channels(height, links, q, degree, max_channels=32,
                       max_threadblocks=108):
    width = min(q, max(1, height))
    need = 1
    for _bandwidth, _bytes, messages in links:
        for start in range(1, height - width + 2):
            need = max(need, sum(messages[start:start + width]))
    hardware_cap = min(max_channels, max_threadblocks // (2 * degree))
    if hardware_cap < 1:
        raise ValueError("topology degree exceeds the assumed threadblock budget")
    return min(need, hardware_cap)


def _stage_cost_prepared(height, links, q, alpha_seconds, channels):
    if q < 1 or channels < 1:
        raise ValueError("q and channels must be positive")

    def stage_duration(low_depth, high_depth):
        slowest = 0.0
        for bandwidth, byte_by_depth, messages_by_depth in links:
            byte_count = sum(byte_by_depth[low_depth:high_depth + 1]) / q
            message_count = sum(messages_by_depth[low_depth:high_depth + 1])
            if message_count == 0:
                continue
            duration = byte_count / bandwidth
            duration += alpha_seconds * ceil(message_count / channels)
            slowest = max(slowest, duration)
        return slowest

    if q >= height:
        # The first and last height-1 stages grow and drain. The q-height+1
        # stages between them all carry every tree depth and have identical
        # cost, so compute the repeated block once.
        total = sum(stage_duration(1, stage) for stage in range(1, height))
        total += (q - height + 1) * stage_duration(1, height)
        total += sum(stage_duration(depth, height)
                     for depth in range(2, height + 1))
    else:
        total = 0.0
        for stage in range(1, q + height):
            low_depth = max(1, stage - q + 1)
            high_depth = min(stage, height)
            if low_depth <= high_depth:
                total += stage_duration(low_depth, high_depth)
    return total, height


def stage_cost(Ts, Cs, k, shard_bytes, q, dimensions, bandwidths,
               alpha_seconds, channels=1):
    """Evaluate the depth-staged alpha-beta model for one pipeline width.

    A family carrying ``Cs[key]`` of a root's ``k`` chunks contributes that
    fraction of the root shard. Its q replicas carry 1/q of those bytes.
    """
    height, links = _prepare_stage_loads(
        Ts, Cs, k, shard_bytes, dimensions, bandwidths
    )
    return _stage_cost_prepared(height, links, q, alpha_seconds, channels)


def choose_pipeline_q(Ts, Cs, k, shard_bytes, dimensions, bandwidths,
                      alpha_seconds, degree=None, fixed_channels=None):
    """Return the q minimizing the depth-staged cost model by finite search."""
    if fixed_channels is not None and fixed_channels < 1:
        raise ValueError("fixed_channels must be positive")
    if degree is None:
        peers = defaultdict(set)
        for key, paths in Ts.items():
            for src, dst, _depth in _tree_edges_and_depth(key[0], paths):
                peers[src].add(dst)
        degree = max(map(len, peers.values()), default=1)
    if degree < 1:
        raise ValueError("degree must be positive")

    height, links = _prepare_stage_loads(
        Ts, Cs, k, shard_bytes, dimensions, bandwidths
    )
    first_channels = (
        fixed_channels if fixed_channels is not None
        else _prepared_channels(height, links, 1, degree)
    )
    best_q = 1
    best_cost, _ = _stage_cost_prepared(height, links, 1, alpha_seconds, first_channels)
    if height <= 1:
        return best_q, best_cost

    # Once q >= height, at least q-height+1 stages carry every tree depth.
    # Their latency alone grows linearly, which gives a finite stopping point.
    busiest_link_messages = max(
        (sum(messages[1:height + 1]) for _, _, messages in links), default=1
    )
    if fixed_channels is not None:
        channel_cap = fixed_channels
    else:
        channel_cap = min(32, 108 // (2 * degree))
        if channel_cap < 1:
            raise ValueError("topology degree exceeds the assumed threadblock budget")
    per_full_stage_latency = alpha_seconds * ceil(busiest_link_messages / channel_cap)
    q = 2
    while True:
        channels = (
            fixed_channels if fixed_channels is not None
            else _prepared_channels(height, links, q, degree)
        )
        cost, _ = _stage_cost_prepared(height, links, q, alpha_seconds, channels)
        if cost < best_cost:
            best_q, best_cost = q, cost
        if q >= height and (q - height + 1) * per_full_stage_latency >= best_cost:
            break
        q += 1
    return best_q, best_cost


def needed_channels(Ts, q, max_channels=32, max_threadblocks=108, degree=None):
    """Bound per-peer channel IDs from the largest stage's tree-message count.

    Channel IDs are reusable for different peers. The threadblock limit is a
    separate per-rank bound for distinct send and receive workers.
    """
    if q < 1:
        raise ValueError("q must be positive")
    if degree is None:
        peers = defaultdict(set)
        for key, paths in Ts.items():
            for src, dst, _depth in _tree_edges_and_depth(key[0], paths):
                peers[src].add(dst)
        degree = max(map(len, peers.values()), default=1)
    if degree < 1:
        raise ValueError("degree must be positive")

    by_link_depth = defaultdict(lambda: defaultdict(int))
    height = 0
    for key, paths in Ts.items():
        for src, dst, depth in _tree_edges_and_depth(key[0], paths):
            by_link_depth[src, dst][depth] += 1
            height = max(height, depth)
    need = 1
    width = min(q, max(1, height))
    for depths in by_link_depth.values():
        for start in range(1, height - width + 2):
            need = max(need, sum(depths.get(d, 0) for d in range(start, start + width)))
    hardware_cap = min(max_channels, max_threadblocks // (2 * degree))
    if hardware_cap < 1:
        raise ValueError("topology degree exceeds the assumed threadblock budget")
    return min(need, hardware_cap)
