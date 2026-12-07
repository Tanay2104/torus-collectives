from __future__ import annotations


from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math
from typing import Iterable, Sequence

Coordinate = tuple[int, ...]
Edge = tuple[Coordinate, Coordinate]
Order = tuple[int, ...]
TieDirections = tuple[bool, ...]

# Conservative source-level guard for compatibility schedules. The estimate
# counts Python edge tuples and their containing lists/dictionaries.
SCHEDULE_MEMORY_BUDGET = 16 * 1024**3
BASE_CHUNK_METADATA_BYTES = 8
MAX_RATE_LOSS = Fraction(1, 100)
ASTRA_INT32_MAX = 2**31 - 1
__all__ = ["torus_topology", "solve_spst", "rank_schedule"]


# The main exported function.
def solve_spst(G, compute_nodes):
    model = TorusModel(
        tuple(compute_nodes),
        _get_dimensions_from_graph(G),
        _get_arc_capacities_from_graph(G),
    )
    solver = TorusPackingSolver(model)
    plan = solver.solve()
    U_spst, Cs_spst = solver.chunk_counts_for_plan(plan)
    k_spst = sum(Cs_spst[0, index] for index in range(len(plan.active_templates)))
    Ts_spst = solver.ranked_tree_provider(plan)
    return (U_spst, k_spst), (Ts_spst, Cs_spst)


def _get_dimensions_from_graph(G):
    nodes = tuple(G.nodes)
    return tuple(max(node[dim] for node in nodes) + 1 for dim in range(len(nodes[0])))


def _get_arc_capacities_from_graph(G):
    dimensions = _get_dimensions_from_graph(G)
    capacities = [None] * len(dimensions)
    for src, dst, data in G.edges(data=True):
        dim = next(i for i, (a, b) in enumerate(zip(src, dst)) if a != b)
        if capacities[dim] is None:
            capacities[dim] = data["capacity"]
    return tuple(capacities)


def _outgoing_arcs_per_vertex(ring_size: int) -> int:
    """Return the number of distinct directed torus arcs per vertex."""
    return 1 if ring_size == 2 else 2


@dataclass(frozen=True)
class TorusModel:
    """A canonical directed torus with one homogeneous capacity per dimension."""

    nodes: tuple[Coordinate, ...]
    dimensions: tuple[int, ...]
    arc_capacities: tuple[Fraction | float | int, ...]

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def dimension_budgets(self) -> tuple[Fraction, ...]:
        """Usable outgoing capacity at one vertex in every dimension."""
        return tuple(
            outgoing_arcs * as_exact_fraction(capacity)
            for outgoing_arcs, capacity in zip(
                (_outgoing_arcs_per_vertex(size) for size in self.dimensions),
                self.arc_capacities,
            )
        )

    def edges(self) -> list[tuple[Coordinate, Coordinate, Fraction | float | int]]:
        """Return all directed torus arcs as (src, dst, capacity) tuples."""
        edge_list = []
        for u in self.nodes:
            for dim, ring_size in enumerate(self.dimensions):
                cap = self.arc_capacities[dim]
                # +1 direction
                v_plus = list(u)
                v_plus[dim] = (u[dim] + 1) % ring_size
                edge_list.append((u, tuple(v_plus), cap))
                # -1 direction (distinct arc when ring_size > 2)
                if ring_size > 2:
                    v_minus = list(u)
                    v_minus[dim] = (u[dim] - 1) % ring_size
                    edge_list.append((u, tuple(v_minus), cap))
        return edge_list

    def to_networkx(self):
        """Construct a NetworkX DiGraph representing this torus topology."""
        import networkx as nx

        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)
        for u, v, cap in self.edges():
            # Convert Fraction or numeric capacity to float/int if suitable for networkx
            c = (
                float(cap)
                if isinstance(cap, Fraction) and cap.denominator != 1
                else (int(cap) if isinstance(cap, Fraction) else cap)
            )
            G.add_edge(u, v, capacity=c)
        return G


def torus_topology(
    dimensions: Sequence[int],
    arc_capacities: Sequence[Fraction | float | int | str],
):
    """Build a NetworkX DiGraph and compute_nodes list for a torus topology."""
    canonical_dimensions = tuple(dimensions)
    if not canonical_dimensions or any(size < 2 for size in canonical_dimensions):
        raise ValueError(
            "Every torus dimension must have an integer ring size of at least two."
        )
    if len(arc_capacities) != len(canonical_dimensions):
        raise ValueError("Provide exactly one directed-arc capacity per dimension.")
    exact_capacities = tuple(as_exact_fraction(capacity) for capacity in arc_capacities)
    model = TorusModel(
        nodes=tuple(product(*(range(size) for size in canonical_dimensions))),
        dimensions=canonical_dimensions,
        arc_capacities=exact_capacities,
    )
    return model.to_networkx(), list(model.nodes)


def rank_schedule(Ts: dict, Cs: dict) -> tuple[dict, dict]:
    """Convert coordinate-labelled tree families to zero-based rank labels."""
    source_items = list(Ts.items())
    if not source_items or set(Ts) != set(Cs):
        raise ValueError("Ts and Cs must contain the same nonempty families")

    nodes = {root for (root, _), _paths in source_items}
    normalized_paths = {}
    for (root, family_id), paths in source_items:
        edges = []
        for path in paths:
            if not path:
                raise ValueError("Tree paths must contain at least one edge")
            first, last = path[0], path[-1]
            src, dst = first[0], last[1]
            channel = first[2] if len(first) > 2 else None
            nodes.update((src, dst))
            edges.append((src, dst, channel))
        normalized_paths[root, family_id] = edges

    ordered_nodes = sorted(nodes)
    node_to_rank = {node: rank for rank, node in enumerate(ordered_nodes)}
    ranked_Ts = {}
    ranked_Cs = {}
    for (root, family_id), edges in normalized_paths.items():
        ranked_key = (node_to_rank[root], family_id)
        ranked_Ts[ranked_key] = [
            [(node_to_rank[src], node_to_rank[dst], channel)]
            for src, dst, channel in edges
        ]
        ranked_Cs[ranked_key] = Cs[root, family_id]
    return ranked_Ts, ranked_Cs


@dataclass(frozen=True)
class OrderPacking:
    """The LP weight and dimension-load vector for one dimension order."""

    order: Order
    weight: Fraction
    dimension_loads: tuple[int, ...]


@dataclass(frozen=True)
class WeightedOrderTemplate:
    """One concrete tree family after choosing every antipodal direction."""

    order: Order
    tie_directions: TieDirections
    weight: Fraction


@dataclass(frozen=True)
class TorusPackingPlan:
    """The optimal fractional packing, ready for schedule lowering."""

    per_root_rate: Fraction
    order_packings: tuple[OrderPacking, ...]
    active_templates: tuple[WeightedOrderTemplate, ...]
    order_count: int
    template_count: int
    cut_upper_bound: Fraction

    @property
    def aggregate_bandwidth(self) -> Fraction:
        """ForestColl-compatible algorithmic bandwidth: ``N * k / U``."""
        # The caller can also read this as ``cut_upper_bound``; the solver
        # explicitly verifies that the two quantities agree.
        return self.cut_upper_bound


@dataclass(frozen=True)
class TorusSchedule:
    """An exact direct-edge schedule, in ForestColl's ``Ts``/``Cs`` format."""

    U: Fraction
    k: int
    trees: dict[tuple[Coordinate, int], list[list[Edge]]]
    chunk_counts: dict[tuple[Coordinate, int], int]

    @property
    def Ts(self) -> dict[tuple[Coordinate, int], list[list[Edge]]]:
        """ForestColl's conventional name for ``trees``."""
        return self.trees

    @property
    def Cs(self) -> dict[tuple[Coordinate, int], int]:
        """ForestColl's conventional name for ``chunk_counts``."""
        return self.chunk_counts

    @property
    def per_root_rate(self) -> Fraction:
        return Fraction(self.k, 1) / self.U

    def as_tuple(
        self,
    ) -> tuple[
        tuple[Fraction, int],
        tuple[
            dict[tuple[Coordinate, int], list[list[Edge]]],
            dict[tuple[Coordinate, int], int],
        ],
    ]:
        """Return exactly ``((U, k), (Ts, Cs))``."""
        return (self.U, self.k), (self.Ts, self.Cs)


class _RankedTranslatedTreeProvider:
    """Lazy mapping that emits one translated, rank-numbered tree at a time."""

    ranked_lazy = True

    def __init__(self, solver: "TorusPackingSolver", plan: TorusPackingPlan) -> None:
        self.solver = solver
        self.plan = plan

    def __iter__(self):
        for rank in range(self.solver.model.node_count):
            for index in range(len(self.plan.active_templates)):
                yield rank, index

    def items(self):
        dimensions = self.solver.model.dimensions
        for rank in range(self.solver.model.node_count):
            root = self.solver.model.nodes[rank]
            for index, template in enumerate(self.plan.active_templates):
                edges = self.solver.build_tree_edges(root, template)
                yield (
                    (rank, index),
                    [
                        [(self._rank(a, dimensions), self._rank(b, dimensions), None)]
                        for a, b in edges
                    ],
                )

    @staticmethod
    def _rank(node: Coordinate, dimensions: tuple[int, ...]) -> int:
        rank = 0
        for coordinate, size in zip(node, dimensions):
            rank = rank * size + coordinate
        return rank


class TorusPackingSolver:
    """Solve and materialize the dimension-order construction for one torus."""

    def __init__(self, model: TorusModel) -> None:
        self.model = model
        self.tie_variants: tuple[TieDirections, ...] = tuple(
            antipodal_tie_variants(model.dimensions)
        )

    def solve(self, *, max_orders: int | None = None) -> TorusPackingPlan:
        """Return the optimum order weights and their concrete tie variants."""
        order_packings = self._solve_column_generation()
        per_root_rate = sum((packing.weight for packing in order_packings), Fraction())
        if per_root_rate <= 0:
            raise RuntimeError("The dimension-order LP found no positive packing.")

        aggregate_cut_bound = self.coordinate_cut_upper_bound()
        aggregate_rate = self.model.node_count * per_root_rate
        if aggregate_rate != aggregate_cut_bound:
            raise RuntimeError(
                "The order LP did not attain the coordinate-cut optimum: "
                f"LP={aggregate_rate}, cut={aggregate_cut_bound}."
            )

        return TorusPackingPlan(
            per_root_rate=per_root_rate,
            order_packings=order_packings,
            active_templates=tuple(self._split_antipodal_ties(order_packings)),
            order_count=len(order_packings),
            template_count=len(order_packings) * len(self.tie_variants),
            cut_upper_bound=aggregate_cut_bound,
        )

    def build_schedule(self, *, fixed_k: int | None = None) -> TorusSchedule:
        """Build the final chunk schedule for this torus."""
        return self.to_schedule(self.solve(), fixed_k=fixed_k)

    @staticmethod
    def _exact_chunk_allocation(
        plan: TorusPackingPlan,
    ) -> tuple[Fraction, tuple[int, ...]]:
        quantum = rational_hcf(template.weight for template in plan.active_templates)
        if quantum <= 0:
            raise ValueError("Every active template must have a positive weight.")
        counts = tuple(
            _integer_multiple(template.weight, quantum)
            for template in plan.active_templates
        )
        return Fraction(1, 1) / quantum, counts

    def chunk_counts_for_plan(
        self, plan: TorusPackingPlan, fixed_k: int | None = None
    ) -> tuple[Fraction, dict[tuple[int, int], int]]:
        """Return the smallest exact counts, or a rounded fixed-k allocation."""
        if fixed_k is None:
            U, counts_per_template = self._exact_chunk_allocation(plan)
            fixed_k = sum(counts_per_template)
            if fixed_k > self.max_valid_chunk_count(plan):
                raise ValueError(
                    "The smallest exact chunk allocation exceeds ASTRA's "
                    "chunk-count limit."
                )
        else:
            if fixed_k <= 0 or fixed_k > self.max_valid_chunk_count(plan):
                raise ValueError(
                    "fixed_k exceeds the generation-memory or ASTRA chunk-count limit."
                )
            counts_per_template = self._apportion_fixed_k(plan, fixed_k)
            U = self._achieved_U(plan, counts_per_template)
            rate_loss = (
                plan.per_root_rate - Fraction(fixed_k, 1) / U
            ) / plan.per_root_rate
            if rate_loss > MAX_RATE_LOSS:
                raise ValueError(
                    f"fixed_k={fixed_k} loses {float(rate_loss):.3%} of the "
                    "optimal rate, above the 1% limit."
                )
        counts = {
            (rank, index): count
            for rank in range(self.model.node_count)
            for index, count in enumerate(counts_per_template)
        }
        return U, counts

    def ranked_tree_provider(self, plan: TorusPackingPlan):
        return _RankedTranslatedTreeProvider(self, plan)

    def max_valid_chunk_count(self, plan: TorusPackingPlan) -> int:
        """Largest Q covered by generation memory and ASTRA count fields."""
        memory_limit = SCHEDULE_MEMORY_BUDGET // (
            self.model.node_count
            * len(plan.active_templates)
            * BASE_CHUNK_METADATA_BYTES
        )
        return min(ASTRA_INT32_MAX // self.model.node_count, memory_limit)

    def coordinate_cut_upper_bound(self) -> Fraction:
        """Return the aggregate coordinate-cut bound from Section 2.1."""
        bounds: list[Fraction] = []
        dimension_count = len(self.model.dimensions)
        for mask in range(1, 1 << dimension_count):
            selected_dimensions = [
                dimension
                for dimension in range(dimension_count)
                if mask & (1 << dimension)
            ]
            required_crossings = (
                math.prod(
                    self.model.dimensions[dimension]
                    for dimension in selected_dimensions
                )
                - 1
            )
            available_capacity = self.model.node_count * sum(
                self.model.dimension_budgets[dimension]
                for dimension in selected_dimensions
            )
            bounds.append(available_capacity / required_crossings)
        return min(bounds)

    def build_tree_edges(
        self, root: Coordinate, template: WeightedOrderTemplate
    ) -> list[Edge]:
        """Build the out-arborescence for ``root`` and one concrete template."""
        if root not in self.model.nodes:
            raise ValueError("The tree root must be a torus coordinate.")

        edges: list[Edge] = []
        coordinate_ranges = (range(size) for size in self.model.dimensions)
        for child in product(*coordinate_ranges):
            if child == root:
                continue
            parent = self._parent_towards_root(child, root, template)
            edges.append((parent, child))
        return edges

    def _parent_towards_root(
        self, child: Coordinate, root: Coordinate, template: WeightedOrderTemplate
    ) -> Coordinate:
        for dimension in template.order:
            displacement_from_root = (
                child[dimension] - root[dimension]
            ) % self.model.dimensions[dimension]
            if displacement_from_root:
                direction_to_parent = shortest_direction_towards_root(
                    displacement_from_root,
                    self.model.dimensions[dimension],
                    template.tie_directions[dimension],
                )
                return step_in_dimension(
                    child,
                    dimension,
                    direction_to_parent,
                    self.model.dimensions[dimension],
                )
        raise ValueError("Only the root may have no parent in a torus tree.")

    def _solve_column_generation(self) -> tuple[OrderPacking, ...]:
        """Solve the order LP using its exact sorting separation oracle."""
        dimension_count = len(self.model.dimensions)
        # Unit orders make the initial restricted LP feasible and bounded.
        columns: dict[Order, tuple[int, ...]] = {}
        for dimension in range(dimension_count):
            order = (dimension,) + tuple(
                index for index in range(dimension_count) if index != dimension
            )
            columns[order] = dimension_loads_for_order(self.model.dimensions, order)

        while True:
            orders = tuple(columns)
            matrix = tuple(
                tuple(columns[order][dimension] for order in orders)
                for dimension in range(dimension_count)
            )
            weights, dual = maximize_rational_linear_program_with_dual(
                matrix, self.model.dimension_budgets
            )
            # Adjacent interchange proves that ascending dual weight minimizes
            # the priced column over all dimension orders.
            priced_order = tuple(
                sorted(range(dimension_count), key=lambda dim: (dual[dim], dim))
            )
            priced_loads = dimension_loads_for_order(
                self.model.dimensions, priced_order
            )
            dual_slack = (
                sum(
                    dual[dimension] * priced_loads[dimension]
                    for dimension in range(dimension_count)
                )
                - 1
            )
            if dual_slack >= 0:
                break
            if priced_order in columns:
                raise RuntimeError("Column pricing found a repeated improving order.")
            columns[priced_order] = priced_loads

        return tuple(
            OrderPacking(order, weight, columns[order])
            for order, weight in zip(orders, weights)
            if weight > 0
        )

    def to_schedule(
        self, plan: TorusPackingPlan, *, fixed_k: int | None = None
    ) -> TorusSchedule:
        """Scale exact template weights into integer ``Ts``/``Cs``."""
        if not plan.active_templates:
            raise ValueError("Cannot lower a torus plan without active templates.")

        if fixed_k is None:
            U, chunk_counts_per_template = self._exact_chunk_allocation(plan)
            k = sum(chunk_counts_per_template)
            if k > self.max_valid_chunk_count(plan):
                raise ValueError(
                    "The smallest exact chunk allocation exceeds ASTRA's "
                    "chunk-count limit."
                )
        else:
            if not isinstance(fixed_k, int) or fixed_k <= 0:
                raise ValueError("fixed_k must be a positive integer.")
            if fixed_k > self.max_valid_chunk_count(plan):
                raise ValueError(
                    "fixed_k exceeds the generation-memory or ASTRA chunk-count limit."
                )
            template_count = len(plan.active_templates)
            if fixed_k < template_count:
                raise ValueError(
                    f"fixed_k={fixed_k} is below the {template_count} active "
                    "dimension-order/antipodal-tie templates this torus "
                    "needs; every template must receive at least one chunk "
                    "to preserve per-arc load balance. Raise fixed_k."
                )
            chunk_counts_per_template = self._apportion_fixed_k(plan, fixed_k)
            k = fixed_k
            U = self._achieved_U(plan, chunk_counts_per_template)
            achieved_rate = Fraction(k, 1) / U
            rate_loss = (plan.per_root_rate - achieved_rate) / plan.per_root_rate
            if rate_loss > MAX_RATE_LOSS:
                raise ValueError(
                    f"fixed_k={fixed_k} loses {float(rate_loss):.3%} of the "
                    "optimal rate, above the 1% limit."
                )

        estimated = estimate_materialized_schedule_bytes(
            self.model.node_count, len(plan.active_templates)
        )
        if estimated > SCHEDULE_MEMORY_BUDGET:
            raise MemoryError(
                f"Materializing Ts/Cs for {self.model.node_count} ranks and "
                f"{len(plan.active_templates)} templates is estimated at "
                f"{estimated / 1024**3:.2f} GiB, above the "
                f"{SCHEDULE_MEMORY_BUDGET / 1024**3:.0f} GiB schedule budget."
            )
        trees: dict[tuple[Coordinate, int], list[list[Edge]]] = {}
        chunk_counts: dict[tuple[Coordinate, int], int] = {}
        for root in self.model.nodes:
            for index, (template, chunk_count) in enumerate(
                zip(plan.active_templates, chunk_counts_per_template)
            ):
                key = root, index
                trees[key] = [[edge] for edge in self.build_tree_edges(root, template)]
                chunk_counts[key] = chunk_count
            if (
                sum(
                    chunk_counts[root, index]
                    for index in range(len(chunk_counts_per_template))
                )
                != k
            ):
                raise RuntimeError("A root did not receive exactly k chunks.")
        return TorusSchedule(U, k, trees, chunk_counts)

    def _apportion_fixed_k(
        self, plan: TorusPackingPlan, fixed_k: int
    ) -> tuple[int, ...]:
        """Split ``fixed_k`` chunks across active templates, proportional to"""
        templates = plan.active_templates
        template_count = len(templates)
        ties_per_order = len(self.tie_variants)
        if ties_per_order == 2:
            if fixed_k % 2:
                raise ValueError(
                    "An even fixed_k is required to assign equal chunks to the "
                    "antipodal mirror pair."
                )
            orders = tuple(dict.fromkeys(template.order for template in templates))
            pair_allocations = self._apportion_weights(
                tuple(
                    sum((t.weight for t in templates if t.order == order), Fraction())
                    for order in orders
                ),
                fixed_k // 2,
            )
            return tuple(
                pair_allocations[orders.index(template.order)] for template in templates
            )
        return self._apportion_weights(
            tuple(template.weight for template in templates), fixed_k
        )

    @staticmethod
    def _apportion_weights(
        weights: tuple[Fraction, ...], total: int
    ) -> tuple[int, ...]:
        count = len(weights)
        if total < count:
            raise ValueError(
                f"fixed_k={total} is below the {count} active template groups; "
                "each must receive at least one chunk."
            )
        total_weight = sum(weights, Fraction())
        remaining = total - count
        shares = [remaining * (weight / total_weight) for weight in weights]
        base = [int(share) for share in shares]
        remainders = [share - whole for share, whole in zip(shares, base)]
        leftover = remaining - sum(base)
        priority = sorted(range(count), key=lambda i: (-remainders[i], i))
        for i in priority[:leftover]:
            base[i] += 1
        return tuple(1 + whole for whole in base)

    def _achieved_U(
        self, plan: TorusPackingPlan, chunk_counts_per_template: tuple[int, ...]
    ) -> Fraction:
        """Recompute the true achievable ``U`` for a specific integer chunk"""
        loads_by_order = {
            packing.order: packing.dimension_loads for packing in plan.order_packings
        }
        budgets = self.model.dimension_budgets
        worst = Fraction(0)
        for dimension, budget in enumerate(budgets):
            used = sum(
                count * loads_by_order[template.order][dimension]
                for template, count in zip(
                    plan.active_templates, chunk_counts_per_template
                )
            )
            worst = max(worst, Fraction(used) / budget)
        if worst <= 0:
            raise RuntimeError("Achieved rate computation collapsed to zero.")
        return worst

    def _split_antipodal_ties(
        self, order_packings: Iterable[OrderPacking]
    ) -> Iterable[WeightedOrderTemplate]:
        """Average all antipodal choices to balance every physical arc."""
        for packing in order_packings:
            for tie_directions in self.tie_variants:
                yield WeightedOrderTemplate(
                    order=packing.order,
                    tie_directions=tie_directions,
                    weight=packing.weight / len(self.tie_variants),
                )


def solve_torus(
    dimensions: Sequence[int],
    arc_capacities: Sequence[Fraction | float | int | str],
    fixed_k: int | None = None,
) -> tuple[
    tuple[Fraction, int],
    tuple[
        dict[tuple[Coordinate, int], list[list[Edge]]],
        dict[tuple[Coordinate, int], int],
    ],
]:
    """Return a schedule for a torus described by its dimensions."""
    canonical_dimensions = tuple(dimensions)
    if not canonical_dimensions or any(size < 2 for size in canonical_dimensions):
        raise ValueError(
            "Every torus dimension must have an integer ring size of at least two."
        )
    if len(arc_capacities) != len(canonical_dimensions):
        raise ValueError("Provide exactly one directed-arc capacity per dimension.")
    exact_capacities = tuple(as_exact_fraction(capacity) for capacity in arc_capacities)
    if any(capacity <= 0 for capacity in exact_capacities):
        raise ValueError("Every directed-arc capacity must be positive.")
    model = TorusModel(
        nodes=tuple(product(*(range(size) for size in canonical_dimensions))),
        dimensions=canonical_dimensions,
        arc_capacities=exact_capacities,
    )
    return TorusPackingSolver(model).build_schedule(fixed_k=fixed_k).as_tuple()


def dimension_loads_for_order(
    dimensions: tuple[int, ...], order: Order
) -> tuple[int, ...]:
    """Return ``L_i(order)`` for the first-differing-coordinate tree."""
    loads = [0] * len(dimensions)
    later_dimension_product = 1
    for dimension in reversed(order):
        loads[dimension] = (dimensions[dimension] - 1) * later_dimension_product
        later_dimension_product *= dimensions[dimension]
    return tuple(loads)


def as_exact_fraction(value: Fraction | float | int | str) -> Fraction:
    """Interpret an integer or finite decimal as an exact rational quantity."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Torus capacities must be finite.")
    try:
        # ``str`` preserves the intended decimal (0.1 means 1/10), rather
        # than importing a float's irrelevant binary representation.
        return Fraction(str(value))
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Torus capacity {value!r} is not rational.") from error


def maximize_rational_linear_program(
    A: Sequence[Sequence[int | Fraction]],
    b: Sequence[int | Fraction],
    objective: Sequence[int | Fraction] | None = None,
) -> tuple[Fraction, ...]:
    """Solve a feasible bounded LP exactly with rational primal simplex."""
    solution, _ = maximize_rational_linear_program_with_dual(A, b, objective)
    return solution


def maximize_rational_linear_program_with_dual(
    A: Sequence[Sequence[int | Fraction]],
    b: Sequence[int | Fraction],
    objective: Sequence[int | Fraction] | None = None,
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Return an exact primal optimum and its <=-constraint dual prices."""
    row_count = len(A)
    if row_count != len(b) or row_count == 0:
        raise ValueError("LP must have one budget for every constraint row.")
    variable_count = len(A[0])
    if variable_count == 0 or any(len(row) != variable_count for row in A):
        raise ValueError("LP matrix rows must have a common positive length.")
    if objective is None:
        objective = (1,) * variable_count
    if len(objective) != variable_count:
        raise ValueError("LP objective length must match the number of variables.")

    tableau = [
        [as_exact_fraction(value) for value in row]
        + [
            Fraction(int(row_index == column_index))
            for column_index in range(row_count)
        ]
        + [as_exact_fraction(b[row_index])]
        for row_index, row in enumerate(A)
    ]
    tableau.append(
        [-as_exact_fraction(value) for value in objective]
        + [Fraction()] * row_count
        + [Fraction()]
    )
    basis = [variable_count + row_index for row_index in range(row_count)]

    while True:
        objective_row = tableau[-1]
        entering = next(
            (
                column
                for column in range(variable_count + row_count)
                if objective_row[column] < 0
            ),
            None,
        )
        if entering is None:
            break
        candidates = [
            (tableau[row][-1] / tableau[row][entering], basis[row], row)
            for row in range(row_count)
            if tableau[row][entering] > 0
        ]
        if not candidates:
            raise RuntimeError("The torus LP is unexpectedly unbounded.")
        _, _, leaving = min(candidates)
        _pivot_tableau(tableau, leaving, entering)
        basis[leaving] = entering

    solution = [Fraction()] * variable_count
    for row, basic_variable in enumerate(basis):
        if basic_variable < variable_count:
            solution[basic_variable] = tableau[row][-1]
    dual = tuple(tableau[-1][variable_count + row] for row in range(row_count))
    return tuple(solution), dual


def maximize_linear_program(
    A: Sequence[Sequence[int | Fraction]],
    b: Sequence[int | Fraction],
    objective: Sequence[int | Fraction] | None = None,
) -> tuple[Fraction, ...]:
    """Compatibility name for the exact rational LP solver."""
    return maximize_rational_linear_program(A, b, objective)


def _pivot_tableau(tableau: list[list[Fraction]], row: int, column: int) -> None:
    pivot = tableau[row][column]
    tableau[row] = [value / pivot for value in tableau[row]]
    for other_row, values in enumerate(tableau):
        if other_row == row:
            continue
        factor = values[column]
        if factor:
            tableau[other_row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(values, tableau[row])
            ]


def rational_hcf(weights: Iterable[Fraction]) -> Fraction:
    """Return the greatest positive rational quantum dividing every weight."""
    values = tuple(weights)
    if not values or any(value <= 0 for value in values):
        raise ValueError("The rational HCF requires positive weights.")
    denominator = math.lcm(*(value.denominator for value in values))
    common_numerator = math.gcd(
        *(value.numerator * (denominator // value.denominator) for value in values)
    )
    return Fraction(common_numerator, denominator)


def _integer_multiple(value: Fraction, quantum: Fraction) -> int:
    multiple = value / quantum
    if multiple.denominator != 1 or multiple <= 0:
        raise ValueError("A weight is not an integer multiple of the quantum.")
    return multiple.numerator


def template_label(template: WeightedOrderTemplate) -> str:
    """Return a compact, stable display label for a concrete tree family."""
    signs = "".join("+" if direction else "-" for direction in template.tie_directions)
    return "(" + ", ".join(map(str, template.order)) + ") tie=" + signs


def antipodal_tie_variants(dimensions: tuple[int, ...]) -> Iterable[TieDirections]:
    """Use one tree, or the paper's all-counterclockwise/mirror pair."""
    if not any(size > 2 and size % 2 == 0 for size in dimensions):
        return (tuple(False for _ in dimensions),)
    return (
        tuple(False for _ in dimensions),
        tuple(True for _ in dimensions),
    )


def estimate_materialized_schedule_bytes(node_count: int, template_count: int) -> int:
    """Conservative estimate for tuple/list/dict storage in materialized Ts."""
    # Each tree has N-1 directed edge tuples; each edge includes two coordinate
    # tuples. Coordinate integers are shared small integers in common tori, but
    # count them here to keep the guard conservative.
    edge_bytes = 3 * 64 + 2 * 56  # edge tuple and two coordinate tuples
    per_tree = max(0, node_count - 1) * edge_bytes + 256
    return node_count * template_count * per_tree + node_count * template_count * 160


def grouped_range_nbytes(
    total_bytes: int, base_chunk_count: int, start: int, count: int
) -> int:
    """Return exact bytes in a contiguous base-chunk range, including tail bytes."""
    if total_bytes < 0 or base_chunk_count <= 0:
        raise ValueError("total_bytes must be nonnegative and chunk count positive.")
    if start < 0 or count <= 0 or start + count > base_chunk_count:
        raise ValueError("The requested chunk range is outside the shard.")
    whole, remainder = divmod(total_bytes, base_chunk_count)
    return count * whole + max(0, min(start + count, remainder) - start)


def shortest_direction_towards_root(
    displacement_from_root: int, ring_size: int, choose_positive_at_tie: bool
) -> int:
    """Choose the signed one-hop move from a vertex towards the root."""
    if (
        ring_size > 2
        and ring_size % 2 == 0
        and displacement_from_root == ring_size // 2
    ):
        return 1 if choose_positive_at_tie else -1
    return -1 if displacement_from_root <= ring_size // 2 else 1


def step_in_dimension(
    node: Coordinate, dimension: int, direction: int, ring_size: int
) -> Coordinate:
    """Return the torus neighbour reached by one signed coordinate step."""
    stepped = list(node)
    stepped[dimension] = (stepped[dimension] + direction) % ring_size
    return tuple(stepped)
