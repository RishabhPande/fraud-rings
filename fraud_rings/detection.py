"""Shared-attribute linking + connected-component ring detection,
plus temporal burst detection and Louvain community detection.

Detection in four passes:
1. link_entities: edge between two entities when they share a device_id,
   phone, exact address, or near-duplicate SSN (Hamming distance <= 1).
2. find_rings: union-find connected components over those edges, filtered
   to clusters of size >= 2 with recorded shared-attribute evidence.
3. detect_bursts: sliding time window over application timestamps; windows
   with >= min_count applications are bursts. Catches rings that dodge
   attribute linking (unique devices/phones per member) but still apply
   in a tight burst — the classic synthetic-identity spray pattern.
4. detect_communities: Louvain community detection over the same links,
   weighted by signal strength, for graphs where plain connected
   components over-merge (one weak shared attribute chaining two rings
   into a single component).
5. find_bridges: Tarjan bridge-finding over the same links. A bridge is
   the single edge holding two sides of a component together, so it
   names the exact weak link that pass 4 has to judge.
evaluate() scores recovered clusters against the planted labels.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

from fraud_rings.address import normalize_address
from fraud_rings.generator import Entity


def _phone_key(phone: str | None) -> str | None:
    """The value two records must share to count as the same phone.

    "(408) 555-0101", "408.555.0101" and "4085550101" are one number.
    Anything that is not a plain number (an extension, say) is compared as
    written, and a value with no digits at all ("N/A", "-") is no phone.
    Country codes are not guessed: "+1 408..." stays apart from "408...".
    """
    raw = (phone or "").strip()
    if not any(c.isdigit() for c in raw):
        return None
    compact = re.sub(r"[\s().-]", "", raw)
    return compact if re.fullmatch(r"\+?\d+", compact) else raw


def _ssn_hamming(a: str, b: str) -> int:
    return sum(c1 != c2 for c1, c2 in zip(a, b))


@dataclass
class Edge:
    a: str
    b: str
    reasons: list[str] = field(default_factory=list)


def link_entities(entities: list[Entity],
                  normalize_addresses: bool = True) -> list[Edge]:
    """Build links between entities sharing identifying attributes.

    With ``normalize_addresses`` (default) addresses are compared after
    street-type normalization ("Street" == "St"). An address without a unit
    links to the same street with a unit ("address variant") only when that
    building has exactly one known unit in the input. Different units never
    link, directly or through a unitless record. Pass False for the original
    exact-match behaviour (lowercase, stripped).

    A blank or missing device, phone, address or SSN is not evidence:
    two records that both lack a value are not linked on it. SSNs are
    compared as 9 digits, with spaces and dashes ignored; masked or
    partial values are not compared. Phone numbers ignore spaces, dots,
    dashes and parentheses; a value with no digits is not compared.

    Indexes each attribute once (O(n)) then emits edges per shared bucket,
    avoiding the O(n^2) pairwise scan.
    """
    buckets: dict[str, list[str]] = defaultdict(list)

    building: dict[str, list[tuple[str, str | None]]] = {}
    by_id: dict[str, Entity] = {}

    def add(key: str, entity_id: str):
        buckets[key].append(entity_id)

    def present(value) -> bool:
        return bool(value and value.strip())

    for e in entities:
        # Keep the first record, matching the previous list-search semantics.
        by_id.setdefault(e.id, e)
        if present(e.device_id):
            add(f"device:{e.device_id}", e.id)
        phone = _phone_key(e.phone)
        if phone:
            add(f"phone:{phone}", e.id)
        if not present(e.address):
            continue
        if normalize_addresses:
            na = normalize_address(e.address)
            if not na.street:  # a unit with no street names no place
                continue
            add(f"addr:{na.street}|{na.unit or ''}", e.id)
            building.setdefault(na.street, []).append((e.id, na.unit))
        else:
            add(f"addr:{e.address.strip().lower()}", e.id)

    # Near-duplicate SSNs: bucket by every 8-of-9 digit mask so any pair
    # with Hamming distance <= 1 collides in at least one bucket.
    ssns: dict[str, str] = {}
    for e in entities:
        ssn = re.sub(r"[\s-]", "", e.ssn or "")
        if len(ssn) != 9 or not ssn.isdigit():
            continue
        ssns.setdefault(e.id, ssn)
        for i in range(9):
            add(f"ssnmask:{i}:{ssn[:i] + ssn[i+1:]}", e.id)

    edge_reasons: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, ids in buckets.items():
        if len(ids) < 2:
            continue
        kind = key.split(":", 1)[0]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pair = tuple(sorted((ids[i], ids[j])))
                if kind == "ssnmask":
                    # confirm actual Hamming distance (mask collision on
                    # distinct positions is possible across buckets)
                    if _ssn_hamming(ssns[pair[0]], ssns[pair[1]]) > 1:
                        continue
                    reason = "near-duplicate SSN"
                elif kind == "device":
                    reason = "shared device"
                elif kind == "phone":
                    reason = "shared phone"
                else:
                    reason = "shared address"
                if reason not in edge_reasons[pair]:
                    edge_reasons[pair].append(reason)

    # Same street, one side without a unit: possibly the same household that
    # left the unit off. That only holds when the building has a single known
    # unit. If two or more different units appear, a unitless record could
    # belong to any of them, and linking it would chain different households
    # together, so it links to none. This depends only on the set of units in
    # the input, never on record order.
    for members in building.values():
        units = {u for _, u in members if u is not None}
        if len(units) != 1:
            continue
        bare = [i for i, u in members if u is None]
        unit = [i for i, u in members if u is not None]
        for a in bare:
            for b in unit:
                pair = tuple(sorted((a, b)))
                if "address variant" not in edge_reasons[pair]:
                    edge_reasons[pair].append("address variant")

    return [Edge(a=p[0], b=p[1], reasons=r) for p, r in edge_reasons.items()]


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class RingCluster:
    members: list[str]
    evidence: dict[str, int] = field(default_factory=dict)  # reason -> edge count

    @property
    def size(self) -> int:
        return len(self.members)


def find_rings(entities: list[Entity], min_size: int = 2,
               normalize_addresses: bool = True) -> list[RingCluster]:
    edges = link_entities(entities, normalize_addresses=normalize_addresses)
    uf = _UnionFind()
    for e in entities:
        uf.find(e.id)
    edge_by_pair = {(edge.a, edge.b): edge for edge in edges}
    for edge in edges:
        uf.union(edge.a, edge.b)

    groups: dict[str, list[str]] = defaultdict(list)
    for e in entities:
        groups[uf.find(e.id)].append(e.id)

    # Every edge's endpoints already share a component after union. Count
    # its evidence once instead of rescanning all edges for every cluster.
    evidence_by_root: dict[str, dict[str, int]] = {}
    for edge in edge_by_pair.values():
        root = uf.find(edge.a)
        evidence = evidence_by_root.setdefault(root, defaultdict(int))
        for reason in edge.reasons:
            evidence[reason] += 1

    clusters = []
    for root, members in groups.items():
        if len(members) < min_size:
            continue
        clusters.append(RingCluster(members=sorted(members),
                                    evidence=dict(evidence_by_root.get(root, {}))))
    return sorted(clusters, key=lambda c: c.size, reverse=True)


def _evidence_for(members: list[str],
                  edge_by_pair: dict[tuple[str, str], Edge]) -> dict[str, int]:
    """Count shared-attribute evidence over the edges inside a cluster."""
    evidence: dict[str, int] = defaultdict(int)
    member_set = set(members)
    for (a, b), edge in edge_by_pair.items():
        if a in member_set and b in member_set:
            for reason in edge.reasons:
                evidence[reason] += 1
    return dict(evidence)


# Edge weights for community detection: how hard each shared attribute
# should pull two entities into the same community. A shared device or a
# near-duplicate SSN is a strong identity signal. A shared phone or
# address is weaker on its own, but weak signals add up when a pair
# shares several attributes at once.
_REASON_WEIGHTS = {
    "shared device": 3.0,
    "near-duplicate SSN": 3.0,
    "shared phone": 2.0,
    "shared address": 2.0,
    "address variant": 2.0,
}


def _local_moving(adj: dict, resolution: float) -> dict:
    """One Louvain phase: move each node to the neighbouring community
    with the best modularity gain, repeat until no move improves it.

    Deterministic: nodes and candidate communities are visited in sorted
    order, and ties keep the node in its current community.
    """
    nodes = sorted(adj)
    degree = {u: sum(adj[u].values()) for u in nodes}
    m2 = sum(degree.values())  # 2m in the modularity formula
    comm = {u: i for i, u in enumerate(nodes)}
    tot = {i: degree[u] for u, i in comm.items()}
    next_id = len(nodes)

    improved = True
    while improved:
        improved = False
        for u in nodes:
            cu = comm[u]
            w_to: dict[int, float] = defaultdict(float)
            for v, w in adj[u].items():
                if v != u:
                    w_to[comm[v]] += w
            if not w_to:
                continue
            tot[cu] -= degree[u]

            def gain(c: int) -> float:
                return (w_to.get(c, 0.0)
                        - resolution * tot.get(c, 0.0) * degree[u] / m2)

            best_c, best_gain = cu, gain(cu)
            for c in sorted(w_to):
                if c != cu and gain(c) > best_gain + 1e-12:
                    best_c, best_gain = c, gain(c)
            if best_gain < -1e-12:
                # every neighbouring community is a net loss: go singleton
                best_c = next_id
                next_id += 1
            comm[u] = best_c
            tot[best_c] = tot.get(best_c, 0.0) + degree[u]
            if best_c != cu:
                improved = True
    return comm


def _aggregate(adj: dict, comm: dict) -> dict:
    """Collapse each community into a single node. Edge weights add up,
    and weight inside a community becomes a self-loop on its node."""
    new_adj: dict[int, dict[int, float]] = defaultdict(
        lambda: defaultdict(float))
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            new_adj[comm[u]][comm[v]] += w
    return {c: dict(nbrs) for c, nbrs in new_adj.items()}


def _louvain(adj: dict, resolution: float) -> dict:
    """Multi-level Louvain: local moving, aggregate, repeat until the
    partition stops changing. Returns {node: community label}."""
    membership = {u: u for u in adj}
    graph = adj
    while True:
        comm = _local_moving(graph, resolution)
        labels: dict[int, int] = {}
        relabelled = {}
        for u in sorted(graph):
            c = comm[u]
            if c not in labels:
                labels[c] = len(labels)
            relabelled[u] = labels[c]
        membership = {orig: relabelled[sup]
                      for orig, sup in membership.items()}
        if len(labels) == len(graph) or len(labels) == 1:
            return membership
        graph = _aggregate(graph, relabelled)


def detect_communities(entities: list[Entity], resolution: float = 1.0,
                       min_size: int = 2,
                       normalize_addresses: bool = True) -> list[RingCluster]:
    """Find rings with Louvain community detection over a weighted
    link graph.

    find_rings() merges on any single shared attribute, so one stray
    shared phone can chain two separate rings, or a ring plus a few
    benign applicants, into one big component. Here each link is
    weighted by the strength of what is shared (see _REASON_WEIGHTS),
    weak signals accumulate across attributes, and Louvain modularity
    optimisation cuts the graph where the internal density does not
    justify keeping nodes together.

    resolution tunes the cut: higher values split into smaller, tighter
    communities, lower values merge more aggressively. Returns the same
    RingCluster objects as find_rings(), so evaluate() scores both.
    """
    edges = link_entities(entities,
                          normalize_addresses=normalize_addresses)
    if not edges:
        return []
    adj: dict[str, dict[str, float]] = defaultdict(dict)
    edge_by_pair: dict[tuple[str, str], Edge] = {}
    for edge in edges:
        weight = sum(_REASON_WEIGHTS.get(r, 1.0) for r in edge.reasons)
        adj[edge.a][edge.b] = weight
        adj[edge.b][edge.a] = weight
        edge_by_pair[(edge.a, edge.b)] = edge

    partition = _louvain({u: dict(nbrs) for u, nbrs in adj.items()},
                         resolution)
    groups: dict[int, list[str]] = defaultdict(list)
    for node, c in partition.items():
        groups[c].append(node)

    clusters = []
    for members in groups.values():
        if len(members) < min_size:
            continue
        clusters.append(RingCluster(
            members=sorted(members),
            evidence=_evidence_for(members, edge_by_pair)))
    return sorted(clusters, key=lambda c: c.size, reverse=True)


@dataclass
class Bridge:
    """A single link whose removal splits a component in two.

    ``side_a`` holds the sorted member ids reachable from ``a`` once
    this edge is cut, ``side_b`` the same for ``b``. Together they are
    exactly the connected component the edge belongs to.
    """
    a: str
    b: str
    reasons: list[str] = field(default_factory=list)
    side_a: list[str] = field(default_factory=list)
    side_b: list[str] = field(default_factory=list)

    @property
    def size_a(self) -> int:
        return len(self.side_a)

    @property
    def size_b(self) -> int:
        return len(self.side_b)


def _side_members(start: str, blocked: tuple[str, str],
                  adj: dict[str, list[tuple[str, int]]]) -> list[str]:
    """Sorted ids reachable from ``start`` without crossing ``blocked``."""
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v, _eid in adj[u]:
            if tuple(sorted((u, v))) == blocked:
                continue
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return sorted(seen)


def find_bridges(entities: list[Entity],
                 normalize_addresses: bool = True) -> list[Bridge]:
    """Find bridges in the shared-attribute link graph.

    A bridge is an edge whose removal increases the number of
    connected components: it is the only link holding its two sides
    together. Connected components and Louvain both work around a
    bridge after the fact, a Louvain cut is a judgement call and a
    component merge hides the weak point entirely. A bridge is a
    fact about the graph: this one shared attribute, and nothing
    else, connects these two groups. That makes bridges the natural
    review list for over-merged rings, one stray shared phone
    chaining two rings shows up as a single bridge with a ring on
    each side.

    Uses Tarjan's bridge-finding algorithm (discovery times and
    lowlink values, iterative DFS so deep chains cannot hit the
    recursion limit). Nodes and neighbours are visited in sorted
    order, so the result is deterministic and independent of input
    order. Runs in O(V + E) for the search, plus one reachability
    pass per bridge to fill in the two sides.
    """
    edges = link_entities(entities, normalize_addresses=normalize_addresses)
    if not edges:
        return []
    nodes = sorted({e.id for e in entities})
    adj: dict[str, list[tuple[str, int]]] = {n: [] for n in nodes}
    for idx, edge in enumerate(edges):
        adj[edge.a].append((edge.b, idx))
        adj[edge.b].append((edge.a, idx))
    for n in nodes:
        adj[n].sort()

    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    parent_edge: dict[str, int] = {}
    parent_node: dict[str, str] = {}
    bridge_idx: set[int] = set()
    clock = 0
    for root in nodes:
        if root in disc or not adj[root]:
            continue
        disc[root] = low[root] = clock
        clock += 1
        parent_edge[root] = -1
        stack = [(root, iter(adj[root]))]
        while stack:
            u, it = stack[-1]
            descended = False
            for v, eid in it:
                if eid == parent_edge[u]:
                    continue
                if v in disc:
                    low[u] = min(low[u], disc[v])
                    continue
                disc[v] = low[v] = clock
                clock += 1
                parent_edge[v] = eid
                parent_node[v] = u
                stack.append((v, iter(adj[v])))
                descended = True
                break
            if not descended:
                stack.pop()
                if parent_edge[u] != -1:
                    p = parent_node[u]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        bridge_idx.add(parent_edge[u])

    bridges = []
    for idx in sorted(bridge_idx,
                      key=lambda i: (edges[i].a, edges[i].b)):
        edge = edges[idx]
        pair = (edge.a, edge.b)
        bridges.append(Bridge(
            a=edge.a,
            b=edge.b,
            reasons=list(edge.reasons),
            side_a=_side_members(edge.a, pair, adj),
            side_b=_side_members(edge.b, pair, adj),
        ))
    return sorted(bridges, key=lambda br: (br.a, br.b))


@dataclass
class Burst:
    """A time window with an anomalous application count."""
    start: object          # datetime of first application in the burst
    end: object            # datetime of last application in the burst
    member_ids: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.member_ids)

    def summary(self) -> str:
        span = self.end - self.start
        return (f"[burst] {self.start:%Y-%m-%d %H:%M} -> "
                f"{self.end:%Y-%m-%d %H:%M} "
                f"({span} span) {self.size} applications")

@dataclass
class Burst:
    """A time window with an anomalous application count."""
    start: object          # datetime of first application in the burst
    end: object            # datetime of last application in the burst
    member_ids: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.member_ids)

    def summary(self) -> str:
        span = self.end - self.start
        return (f"[burst] {self.start:%Y-%m-%d %H:%M} -> "
                f"{self.end:%Y-%m-%d %H:%M} "
                f"({span} span) {self.size} applications")


def detect_bursts(entities: list[Entity], window_hours: float = 4.0,
                  min_count: int = 6) -> list[Burst]:
    """Flag time windows with an anomalous number of applications.

    Two-pointer sliding window over sorted application timestamps (O(n log n)
    for the sort, O(n) for the scan); overlapping candidate windows are merged.
    Entities without a timestamp are ignored.

    This is a recall-oriented tripwire, not a verdict: a burst says "look
    here", which is exactly how velocity rules work in production — they
    route to review, and attribute linking decides.
    """
    pts = sorted((e.applied_at, e.id) for e in entities
                 if e.applied_at is not None)
    if len(pts) < min_count:
        return []

    window = timedelta(hours=window_hours)
    # Retain index ranges, not a copy of every overlapping member window.
    # Dense traffic can have O(n) candidate windows of O(n) members each.
    merged: list[tuple[int, int, bool]] = []
    j = 0
    for i in range(len(pts)):
        j = max(j, i)
        while j + 1 < len(pts) and pts[j + 1][0] - pts[i][0] <= window:
            j += 1
        if j - i + 1 >= min_count:
            if merged and pts[i][0] <= pts[merged[-1][1]][0]:
                start, end, _ = merged[-1]
                merged[-1] = (start, max(end, j), True)
            else:
                merged.append((i, j, False))

    bursts = []
    for start, end, combined in merged:
        members = [pts[k][1] for k in range(start, end + 1)]
        # Preserve the original ordering/deduplication convention: a single
        # candidate retains time order; merged candidates use sorted IDs.
        if combined:
            members = sorted(set(members))
        bursts.append(Burst(start=pts[start][0], end=pts[end][0],
                            member_ids=members))
    return bursts


@dataclass
class EvalMetrics:
    n_clusters: int
    precision: float   # of clustered entities, share that are truly fraud
    recall: float      # of planted fraud entities, share captured in a cluster
    rings_recovered: int  # planted rings with >=50% members in one cluster
    n_rings_planted: int

    def summary(self) -> str:
        return (
            f"[detect] clusters={self.n_clusters} "
            f"precision={self.precision:.2f} recall={self.recall:.2f} "
            f"rings_recovered={self.rings_recovered}/{self.n_rings_planted}"
        )


def evaluate(entities: list[Entity],
             clusters: list[RingCluster]) -> EvalMetrics:
    by_id = {e.id: e for e in entities}
    clustered_ids = {m for c in clusters for m in c.members}
    fraud_ids = {e.id for e in entities if e.is_fraud}

    tp = len(clustered_ids & fraud_ids)
    precision = tp / len(clustered_ids) if clustered_ids else 0.0
    recall = tp / len(fraud_ids) if fraud_ids else 0.0

    # ring recovery: a planted ring counts as recovered when a single
    # cluster holds at least half its members
    ring_members: dict[int, set[str]] = defaultdict(set)
    for e in entities:
        if e.ring_id is not None:
            ring_members[e.ring_id].add(e.id)
    cluster_sets = [set(c.members) for c in clusters]
    recovered = sum(
        1 for members in ring_members.values()
        if any(len(members & cs) >= len(members) / 2 for cs in cluster_sets)
    )

    return EvalMetrics(
        n_clusters=len(clusters),
        precision=precision,
        recall=recall,
        rings_recovered=recovered,
        n_rings_planted=len(ring_members),
)
