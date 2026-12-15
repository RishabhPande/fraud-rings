"""Bridge detection: the single links holding two groups together."""

from fraud_rings import (
    Bridge,
    Entity,
    RingGenerator,
    find_bridges,
    find_rings,
    link_entities,
)


def ent(eid, ssn, phone, device, address):
    return Entity(id=eid, name=f"Person {eid}", ssn=ssn, phone=phone,
                  email=f"{eid}@x.com", address=address,
                  device_id=device, ip="10.0.0.1")


def chain():
    """A-B-C: A shares a device with B, B shares a phone with C,
    A and C share nothing."""
    return [
        ent("a", "111111111", "5550000001", "dev-1", "1 Alpha St, Springfield"),
        ent("b", "222222222", "5550000002", "dev-1", "2 Beta St, Springfield"),
        ent("c", "333333333", "5550000002", "dev-2", "3 Gamma St, Springfield"),
    ]


def bridged_rings():
    """Two dense 6-member rings joined by one shared phone (a0-b0).

    Inside each ring every member shares the ring device, so the
    internal graph is a clique with no bridges. The only cross-ring
    link is the phone shared by a0 and b0.
    """
    def member(prefix, i, ssn, device, phone, ring_id):
        return Entity(id=f"{prefix}{i}", name=f"{prefix} Person {i}",
                      ssn=ssn, phone=phone, email=f"{prefix}{i}@x.com",
                      address=f"{i} {prefix} Street, Springfield",
                      device_id=device, ip=f"10.1.{i}.1",
                      is_fraud=True, ring_id=ring_id)

    ring_a = [member("a", i, f"11122333{i}", "dev-A",
                     "5550001111" if i == 0 else f"555100{i:04d}", 0)
              for i in range(6)]
    ring_b = [member("b", i, f"99988777{i}", "dev-B",
                     "5550001111" if i == 0 else f"555200{i:04d}", 1)
              for i in range(6)]
    return ring_a + ring_b


def test_two_rings_bridged_by_one_shared_phone():
    bridges = find_bridges(bridged_rings())
    assert len(bridges) == 1
    bridge = bridges[0]
    assert isinstance(bridge, Bridge)
    assert (bridge.a, bridge.b) == ("a0", "b0")
    assert bridge.side_a == [f"a{i}" for i in range(6)]
    assert bridge.side_b == [f"b{i}" for i in range(6)]
    assert bridge.size_a == 6 and bridge.size_b == 6


def test_splitting_on_the_bridge_recovers_the_two_rings():
    entities = bridged_rings()
    assert len(find_rings(entities)) == 1  # components chain them together
    bridge = find_bridges(entities)[0]
    assert {tuple(bridge.side_a), tuple(bridge.side_b)} == {
        tuple(f"a{i}" for i in range(6)),
        tuple(f"b{i}" for i in range(6)),
    }


def test_dense_ring_with_multiple_shared_attributes_has_no_bridges():
    # Four entities sharing a device, a phone and an address: a clique
    # where every pair has several independent links in one edge, and
    # every node reaches every other node by more than one route.
    entities = [
        ent(f"d{i}", f"{i + 1}" * 9, "5559998888", "dev-dense",
            "9 Dense St, Springfield")
        for i in range(4)
    ]
    assert len(link_entities(entities)) == 6  # all pairs linked
    assert find_bridges(entities) == []


def test_simple_chain_both_edges_are_bridges():
    bridges = find_bridges(chain())
    assert [(b.a, b.b) for b in bridges] == [("a", "b"), ("b", "c")]
    first, second = bridges
    assert first.side_a == ["a"] and first.side_b == ["b", "c"]
    assert (first.size_a, first.size_b) == (1, 2)
    assert second.side_a == ["a", "b"] and second.side_b == ["c"]
    assert (second.size_a, second.size_b) == (2, 1)


def test_bridge_in_one_of_two_disconnected_components():
    triangle = [
        ent(f"t{i}", f"{i + 5}" * 9, f"555777000{i}", "dev-tri",
            f"{20 + i} Triangle St, Springfield")
        for i in range(3)
    ]
    bridges = find_bridges(chain() + triangle)
    # both bridges come from the chain, the dense triangle adds none
    assert [(b.a, b.b) for b in bridges] == [("a", "b"), ("b", "c")]
    for b in bridges:
        assert not (set(b.side_a) | set(b.side_b)) & {f"t{i}" for i in range(3)}


def test_isolated_entities_produce_no_bridges():
    entities = [
        ent(f"s{i}", f"{i + 1}" * 9, f"555111000{i}", f"dev-solo-{i}",
            f"{30 + i} Solo St, Springfield")
        for i in range(3)
    ]
    assert link_entities(entities) == []
    assert find_bridges(entities) == []


def test_empty_input_produces_no_bridges():
    assert find_bridges([]) == []


def test_single_entity_produces_no_bridges():
    assert find_bridges(chain()[:1]) == []


def test_bridge_reasons_carried_through():
    entities = [
        ent("a", "111111111", "5554242424", "dev-a", "1 Alpha St, Springfield"),
        ent("b", "222222222", "5554242424", "dev-b", "2 Beta St, Springfield"),
    ]
    bridges = find_bridges(entities)
    assert len(bridges) == 1
    assert bridges[0].reasons == ["shared phone"]
    assert bridges[0].side_a == ["a"] and bridges[0].side_b == ["b"]


def test_find_bridges_is_deterministic_and_order_independent():
    entities = bridged_rings() + chain()
    first = find_bridges(entities)
    second = find_bridges(entities)
    shuffled = find_bridges(list(reversed(entities)))
    assert first == second == shuffled
    keys = [(b.a, b.b, tuple(b.reasons), tuple(b.side_a), tuple(b.side_b))
            for b in first]
    assert keys == sorted(keys, key=lambda k: (k[0], k[1]))


def test_generated_data_bridges_are_real_edges_with_partitioning_sides():
    entities = RingGenerator(seed=42).generate(n=500, n_rings=3)
    bridges = find_bridges(entities)
    edge_pairs = {(e.a, e.b) for e in link_entities(entities)}
    clusters = {frozenset(c.members) for c in find_rings(entities)}
    for bridge in bridges:
        assert (bridge.a, bridge.b) in edge_pairs
        assert bridge.a in bridge.side_a and bridge.b in bridge.side_b
        assert not set(bridge.side_a) & set(bridge.side_b)
        # the two sides together are exactly one connected component
        assert frozenset(bridge.side_a) | frozenset(bridge.side_b) in clusters
        assert bridge.size_a + bridge.size_b == len(
            set(bridge.side_a) | set(bridge.side_b))


def test_generated_data_dense_planted_rings_have_no_bridges():
    # Planted rings share device and phone pools plus near-duplicate
    # SSNs, so every member reaches the others by several routes and
    # no single link holds a ring together. On the standard generated
    # data there are no bridges at all.
    for seed, n, n_rings in [(42, 500, 3), (7, 300, 2)]:
        entities = RingGenerator(seed=seed).generate(n=n, n_rings=n_rings)
        assert len(find_rings(entities)) == n_rings
        assert find_bridges(entities) == []
