import pytest

from fraud_rings import (
    Burst,
    Entity,
    RingGenerator,
    detect_bursts,
    detect_communities,
    evaluate,
    find_rings,
    link_entities,
)


def make(seed=7, n=200, n_rings=3):
    return RingGenerator(seed=seed).generate(n=n, n_rings=n_rings)


def test_generator_plants_requested_ring_count():
    entities = make(n=200, n_rings=4)
    ring_ids = {e.ring_id for e in entities if e.is_fraud}
    assert ring_ids == {0, 1, 2, 3}
    fraud = [e for e in entities if e.is_fraud]
    assert all(e.ring_id is not None for e in fraud)
    benign = [e for e in entities if not e.is_fraud]
    assert all(e.ring_id is None for e in benign)
    assert len(entities) == 200


def test_generator_is_deterministic():
    a = make(seed=123)
    b = make(seed=123)
    assert [e.ssn for e in a] == [e.ssn for e in b]


def test_near_duplicate_ssn_links():
    gen = RingGenerator(seed=1)
    e1 = Entity(id="a", name="A", ssn="123456789", phone="111",
                email="a@x.com", address="1 Main", device_id="d1", ip="1.1.1.1")
    e2 = Entity(id="b", name="B", ssn="123456780", phone="222",
                email="b@x.com", address="2 Main", device_id="d2", ip="2.2.2.2")
    edges = link_entities([e1, e2])
    assert len(edges) == 1
    assert "near-duplicate SSN" in edges[0].reasons


def test_dissimilar_ssn_does_not_link():
    e1 = Entity(id="a", name="A", ssn="123456789", phone="111",
                email="a@x.com", address="1 Main", device_id="d1", ip="1.1.1.1")
    e2 = Entity(id="b", name="B", ssn="987654321", phone="222",
                email="b@x.com", address="2 Main", device_id="d2", ip="2.2.2.2")
    assert link_entities([e1, e2]) == []


def test_shared_device_links():
    e1 = Entity(id="a", name="A", ssn="111111111", phone="111",
                email="a@x.com", address="1 Main", device_id="shared",
                ip="1.1.1.1")
    e2 = Entity(id="b", name="B", ssn="222222222", phone="222",
                email="b@x.com", address="2 Main", device_id="shared",
                ip="2.2.2.2")
    edges = link_entities([e1, e2])
    assert len(edges) == 1
    assert "shared device" in edges[0].reasons


def test_connected_components_recover_planted_ring():
    entities = make(seed=11, n=150, n_rings=2)
    clusters = find_rings(entities)
    assert len(clusters) >= 2
    # every fraud entity should be inside some cluster
    clustered = {m for c in clusters for m in c.members}
    fraud_ids = {e.id for e in entities if e.is_fraud}
    assert fraud_ids <= clustered


def test_benign_entities_mostly_unlinked():
    entities = make(seed=5, n=300, n_rings=2)
    clusters = find_rings(entities)
    clustered = {m for c in clusters for m in c.members}
    benign_ids = {e.id for e in entities if not e.is_fraud}
    false_linked = len(clustered & benign_ids)
    assert false_linked / len(benign_ids) < 0.05


def test_evaluate_precision_recall_sane():
    entities = make(seed=9, n=300, n_rings=3)
    clusters = find_rings(entities)
    metrics = evaluate(entities, clusters)
    assert metrics.precision > 0.8
    assert metrics.recall > 0.8
    assert metrics.rings_recovered == metrics.n_rings_planted == 3
    assert "[detect]" in metrics.summary()


def test_empty_and_singleton_inputs():
    assert find_rings([]) == []
    e = Entity(id="solo", name="S", ssn="123456789", phone="111",
               email="s@x.com", address="1 Main", device_id="d9", ip="9.9.9.9")
    assert find_rings([e]) == []
    m = evaluate([e], [])
    assert m.precision == 0.0 and m.recall == 0.0


# -- temporal burst detection --------------------------------------------

def _ring_ids_in_burst(entities, burst):
    by_id = {e.id: e for e in entities}
    return {by_id[i].ring_id for i in burst.member_ids
            if by_id[i].ring_id is not None}


def test_bursts_recover_planted_rings():
    entities = make(seed=21, n=500, n_rings=3)
    bursts = detect_bursts(entities)
    assert len(bursts) >= 3
    # every planted ring has a burst covering >= half its members
    ring_members = {}
    for e in entities:
        if e.ring_id is not None:
            ring_members.setdefault(e.ring_id, set()).add(e.id)
    for rid, members in ring_members.items():
        assert any(
            len(members & set(b.member_ids)) >= len(members) / 2
            for b in bursts
        ), f"ring {rid} has no covering burst"


def test_no_bursts_in_uniform_benign_traffic():
    entities = RingGenerator(seed=22).generate(n=300, n_rings=0)
    assert detect_bursts(entities) == []


def test_bursts_catch_attribute_clean_ring():
    # adversarial ring: every attribute unique, so link-based detection
    # sees nothing — but all 8 apply within one hour.
    from datetime import datetime, timedelta
    base = datetime(2026, 3, 1, 12, 0, 0)
    entities = [
        Entity(id=f"clean-{i}", name=f"Person {i}",
               ssn=f"{100000000 + i * 7919}", phone=f"555{i:07d}",
               email=f"p{i}@x.com", address=f"{i} Unique Way",
               device_id=f"dev-clean-{i}", ip=f"10.0.0.{i}",
               applied_at=base + timedelta(minutes=i * 7))
        for i in range(8)
    ]
    assert find_rings(entities) == []          # linking sees nothing
    bursts = detect_bursts(entities)
    assert len(bursts) == 1                    # burst catches it
    assert bursts[0].size == 8
    assert "[burst]" in bursts[0].summary()


def test_burst_detection_handles_missing_timestamps():
    e1 = Entity(id="a", name="A", ssn="1", phone="1", email="a@x.com",
                address="1 Main", device_id="d1", ip="1.1.1.1")
    e2 = Entity(id="b", name="B", ssn="2", phone="2", email="b@x.com",
                address="2 Main", device_id="d2", ip="2.2.2.2")
    assert detect_bursts([e1, e2]) == []
    assert detect_bursts([]) == []


def test_generator_timestamps_are_deterministic():
    a = RingGenerator(seed=77).generate(n=120, n_rings=2)
    b = RingGenerator(seed=77).generate(n=120, n_rings=2)
    assert [e.applied_at for e in a] == [e.applied_at for e in b]
    # ring members cluster in time, benign spread out
    fraud_ts = sorted(e.applied_at for e in a if e.is_fraud)
    span = (fraud_ts[-1] - fraud_ts[0]).total_seconds() / 3600
    assert span < 24 * 90  # sanity: within the generation window


def _bridged_rings():
    """Two clean rings chained by a single shared phone number.

    Each ring shares a device and near-duplicate SSNs internally. The
    only cross-ring link is one phone shared by a0 and b0, so connected
    components see one blob while the weighted graph has an obvious cut.
    """
    def member(prefix, i, ssn, device, phone, ring_id):
        return Entity(id=f"{prefix}{i}", name=f"{prefix} Person {i}",
                      ssn=ssn, phone=phone, email=f"{prefix}{i}@x.com",
                      address=f"{i} {prefix} Street, Springfield",
                      device_id=device, ip=f"10.1.{i}.1",
                      is_fraud=True, ring_id=ring_id)

    a_ssns = [f"11122333{i}" for i in range(6)]
    b_ssns = [f"99988777{i}" for i in range(6)]
    ring_a = [member("a", i, a_ssns[i], "dev-A",
                     "5550001111" if i == 0 else f"555100{i:04d}", 0)
              for i in range(6)]
    ring_b = [member("b", i, b_ssns[i], "dev-B",
                     "5550001111" if i == 0 else f"555200{i:04d}", 1)
              for i in range(6)]
    return ring_a + ring_b


def test_communities_split_bridged_rings():
    entities = _bridged_rings()
    components = find_rings(entities)
    assert len(components) == 1 and components[0].size == 12

    communities = detect_communities(entities)
    assert len(communities) == 2
    assert sorted(c.size for c in communities) == [6, 6]
    # each community is purely one planted ring
    by_id = {e.id: e for e in entities}
    for c in communities:
        assert len({by_id[m].ring_id for m in c.members}) == 1
    metrics = evaluate(entities, communities)
    assert metrics.rings_recovered == 2


def test_communities_recover_planted_rings():
    entities = make(seed=42, n=500, n_rings=3)
    communities = detect_communities(entities)
    metrics = evaluate(entities, communities)
    assert metrics.precision > 0.8
    assert metrics.recall > 0.8
    assert metrics.rings_recovered == metrics.n_rings_planted == 3
    # cluster evidence is recorded, same shape as find_rings
    assert all(c.evidence for c in communities)


def test_communities_are_deterministic():
    entities = make(seed=7, n=300, n_rings=3)
    first = [c.members for c in detect_communities(entities)]
    second = [c.members for c in detect_communities(entities)]
    assert first == second


def test_communities_empty_and_singleton_inputs():
    assert detect_communities([]) == []
    e = Entity(id="solo", name="S", ssn="123456789", phone="111",
               email="s@x.com", address="1 Main", device_id="d9",
               ip="9.9.9.9")
    assert detect_communities([e]) == []


def test_communities_respect_min_size():
    entities = _bridged_rings()
    assert detect_communities(entities, min_size=7) == []
    assert len(detect_communities(entities, min_size=6)) == 2


def test_higher_resolution_splits_finer():
    entities = make(seed=42, n=500, n_rings=3)
    coarse = detect_communities(entities, resolution=1.0)
    fine = detect_communities(entities, resolution=1.5)
    assert len(fine) > len(coarse)
    # the finer cut still recovers every planted ring
    assert evaluate(entities, fine).rings_recovered == 3
