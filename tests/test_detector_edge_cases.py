"""Edge-case tests for the detector and generator public API.

These cover boundary and empty-input behaviour that the main suites do
not isolate: evaluate() when one side of the comparison is empty,
min_size filtering on small hand-built groups, the inclusive burst
window boundary, address normalization switched off, the SSN Hamming
distance cut-off at exactly 2, and full-attribute generator
determinism.
"""
import dataclasses
from datetime import datetime, timedelta

from fraud_rings import (
    Entity,
    RingGenerator,
    detect_bursts,
    detect_communities,
    evaluate,
    find_rings,
    link_entities,
)
from fraud_rings.detection import RingCluster

BASE_TIME = datetime(2026, 1, 1, 9, 0, 0)


def ent(entity_id, ssn="111111111", phone=None, address=None,
        device_id=None, **kw):
    """An entity whose attributes are unique unless a test shares one."""
    base = dict(
        id=entity_id,
        name=f"Person {entity_id}",
        ssn=ssn,
        phone=phone if phone is not None else f"555-{entity_id}",
        email=f"{entity_id}@x.com",
        address=address if address is not None else f"{entity_id} Unique Road",
        device_id=device_id if device_id is not None else f"dev-{entity_id}",
        ip="10.0.0.1",
    )
    base.update(kw)
    return Entity(**base)


def timed(entity_id, when, **kw):
    return ent(entity_id, applied_at=when, **kw)


# -- evaluate() with nothing on one or both sides -------------------------

def test_evaluate_empty_input():
    m = evaluate([], [])
    assert m.n_clusters == 0
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.rings_recovered == 0
    assert m.n_rings_planted == 0


def test_evaluate_no_clusters_with_fraud_entities():
    entities = [
        ent("a", ssn="111111111", is_fraud=True, ring_id=0),
        ent("b", ssn="222222222", is_fraud=True, ring_id=0),
        ent("c", ssn="333333333"),
    ]
    m = evaluate(entities, [])
    assert m.n_clusters == 0
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.rings_recovered == 0
    assert m.n_rings_planted == 1


def test_evaluate_clusters_with_no_fraud_entities():
    entities = [ent("a", ssn="111111111"), ent("b", ssn="222222222")]
    clusters = [RingCluster(members=["a", "b"])]
    m = evaluate(entities, clusters)
    assert m.n_clusters == 1
    # Nothing clustered is fraud, and there is no fraud to recall.
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.rings_recovered == 0
    assert m.n_rings_planted == 0


def test_evaluate_ring_with_exactly_half_its_members_in_one_cluster_recovers():
    entities = [
        ent(f"r{i}", ssn=f"{i + 1}" * 9, is_fraud=True, ring_id=0)
        for i in range(4)
    ]
    clusters = [RingCluster(members=["r0", "r1"])]
    m = evaluate(entities, clusters)
    assert m.rings_recovered == 1
    assert m.n_rings_planted == 1
    assert m.precision == 1.0
    assert m.recall == 0.5


def test_evaluate_ring_below_half_in_any_one_cluster_does_not_recover():
    entities = [
        ent(f"r{i}", ssn=f"{i + 1}" * 9, is_fraud=True, ring_id=0)
        for i in range(4)
    ]
    # Two clusters hold one member each, so no single cluster reaches half.
    clusters = [RingCluster(members=["r0"]), RingCluster(members=["r1"])]
    m = evaluate(entities, clusters)
    assert m.rings_recovered == 0
    assert m.n_rings_planted == 1
    assert m.recall == 0.5


# -- find_rings min_size filtering ----------------------------------------

def _device_pair():
    return [
        ent("a", ssn="111111111", device_id="shared-dev"),
        ent("b", ssn="222222222", device_id="shared-dev"),
    ]


def test_find_rings_min_size_three_drops_a_pair():
    entities = _device_pair()
    assert len(find_rings(entities, min_size=2)) == 1
    assert find_rings(entities, min_size=3) == []


def test_find_rings_min_size_three_keeps_a_triple():
    entities = _device_pair() + [
        ent("c", ssn="333333333", device_id="shared-dev"),
    ]
    clusters = find_rings(entities, min_size=3)
    assert len(clusters) == 1
    assert clusters[0].members == ["a", "b", "c"]


# -- detect_bursts boundaries ----------------------------------------------

def test_detect_bursts_below_min_count_returns_nothing():
    entities = [
        timed(f"b{i}", BASE_TIME + timedelta(minutes=10 * i),
              ssn=f"{i + 1}" * 9)
        for i in range(5)
    ]
    assert detect_bursts(entities, window_hours=4.0, min_count=6) == []


def test_detect_bursts_ignores_entities_without_timestamps():
    timestamped = [
        timed(f"t{i}", BASE_TIME + timedelta(minutes=10 * i),
              ssn=f"{i + 1}" * 9)
        for i in range(5)
    ]
    untimestamped = [
        ent(f"n{i}", ssn=f"{i + 6}" * 9) for i in range(4)
    ]
    # 9 entities in total, but only 5 carry a timestamp, so a min_count
    # of 6 cannot be reached.
    assert detect_bursts(timestamped + untimestamped,
                         window_hours=4.0, min_count=6) == []


def test_detect_bursts_application_exactly_at_window_edge_counts_inside():
    entities = [
        timed("first", BASE_TIME, ssn="111111111"),
        timed("middle", BASE_TIME + timedelta(hours=2), ssn="222222222"),
        timed("edge", BASE_TIME + timedelta(hours=4), ssn="333333333"),
    ]
    bursts = detect_bursts(entities, window_hours=4.0, min_count=3)
    assert len(bursts) == 1
    assert bursts[0].member_ids == ["first", "middle", "edge"]
    assert bursts[0].end == BASE_TIME + timedelta(hours=4)


def test_detect_bursts_application_just_past_window_edge_does_not_count():
    entities = [
        timed("first", BASE_TIME, ssn="111111111"),
        timed("middle", BASE_TIME + timedelta(hours=2), ssn="222222222"),
        timed("late", BASE_TIME + timedelta(hours=4, seconds=1),
              ssn="333333333"),
    ]
    assert detect_bursts(entities, window_hours=4.0, min_count=3) == []


# -- link_entities address normalization on and off ------------------------

def _street_variant_pair():
    return [
        ent("a", ssn="111111111", address="100 Main Street, Springfield"),
        ent("b", ssn="222222222", address="100 Main St, Springfield"),
    ]


def test_link_entities_normalized_links_street_st_variant():
    edges = link_entities(_street_variant_pair(), normalize_addresses=True)
    assert len(edges) == 1
    assert "shared address" in edges[0].reasons


def test_link_entities_unnormalized_does_not_link_street_st_variant():
    assert link_entities(_street_variant_pair(),
                         normalize_addresses=False) == []


# -- link_entities SSN Hamming distance cut-off ----------------------------

def test_ssn_at_hamming_distance_two_does_not_link():
    # 123456789 vs 123456700 differ in exactly the last two digits.
    e1 = ent("a", ssn="123456789")
    e2 = ent("b", ssn="123456700")
    assert link_entities([e1, e2]) == []


def test_identical_ssn_links():
    e1 = ent("a", ssn="123456789")
    e2 = ent("b", ssn="123456789")
    edges = link_entities([e1, e2])
    assert len(edges) == 1
    assert "near-duplicate SSN" in edges[0].reasons


# -- detect_communities edge cases ------------------------------------------

def test_detect_communities_with_no_links_returns_empty():
    entities = [
        ent("a", ssn="111111111"),
        ent("b", ssn="222222222"),
        ent("c", ssn="333333333"),
    ]
    assert link_entities(entities) == []
    assert detect_communities(entities) == []


def test_detect_communities_min_size_filters_a_pair():
    entities = _device_pair()
    communities = detect_communities(entities, min_size=2)
    assert len(communities) == 1
    assert communities[0].members == ["a", "b"]
    assert detect_communities(entities, min_size=3) == []


# -- RingGenerator determinism ----------------------------------------------

def _full_record(entities):
    return [dataclasses.asdict(e) for e in entities]


def test_generator_same_seed_gives_identical_ids_and_attributes():
    a = RingGenerator(seed=99).generate(n=80, n_rings=2)
    b = RingGenerator(seed=99).generate(n=80, n_rings=2)
    assert [e.id for e in a] == [e.id for e in b]
    assert _full_record(a) == _full_record(b)


def test_generator_different_seeds_give_different_attributes():
    a = RingGenerator(seed=1).generate(n=80, n_rings=2)
    b = RingGenerator(seed=2).generate(n=80, n_rings=2)
    # Both runs use the same id pool (ids are assigned by position
    # before the generator shuffles the output), but the attributes
    # behind those ids, and their shuffled order, must differ.
    assert sorted(e.id for e in a) == sorted(e.id for e in b)
    assert _full_record(a) != _full_record(b)
