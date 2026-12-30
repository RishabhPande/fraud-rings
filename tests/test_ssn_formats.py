"""SSN formatting must not hide a near-duplicate or invent one."""
import pytest

from fraud_rings.detection import link_entities
from fraud_rings.generator import Entity


def _ent(entity_id, ssn):
    return Entity(id=entity_id, name=entity_id, ssn=ssn, phone="", email="",
                  address="", device_id="", ip="")


def _reasons(a, b):
    return [r for e in link_entities([_ent("a", a), _ent("b", b)]) for r in e.reasons]


@pytest.mark.parametrize("a, b", [
    ("123-45-6789", "123-45-6780"),
    ("123-45-6789", "123456789"),
    ("123 45 6789", "923456789"),
    ("123456789 ", "123456789"),
])
def test_formatted_ssns_are_compared_as_digits(a, b):
    assert _reasons(a, b) == ["near-duplicate SSN"]


@pytest.mark.parametrize("a, b", [
    ("XXX-XX-1234", "XXX-XX-1235"),
    ("1234", "1235"),
    ("1", "2"),
    ("123-45-6789", "123-45-6700"),
])
def test_partial_masked_or_distinct_values_do_not_link(a, b):
    assert _reasons(a, b) == []
