from fraud_rings import link_entities
from fraud_rings.generator import Entity


def _records(first, second):
    return [
        Entity(id=str(i), name="x", ssn="", phone=phone, email="", address="",
               device_id="", ip="")
        for i, phone in enumerate((first, second))
    ]


def test_the_same_number_links_however_it_is_written():
    for other in ("(408) 555-0101", "408.555.0101", "408 555 0101"):
        edges = link_entities(_records("4085550101", other))
        assert [edge.reasons for edge in edges] == [["shared phone"]], other


def test_placeholders_are_not_a_shared_phone():
    for value in ("N/A", "unknown", "-"):
        assert link_entities(_records(value, value)) == []


def test_different_numbers_and_extensions_stay_apart():
    assert link_entities(_records("408-555-0101", "408-555-0102")) == []
    assert link_entities(_records("408-555-0101 x1", "408-555-0101 x2")) == []
