from datetime import datetime

import pytest

from fraud_rings import find_rings, link_entities
from fraud_rings.generator import Entity


def entity(eid, **values):
    n = int(eid[1:])
    fields = dict(device_id=f"dev-{n}", phone=f"555-000{n}",
                  address=f"{n} Oak St", ssn=str(n) * 9)
    fields.update(values)
    return Entity(id=eid, name=eid, email=f"{eid}@example.com",
                  ip=f"10.0.0.{n}", applied_at=datetime(2026, 1, 1), **fields)


@pytest.mark.parametrize("field", ["device_id", "phone", "address", "ssn"])
@pytest.mark.parametrize("blank", ["", "   ", None])
@pytest.mark.parametrize("normalize", [True, False])
def test_two_records_missing_a_value_are_not_linked(field, blank, normalize):
    records = [entity("e1", **{field: blank}), entity("e2", **{field: blank})]
    assert link_entities(records, normalize_addresses=normalize) == []


def test_missing_values_do_not_hide_a_real_shared_attribute():
    records = [entity("e1", phone="", device_id="same"),
               entity("e2", phone="", device_id="same"),
               entity("e3", phone="")]
    rings = find_rings(records)

    assert [r.members for r in rings] == [["e1", "e2"]]
    assert rings[0].evidence == {"shared device": 1}


def test_unit_without_a_street_is_not_a_shared_address():
    records = [entity("e1", address="Apt 3"), entity("e2", address="Apt 3")]
    assert link_entities(records) == []
