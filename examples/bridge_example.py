"""Bridge detection: name the one link chaining two rings together.

Connected components merge on any single shared attribute, so two
rings joined by one shared phone come back as a single component and
nothing in that result says where the weak point is. find_bridges()
names it exactly: the one edge whose removal splits the component,
and the two sides it was holding together.
"""

from fraud_rings import Entity, find_bridges, find_rings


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
bridged = ring_a + ring_b

components = find_rings(bridged)
print("bridged rings (2 rings x 6 members, one shared phone):")
print(f"  components: {len(components)} cluster(s), "
      f"sizes {[c.size for c in components]} (rings chained together)")

bridges = find_bridges(bridged)
print(f"  bridges: {len(bridges)}")
for bridge in bridges:
    print(f"    {bridge.a} - {bridge.b} via {', '.join(bridge.reasons)}")
    print(f"    side a ({bridge.size_a}): {bridge.side_a}")
    print(f"    side b ({bridge.size_b}): {bridge.side_b}")
    print("    splitting on this bridge recovers the two planted rings: "
          f"{bridge.size_a} + {bridge.size_b} members, "
          "each side is exactly one ring")
