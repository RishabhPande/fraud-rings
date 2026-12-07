"""Community detection: split the rings that components chain together.

Connected components merge on any single shared attribute. One stray
shared phone between two rings chains them into a single 12-member
blob, and no size filter can undo that merge. Louvain community
detection weights each link by signal strength and cuts the graph
where the density does not hold up, which is exactly at the bridge.
"""

from fraud_rings import (
    Entity,
    RingGenerator,
    detect_communities,
    evaluate,
    find_rings,
)

# Part 1: on standard generated data both detectors agree.
gen = RingGenerator(seed=42)
entities = gen.generate(n=500, n_rings=3)
print("generated data (seed 42, 500 entities, 3 planted rings):")
print("  components:", evaluate(entities, find_rings(entities)).summary())
print("  louvain:   ",
      evaluate(entities, detect_communities(entities)).summary())

# Part 2: two rings bridged by one shared phone number.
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

print("\nbridged rings (2 rings x 6 members, one shared phone):")
components = find_rings(bridged)
print(f"  components: {len(components)} cluster(s), "
      f"sizes {[c.size for c in components]} (rings chained together)")
communities = detect_communities(bridged)
print(f"  louvain:    {len(communities)} cluster(s), "
      f"sizes {[c.size for c in communities]} (bridge cut, rings split)")
for c in communities:
    ev = ", ".join(f"{k} x{v}" for k, v in c.evidence.items())
    print(f"    members {c.members[0]}..{c.members[-1]} | evidence: {ev}")
