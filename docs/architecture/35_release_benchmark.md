# 35. Consolidated release benchmark at 0.10 mm (2026-12-21)

One campaign on the current Development code: Modes 1, 2 and 3 at 0.10 mm only, every case
compared with its previous 0.10 mm result. No algorithm was changed during the campaign; the
benchmark harness only gained measurements (see Method). The 0.05 mm tier was not run.

Data: `benchmarks/manifests/release_r35.json` (aggregates and every case against its previous
result), `benchmarks/manifests/redesign/r35_mode1.jsonl` (Mode 1 rows). The Mode 2 and 3 rows
and job folders are under `data/benchmarks/experiments/` (not versioned).

## Summary

| Status at 0.10 mm | Mode 1 (108) | Mode 2 (53) | Mode 3 (32) | All (193) |
|---|---|---|---|---|
| Success | **55** (50.9 %), was 51 | 47 (88.7 %), was 47 | **9** (28.1 %), was 7 | 111 (57.5 %), was 105 |
| Success with warnings | 4 (3.7 %), was 0 | 0, was 0 | 0, was 1 | 4, was 1 |
| Inconclusive | 31 (28.7 %), was 28 | 5 (9.4 %), was 5 | 16 (50.0 %), was 15 | 52 (26.9 %), was 48 |
| Not resolvable | 12 (11.1 %), was 12 | 0 | 0 | 12, was 12 |
| Failed | **6** (5.6 %), was 17 | 1 (1.9 %), was 1 | **7** (21.9 %), was 9 | 14 (7.3 %), was 27 |
| of which timeouts | 4, was 10 | 0, was 0 | 1, was 2 | 5, was 12 |

- **Mode 1.** Failures fell from 17 to 6. Six of the ten previous timeouts now finish: two are
  successes, two are warnings and two are inconclusive. Classes: genuine CAD 70 (was 66), mixed 13
  (16), faceted 21 (15), no result 4 (11). Three cases moved to a weaker class (below). Every
  delivered solid passes S1-S3 and the STEP round trip.
  - What blocks further progress is certification, not accuracy. All 31 inconclusive cases are
    faceted or mixed results whose self-intersection check (S4) could not decide. Two failures
    are artefacts of the coarse mesh: the result matches the ground truth to 1e-6 mm and
    0.050 mm.
- **Mode 2.** Unchanged: every case has its previous status, and no true error moved by more
  than 1 µm.
- **Mode 3.** Gaun Eq. (21) within 0.10 mm on 28 of 31 measured cases (was 20 of 30).
  - Of 30 paired cases, 21 improved by more than 1 µm, 7 crossed into the target, none crossed
    out, and one got worse by 4 µm (still within the target).
  - Success rose from 7 to 9 and failures fell from 9 to 7.
  - 16 of 32 cases remain inconclusive, all because of S4 or the STEP round trip's S4, plus two
    hit the validation budget.
- **Failure mechanisms.** Of the 78 cases that are not an unconditional success, 51 (65 %) are
  undecided or lost self-intersection decisions:
  - Mode 1: S4 on faceted and mixed results, 31 cases;
  - Modes 2 and 3: S4 relative to the reference, 12 cases;
  - Modes 2 and 3: S4 after the STEP round trip, 8 cases.

  Only 6 cases show a proven geometric defect (self-intersection, invalid or open solid, a
  tessellation failure, a changed face after the round trip). The roadmap therefore starts with
  the S4 decision paths, then the faceted fallback.

## Mode 1: mesh to CAD (108 cases)

**Status and class.**

| | Genuine CAD | Mixed | Faceted | No result | Total |
|---|---|---|---|---|---|
| Success | 53 | 2 | 0 | 0 | 55 |
| Success with warnings | 4 | 0 | 0 | 0 | 4 |
| Inconclusive | 0 | 11 | 20 | 0 | 31 |
| Not resolvable | 11 | 0 | 1 | 0 | 12 |
| Failed | 2 | 0 | 0 | 4 (timeouts) | 6 |
| Total (previous) | 70 (66) | 13 (16) | 21 (15) | 4 (11) | 108 |

Changes against the previous run (`m10`, 2026-12-18):
- 51 successes, 27 inconclusive, 12 not resolvable and 6 failures kept their status.
- **Seven failures improved:**
  - four timeouts now finish: NASA `hpt_vane1` medium and `hpt_vane2` medium are successes;
    `hpt_vane2` coarse and ABC `1913` coarse are warnings;
  - `aerofoil` noisy is now a success;
  - Fusion `132527` fine and coarse moved from accuracy failure to a warning under the 5 %
    local-deviation rule. Their true error, 0.121 mm on 1.7 % of samples, confirms a real local
    deviation.
- **Four failures became inconclusive:** `aerofoil` coarse, `bracket` coarse, `prim_sph_torus`
  coarse and ABC `2562` fine are now delivered faceted.
- ABC `2286` coarse moved from inconclusive to success.

**Weaker class (regressions to investigate):**
- ABC `1349` coarse, mixed → faceted. "The mixed solid failed its solid checks / round trip";
  true max 0.072 → 0.1005 mm, now 0.5 µm above the target on 0.002 % of samples.
- ABC `2238` fine, mixed → faceted. Area check of the mixed solid; true error unchanged.
- `bracket` coarse, genuine → faceted. It failed accuracy before (true 0.441 mm) and is
  inconclusive now (0.452 mm).

Fusion `116576` fine moved mixed → genuine CAD.

**Deviations at 0.10 mm.** For the 104 cases with a result: true error two-sided against the
ground-truth CAD; mesh vertices to the result; the product's own measure against the mesh.

| Per-case statistic | Median | P95 over cases | Max |
|---|---|---|---|
| True error, max (mm) | 0.0085 | 0.306 | 0.533 |
| True error, RMS (mm) | 0.0013 | 0.057 | 0.239 |
| True error, P95 (mm) | 1.4e-5 | 0.127 | 0.340 |
| True error, P99 (mm) | 0.0059 | 0.204 | 0.398 |
| True error, share above 0.10 mm | 0 % | 5.6 % | 89.8 % |
| Mesh vertices to result, max (mm, 103 cases) | 4.9e-7 | 0.021 | 0.048 |
| Product, mesh two-sided max (mm) | 0.012 | 0.138 | 0.351 |

- **True error within 0.10 mm:** 91 of 104 cases, by class:
  - genuine CAD 66 of 70 (median per-case max 0.0048 mm);
  - mixed 12 of 13;
  - faceted 13 of 21. A faceted result reproduces the mesh, so on coarse meshes it carries the
    mesh's chordal error. `prim_sph_torus` coarse has 89.8 % of its samples above the target.
- Of 97 cases with a true error both times, 2 improved by more than 1 µm and 3 got worse.
- **Mesh vertices** lie within 0.10 mm of the result in every case; the largest distance is
  0.048 mm. The measurement was skipped for one case near its time limit.

**Checks.** On the 104 delivered solids:
- S1 validity, S2 closure and S3 solid structure pass in all 104.
- S4 self-intersection: 73 pass, 31 inconclusive, none intersecting.
- STEP round trip: all 104 pass; every re-imported solid is valid.

**Runtimes and memory.**

| | Median | P95 | Max |
|---|---|---|---|
| Reconstruction (s) | 8.4 | 102 | 137 |
| Validation (s) | 7.0 | 100 | 168 |
| Product wall (s), previous | 18.7, was 50.2 | 155, was 405 | 282, was 719 |
| Peak working set (MB), previous | 295, was 283 | 858, was 543 | 1167, was 712 |

- The per-case wall time ratio (new/previous, 98 pairs) has a median of 0.41. The previous run
  shared the machine between twelve processes, this one between four; the performance commits
  since `5c5e069` contribute too. This campaign cannot separate the two.
- Peak memory rose by more than 20 % in 15 of 98 paired cases. 13 of them are faceted or mixed
  inconclusive results whose S4 runs to its time or sample cap; the cause is not isolated here.

**SimJEB mesh cases.** The case manifest has six more cases (`fe:simjeb:*`), outside the
previous 108-case comparison; they ran once:
- four timeouts at 900 s, as in every earlier campaign;
- `fe:simjeb:21` cannot be built: its reference STEP is not a single valid solid, a dataset
  limitation present since `v130`;
- `fe:simjeb:169` now finishes for the first time (faceted, inconclusive, 443 s, true max
  0.144 mm, peak 4.4 GB).

## Mode 2: CAD + deformed mesh (53 cases)

| Status | Now | Previous |
|---|---|---|
| Success | 47 (88.7 %) | 47 |
| Inconclusive | 5 (9.4 %) | 5 |
| Failed | 1 (1.9 %) | 1 |

Every case kept its status; no true shape error changed by more than 1 µm.

**Deviations.** True shape error against the exact deformed reference, 52 cases with a result:

| Per-case statistic | Median | P95 over cases | Max |
|---|---|---|---|
| Max (mm) | 0.030 | 0.085 | 0.10004 |
| RMS (mm) | 0.0067 | 0.018 | 0.028 |
| P95 (mm) | 0.011 | 0.041 | 0.088 |
| P99 (mm) | 0.026 | 0.077 | 0.099 |

- 51 of 52 cases lie within 0.10 mm everywhere.
- `block_features_000` bending exceeds the target by 0.04 µm on 0.014 % of its samples. It is a
  success because the product measures against the deformed mesh, which it meets; this was
  already so before.

**Checks.**
- S1-S3, S5 and S6 pass on all 52 results.
- S4: 49 pass, 3 inconclusive (both aerofoil bending cases, `bracket_001` bending).
- STEP round trip: 47 pass, 5 inconclusive. The three S4 cases are inconclusive there too. Two
  aerofoil cases (`aerofoil_000` combined, `aerofoil_002` local bump) are inconclusive only in
  the round trip: their S4 passes before export but is undecided on the re-imported shape.
- `bracket_000` torsion fails before validation: `KERNEL.TESSELLATION_FAILED` on the morphed
  shape.

**Runtimes and memory.**
- Reconstruction: median 3.3 s, P95 21.9 s, max 26.5 s.
- Validation: median 8.7 s, P95 31.2 s, max 96.1 s.
- Wall time: median 29.2 s, was 24.6 s. The paired median ratio is 1.21; this run shared the
  machine with Mode 1's two workers.
- Peak working set: median 589 MB, P95 1071 MB, max 1745 MB (aerofoil bending). The previous
  manifest has no memory figures.

## Mode 3: CAD + FE displacements, SimJEB (32 cases)

| Status | Now | Previous |
|---|---|---|
| Success | 9 (28.1 %) | 7 |
| Success with warnings | 0 | 1 |
| Inconclusive | 16 (50.0 %) | 15 |
| Failed | 7 (21.9 %), 1 timeout | 9, 2 timeouts |

**Status changes:**
- `simjeb_576`: failed (S6) → success.
- `simjeb_121`: warning → success; Eq. 21 went from 0.103 to 0.064 mm.
- `simjeb_268`: failed → inconclusive. Its 0.629 mm maximum is unchanged but covers only 0.11 %
  of nodes, so the local-deviation rule (report 29) now warns. S4 decides the status.
- `simjeb_630` no longer times out: reconstruction finishes in 587 s of its 600 s budget. The
  result is an open shell (2 free edges), so it fails S2/S3.

**Deviations.**

| | Now | Previous |
|---|---|---|
| Eq. (21) max within 0.10 mm | **28 of 31** | 20 of 30 |
| Eq. (21) max per case: median / P95 / max (mm) | 0.044 / 0.179 / 0.629 | 0.059 / 0.549 / 0.854 |
| Nodes above 0.10 mm (exact share): median / mean / max | 0 / 0.036 % / 0.77 % | not recorded |
| Independent distance, 3 000 nodes, per case: max (median / max) | 0.043 / 0.521 mm | not recorded |
| Independent RMS (median / max) | 0.0067 / 0.016 mm | not recorded |
| Independent P95 (median / max) | 0.015 / 0.030 mm | not recorded |
| Independent P99 (median / max) | 0.026 / 0.086 mm | not recorded |

**Paired Eq. 21 (30 cases):**
- 21 improved by more than 1 µm.
- Seven crossed into the target: `simjeb_55` 0.18 → 0.044, `270` 0.45 → 0.044, `275`, `515`,
  `459`, `121` and `518` 0.37 → 0.085.
- None crossed out. `simjeb_9` got worse by 4 µm (0.054 → 0.058).
- Above the target now: `268` (0.629, local), `220` (0.198) and `473` (0.160).

The commits since `dc3cc0d` include the boundary-budget morph (`780f9f4`), the sparse-edge fix
(`d0a8077`) and the centred freeform solve (`d165558`). This campaign does not attribute
individual cases to commits.

**Checks.** On the 31 results:

| Check | Pass | Inconclusive | Fail | Cases |
|---|---|---|---|---|
| S1 validity | 30 | | 1 | `270`: invalid wires on 3 faces |
| S2/S3 closure, solid | 30 | | 1 | `630`: open shell |
| S4 self-intersection | 17 | 12 | 2 | intersecting: `220`, `473` |
| S5 topology | 31 | | | |
| S6 entity tolerance | 29 | | 2 | `220`, `473`: 0.19-0.20 mm |
| STEP round trip | 9 | 14 | 2 | `148` (S4), `446` (S5); 2 not evaluated (validation budget), 4 not run after an earlier failure |

**Runtimes and memory** (median / P95 / max):
- Reconstruction: 152 / 425 / 587 s, previous median 137 s.
- Validation: 170 / 366 / 590 s, previous median 153 s.
- Wall time: 363 / 744 / 869 s, previous median 330 s.
- Peak working set: 1010 / 2913 / 3629 MB. The largest are `630` (3.6 GB) and `348` (3.4 GB);
  `394` timed out at 1.8 GB.

Paired, reconstruction is 10.5 % slower and validation 9.9 % slower (median). This run had four
case processes on the machine and the previous one two. Mode 1 runs 2.4 times faster under the
opposite change in load, so load dominates these differences.

## Remaining failure mechanisms, ranked

The table covers every case that is not an unconditional success (78 of 193), each under the
mechanism that decides its status. Warnings (4, Mode 1) are listed separately below it.

| # | Mechanism | Mode 1 | Mode 2 | Mode 3 | Cases | Kind |
|---|---|---|---|---|---|---|
| 1 | S4 undecided on faceted or mixed results (absolute check): time cap 90 s (12), near-contact pairs (12), more than 2000 faces so not evaluated (6), sample cap (1) | 31 | | | **31** | certification |
| 2 | Coarse mesh: the target is below the mesh's chordal floor (12 not resolvable), or the floor is missed and accuracy fails against the facets while the CAD is exact (2 failed: `prim_cyl_cone` and `shaft` coarse, true error 1e-6 and 0.050 mm) | 14 | | | **14** | measurement |
| 3 | S4 undecided relative to the reference: hull or normal-cone tests unresolved near the reference's own contacts | | 3 | 9 | **12** | certification |
| 4 | S4 lost in the STEP round trip | | 2 | 6 | **8** | certification |
| 5 | Morph yields a defective shape: self-intersection with entity tolerances grown to 0.2 mm and Eq. 21 above target (`220`, `473`), invalid wires (`270`), open shell (`630`), tessellation failure (Mode 2 `bracket_000` torsion) | | 1 | 4 | **5** | geometry |
| 6 | Time limit: NASA `combustor` and `lpt_vane5`, coarse and medium (900 s); `simjeb_394` (165 764 nodes, product budget 600 s) | 4 | | 1 | **5** | runtime |
| 7 | Validation budget: S4 alone takes 475 s on `simjeb_466`, 377 s of it in adjacent pairs | | | 2 | **2** | runtime |
| 8 | STEP round trip changes face types or wires (`simjeb_446`, S5; counts equal) | | | 1 | **1** | export |

Notes on mechanism 4. The round trip loses its S4 decision in two ways:
- **Mode 3.** Re-import adds 2-13 edges to faces and vertices that are otherwise identical,
  within 1e-10 mm. The edge count then differs from the result's, so the check drops its
  reference-relative semantics and falls back to absolute (`validation/roundtrip.py`).
  - This happens in 12 of 25 round trips. It decides 5 inconclusive cases, and one failure:
    `simjeb_148`, where the absolute check flags a touching contact (margin 1.4e-7 mm) that the
    relative check before export had cleared, after excluding one reference contact.
- **Mode 2.** The aerofoils keep relative semantics, but the conditions for reusing the
  pre-export S4 result are not met. The S4 recomputed with the round-trip uncertainty added is
  undecided.

Warnings: Fusion `132527` fine and coarse are true local deviations (0.121 mm). ABC `1913` coarse
and NASA `hpt_vane2` coarse are within the target against the ground truth; their warnings come
from the coarse mesh (mechanism 2).

**Upstream of mechanism 1** is the faceted fallback. All 21 faceted results are rejected mixed
solids. The mixed solid fails because:
- it lies more than 0.2 mm from the mesh (7);
- its area does not match its faces' area (6);
- OCC raises a kernel error while it is built (3);
- it fails the solid checks or the round trip (2);
- a region wire cannot be built (1), sewing keeps the wrong face count (1), or the analytic
  solid is invalid (1).

In 12 of the 21, only one or two regions lack a surface fit.

## Prioritized technical roadmap

The order weighs cases affected against effort and risk. "At most" counts are upper bounds: a
decided check can as well find a real defect. Nothing below relaxes a check or the 0.10 mm
target.

1. **Round-trip S4 consistency** (mechanism 4: at most 8 cases, Modes 2 and 3; small, one
   module).
   - Map re-imported edges that the STEP reader split back onto their parent edges, so the
     reference-relative context still applies. Faces, vertices and their order already match to
     1e-10 mm.
   - Alternatively, split closed edges before export so that write and read are idempotent.
   - For Mode 2, find which condition blocks reusing the pre-export S4 result on the aerofoils.
   - The re-imported shape stays fully checked, with the same semantics as before export.
     `simjeb_148` must be re-examined: it fails legitimately if its touching contact is not
     the reference contact.
2. **Exact S4 for planar facets** (mechanism 1: at most 31 Mode 1 cases; medium).
   - Faceted and mixed results carry hundreds to tens of thousands of planar triangles. The
     sampled S4 is designed for curved faces.
   - Decide plane-plane pairs exactly: BVH broad phase plus exact triangle-triangle tests with
     robust orientation predicates, treating shared edges and vertices as adjacency. Keep
     sampling for curved pairs.
   - This removes the 90 s cap, the 2000-face skip and the sample cap for these results. It
     should also bring back the memory seen in the 13 faceted and mixed cases above.
3. **Fewer faceted fallbacks** (upstream of mechanism 1: 21 faceted results and 3 class
   regressions; medium to large).
   - Bisect the two mixed → faceted regressions (ABC `1349` coarse, `2238` fine) against
     `5c5e069`.
   - Fit the one or two unfitted regions in 12 cases with the section-based freeform fit (R5).
   - Make the mixed assembly local: replace only the failing region by facets rather than
     rejecting the whole mixed solid.
4. **Chordal floor of coarse meshes** (mechanism 2: 2 misclassified failures and 2 artefact
   warnings; small).
   - Estimate the floor from the fitted surfaces' curvature and the facet size (the sag of a
     chord) and report the target as not resolvable when the mesh cannot resolve it.
   - This reclassifies evidence the product cannot use; no case becomes a success through it.
5. **Relative S4 near reference contacts** (mechanism 3: at most 12 cases; research).
   - Decide the remaining undecided pairs with an exact kernel distance restricted to those
     pairs.
   - Refine samples locally (adaptive) rather than raising global caps.
6. **Morph robustness on large SimJEB parts** (mechanism 5: 5 cases; per-case diagnosis).
   - Address entity-tolerance growth to 0.2 mm (re-fit edge curves on morphed faces),
     invalid wires (`270`), the open shell (`630`) and the Mode 2 tessellation failure.
   - Every repaired shape is validated again.
7. **Runtime** (mechanisms 6 and 7: 7 cases; medium).
   - Profile the four NASA timeouts (stage checkpoints exist), Mode 3 scaling with node count
     (`394`), and the cost of the S4 adjacent-pair stage (`466`).
   - `630` finishes reconstruction 13 s inside its limit.
8. **Face representation through STEP** (mechanism 8: 1 case; small). Find which face of
   `simjeb_446` changes type or wire on re-import.

## Roadmap implementation (2026-12-21)

Work on the roadmap above, in its order, each item checked on the cases it affects. The
campaign tables above stay as measured; the effects below are from targeted reruns of the
affected cases, from a clean export of the changed code.

### Item 1: the STEP round trip keeps its S4 decision

- **Degenerate edges.** The relative check now reads the re-imported shape through an edge map
  (`RelativeS4.edge_map`). It is used when the STEP reader only added degenerate edges at
  surface poles and every other edge keeps its order, faces, flags and vertices.
  - The map is used everywhere the check reads the judged shape's edges: the hull band, the
    hull separation of a pair, the pair tolerance and the witness search.
  - Any other difference still falls back to the absolute check.
- **Similarity carry-over.** The exact S4 verdict of a similarity result (an injective map) is
  reused for its re-imported shape under the same identity conditions as a morph's:
  - surfaces within 1e-7 mm (exact bound);
  - no tolerance grown by more than 2.5e-4 mm;
  - a scale that keeps a clear-margin gap above that change.

  With degenerate edges added, the vertex tolerances and those of the added edges must not grow
  either.
- **Verified** on every case the round trip decided, rerun at 0.10 mm:

| Case | Before | Now |
|---|---|---|
| Mode 2 `aerofoil_000` combined, `aerofoil_002` local bump | inconclusive | **success** |
| Mode 2 `block_fillets_000` combined, `shaft_001` torsion, `disk_000` local bump (regression check) | success | success |
| Mode 3 `simjeb_9`, `166`, `479`, `515`, `290` | inconclusive | **success** |
| Mode 3 `simjeb_148` | failed (absolute check flagged a touching reference contact) | inconclusive (relative; hull pair cap) |
| Mode 3 `simjeb_576` (regression check) | success | success |

### Item 2: exact S4 for planar polygonal faces

- **New code.** `kernel.polyfaces` triangulates each planar face bounded by straight edges
  exactly. Its nodes are identified through the topology, never by coordinates.
  `validation.planar_si` decides each pair of triangles of two faces in closed form:
  - **no shared node:** the exact distance;
  - **a shared edge:** the fold angle;
  - **a shared vertex:** the angular gap between the two corner sectors.

  Shared-boundary bands are limited to the frozen rule's own near band. Every contact is
  verified on the B-Rep faces.
- **Mode 1's S4** (`solid_checks`, also the repair workspace's check) now:
  - decides polygonal pairs that way;
  - sends the other faces and pairs to the frozen rule after an exact box test;
  - no longer skips solids above 2000 faces; the limit now applies to non-planar faces.
- **Verified** by re-running S4 alone on every delivered Mode 1 result of the campaign
  (`result.brep`, the in-memory result; 104 cases):
  - all 73 previous passes stay clear;
  - of the 31 inconclusive, 23 are now clear (faceted 19 of 20, mixed 4 of 11);
  - nothing is newly flagged as intersecting;
  - S4 takes a median 1.5 s, at most 120 s (was 2.7 s, at most 157 s, for the whole
    validation stage);
  - `fe:simjeb:169` (50 000 faces, not evaluated before) is clear in 17 s.

  With the recorded accuracy and checks of each case, Mode 1's 108 cases would read success 67
  (was 55), inconclusive 8 (31) and not resolvable 23 (12). The 11 newly not resolvable are
  faceted results of coarse meshes, now decided by the mesh floor instead of S4.
- **The 8 still inconclusive:**
  - frozen-rule pairs on fitted faces (ABC `2062`, `2316`, Fusion `109857` fine);
  - near-contacts below the clear margin plus tolerances (ABC `2556` coarse, a mixed solid with
    0.015 mm sewing tolerances; ABC `2562` coarse, facets 0.36 um apart);
  - a sector gap whose band exceeds the cap (Fusion `133389` fine).

### Item 8: a face type the STEP exchange changes for the same surface

- **Cause.** SimJEB 446's face 157 is a torus whose minor radius exceeds the major one (2.546
  vs 2.532 mm). STEP writes it as a surface of revolution, so S5 failed on the face type
  although the geometry is identical.
- **Change.** The round trip now gives S5 the in-memory type for such a face only when the
  re-imported face lies within the round trip's 1e-6 mm limit both ways. That is checked with
  exact point-to-face distances at the tessellation nodes of each face, because the two
  parametrise the surface differently. The face is listed in the report
  (`representation_changed`). The S5 comparison against a reference (Modes 2 and 3) is
  unchanged.
- **Verified.** SimJEB 446 went from failed to success (face deviation 9e-9 mm).

### Items 3 and 4: findings, not yet changed

- **Item 3, the two mixed → faceted regressions, bisected at 0.10 mm with the current
  harness:**
  - ABC 1349 coarse is faceted already at `5c5e069`, so it is not a code regression.
  - ABC 2238 fine is mixed at `5c5e069` and faceted from `882099c` (R5, section-based fit of
    closed freeform regions) on. The section fit takes a region whose mixed-solid assembly then
    fails the area check.

  Item 3's broader goal, fewer faceted fallbacks, is taken up by the segmentation work of
  report 36.
- **Item 4, chordal floor:** a curvature-based classification of chordal excess was written
  and unit-tested but is not wired into Mode 1. It is kept out of the repository until it is.
  *Update:* done with another estimate, [report 38](38_accuracy_certification.md).

## Limitations

- **Wall times** compare only roughly with the previous runs: the machine load differed
  (Method). The reconstruction/validation split is new for Mode 1, and Mode 2 has no previous
  split.
- **Sampled distances.** Distances are sampled except Mode 3's Eq. (21), which uses every node.
  Shares above the target are shares of samples (Modes 1 and 2) or of nodes (Mode 3).
- **Previous results.** Modes 2 and 3 compare against the 0.10 mm rows of the release manifest,
  which records status, Eq. 21, S4, the round trip and runtimes per case, but neither memory
  nor P95/P99.
- **Undecided checks** are reported as undecided; nothing here claims that an inconclusive
  result is free of defects.

## Method

**Code.** The product code of `2ad8e40` (Development after reports 33 and 34), run from a clean
`git archive` export. The harness commits `2ad8e40` and `1002504` add measurements and a job
budget to the runners; `src/` is identical in both. The campaign ran on 2026-12-20/21 and took
2 h 21 min.

**Cases and settings.** The datasets and runners of the previous campaigns, unchanged:

| Mode | Cases | Runner | Per-case limit | Workers | Previous result |
|---|---|---|---|---|---|
| 1 | 108 compared (redesign set: synthetic, ABC, Fusion 360, NASA); the manifest's 6 SimJEB mesh cases also ran | `run_redesign_bench.py --job mode1`, tier `coarse` | 900 s, process tree killed | 2 | `m10_mode1.jsonl`, `5c5e069`, 2026-12-18 |
| 2 | 53 (synthetic dev/val, exact deformation fields) | `run_mode2_p6.py --split devval --tier coarse` | 600 s | 2 | `p5_p6_release_1_4.json`, `72b9a37`/`dc3cc0d`, 2026-12-19 |
| 3 | 32 (SimJEB, 27 dev + 5 val) | `run_mode3_p5.py --part final_{dev,val} --all-cases --tier coarse` | 600 s product + 600 s validation | 2 | same manifest |

**Parallelism.**
- At most four case processes ran at once on 6 physical cores: Mode 3 then Mode 2 on one chain,
  Mode 1 on the other.
- The previous Mode 1 run had twelve at once (the 0.10 and 0.05 mm runs in parallel) and Mode 3
  two, so wall times compare only roughly; the case limits are the same.
- No process outlived the campaign.

**Each case ran once.** The runners skip a recorded case; no successful case was repeated. One
harness error, `fe:simjeb:21`, was not rerun because it is deterministic (dataset).

**What each row records** (new in this campaign in italics):

- Status: success, success with warnings (a local deviation: above the target at no more than
  5 % of the judged points, report 29's acceptance policy), inconclusive,
  not resolvable (the target is below the mesh's floor), failed; a case killed at its limit
  counts as failed and is listed as a timeout.
- Mode 1 result class from the product: genuine CAD (every face fitted), mixed (fitted faces and
  faceted patches) or faceted fallback.
- Checks: S1 validity, S2-S5, S6 entity tolerances (Modes 2/3), S4 self-intersection, the STEP
  round trip (export, re-import, the checks again).
- Deviations, maximum, RMS, P95, P99 and the share of points above 0.10 mm:
  - Mode 1: true error, two-sided between the result and the ground-truth CAD (area samples
    every 0.5 mm, at most 30 000 per side; *P95, P99 and share new*); *mesh vertices to the
    result* (at most 30 000); the product's own two-sided measure against the mesh (max).
  - Mode 2: true shape error, the exact deformed reference surface (area samples, at most
    20 000) to the result (*RMS, P95 and share new*).
  - Mode 3: Gaun Eq. (21) at every FE node, exact (max, and *the exact share of nodes above the
    target*); the independent distance of 3 000 evenly sampled nodes X + U to the result (max
    and RMS, *P95, P99 and share new*).
- Runtimes: reconstruction and validation separately (*Mode 1 new*, from the report's stages:
  validation = S1-S5, export with the round trip, deviation), and the product's wall time.
- Peak memory: the product's peak working set (*Mode 1 new*; Mode 1 also the case process).

## Appendix: per-case comparison

`release_r35.json` holds every case against its previous result. The tables below cover:
- every Mode 3 case;
- every Mode 1 case whose status, class or true error changed, and every failure (the other 85
  Mode 1 cases kept their status, class and true error within 1 µm);
- every Mode 2 case that is not a success.

### Mode 3, every case

| Case | Status (prev → now) | Deciding | Eq. 21 max mm (prev → now) | Share > 0.10 | Indep. P99 mm | S4 | Round trip | Recon. s (prev → now) | Valid. s (prev → now) | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| simjeb_205__ver | success | none | 0.046 → 0.044 | 0.00 % | 0.037 | pass | pass | 44 → 41 | 27 → 25 | 1174 |
| simjeb_22__ver | success | none | 0.035 → 0.035 | 0.00 % | 0.021 | pass | pass | 178 → 188 | 93 → 112 | 790 |
| simjeb_9__ver | inconclusive | round trip (inconclusive) | 0.054 → 0.058 | 0.00 % | 0.014 | pass | inconclusive | 124 → 109 | 322 → 299 | 1795 |
| simjeb_55__ver | inconclusive | S4 | 0.182 → 0.044 | 0.00 % | 0.027 | inconclusive | inconclusive | 91 → 101 | 126 → 132 | 788 |
| simjeb_148__ver | failed | round trip (fail) | 0.058 → 0.050 | 0.00 % | 0.025 | pass | fail | 163 → 172 | 292 → 306 | 1765 |
| simjeb_166__ver | inconclusive | round trip (inconclusive) | 0.059 → 0.045 | 0.00 % | 0.033 | pass | inconclusive | 141 → 161 | 205 → 202 | 1055 |
| simjeb_169__ver | success | none | 0.050 → 0.047 | 0.00 % | 0.037 | pass | pass | 73 → 78 | 157 → 174 | 784 |
| simjeb_192__ver | success | none | 0.043 → 0.043 | 0.00 % | 0.021 | pass | pass | 136 → 160 | 93 → 104 | 768 |
| simjeb_248__ver | inconclusive | S4 | 0.044 → 0.036 | 0.00 % | 0.026 | inconclusive | inconclusive | 19 → 21 | 89 → 107 | 1075 |
| simjeb_268__ver | failed → inconclusive | S4 | 0.629 → 0.629 | 0.11 % | 0.040 | inconclusive | inconclusive | 431 → 328 | 91 → 137 | 2490 |
| simjeb_220__ver | failed | S4 | 0.854 → 0.198 | 0.22 % | 0.053 | fail | - | 349 → 476 | 213 → 221 | 1241 |
| simjeb_270__ver | failed | S1 | 0.451 → 0.044 | 0.00 % | 0.021 | inconclusive | - | 403 → 316 | 170 → 181 | 735 |
| simjeb_275__ver | inconclusive | S4 | 0.124 → 0.046 | 0.00 % | 0.031 | inconclusive | inconclusive | 238 → 226 | 419 → 422 | 1650 |
| simjeb_337__ver | success | none | 0.031 → 0.031 | 0.00 % | 0.018 | pass | pass | 148 → 180 | 149 → 172 | 778 |
| simjeb_345__ver | inconclusive | S4 | 0.043 → 0.042 | 0.00 % | 0.025 | inconclusive | inconclusive | 133 → 161 | 163 → 275 | 693 |
| simjeb_348__ver | success | none | 0.046 → 0.035 | 0.00 % | 0.016 | pass | pass | 399 → 373 | 66 → 75 | 3430 |
| simjeb_417__ver | inconclusive | S4 | 0.048 → 0.041 | 0.00 % | 0.026 | inconclusive | inconclusive | 64 → 73 | 165 → 170 | 874 |
| simjeb_394__ver | failed | timeout | - → - | - | - | - | - | - → - | - → - | 1764 |
| simjeb_446__ver | failed | round trip (fail) | 0.099 → 0.086 | 0.00 % | 0.064 | pass | fail | 163 → 292 | 61 → 68 | 631 |
| simjeb_459__ver | inconclusive | S4 | 0.116 → 0.091 | 0.00 % | 0.057 | inconclusive | inconclusive | 59 → 73 | 127 → 128 | 759 |
| simjeb_473__ver | failed | S4 | 0.160 → 0.160 | 0.77 % | 0.086 | fail | - | 146 → 134 | 125 → 147 | 1520 |
| simjeb_466__ver | inconclusive | validation_budget | 0.021 → 0.022 | 0.00 % | 0.011 | inconclusive | not_evaluated | 159 → 152 | 499 → 590 | 965 |
| simjeb_479__ver | inconclusive | round trip (inconclusive) | 0.072 → 0.054 | 0.00 % | 0.034 | pass | inconclusive | 144 → 123 | 220 → 203 | 1110 |
| simjeb_515__ver | inconclusive | round trip (inconclusive) | 0.127 → 0.038 | 0.00 % | 0.026 | pass | inconclusive | 138 → 155 | 257 → 239 | 1169 |
| simjeb_576__ver | failed → success | none | 0.084 → 0.043 | 0.00 % | 0.033 | pass | pass | 53 → 73 | 26 → 180 | 879 |
| simjeb_560__ver | inconclusive | validation_budget | 0.038 → 0.038 | 0.00 % | 0.020 | pass | not_evaluated | 227 → 261 | 96 → 109 | 1196 |
| simjeb_630__ver | failed | S2 | - → 0.025 | 0.00 % | 0.017 | inconclusive | - | - → 587 | - → 139 | 3629 |
| simjeb_121__ver | warning → success | none | 0.103 → 0.064 | 0.00 % | 0.038 | pass | pass | 27 → 29 | 45 → 47 | 473 |
| simjeb_280__hor | success | none | 0.046 → 0.045 | 0.00 % | 0.028 | pass | pass | 54 → 67 | 53 → 62 | 411 |
| simjeb_183__ver | inconclusive | S4 | 0.073 → 0.038 | 0.00 % | 0.023 | inconclusive | inconclusive | 87 → 99 | 255 → 309 | 869 |
| simjeb_290__ver | inconclusive | round trip (inconclusive) | 0.024 → 0.024 | 0.00 % | 0.016 | pass | inconclusive | 100 → 117 | 217 → 237 | 1340 |
| simjeb_518__ver | inconclusive | S4 | 0.370 → 0.085 | 0.00 % | 0.040 | inconclusive | inconclusive | 75 → 82 | 166 → 164 | 768 |

### Mode 1, cases whose status, class or true error changed, and every failure

| Case | Status (prev → now) | Class (prev → now) | Deciding (prev → now) | True max mm (prev → now) | Wall s (prev → now) |
|---|---|---|---|---|---|
| synth:aerofoil:0:coarse | failed → inconclusive | no_result → faceted | tessellation failed → S4_inconclusive | - → 0.478 | 82 → 136 |
| synth:aerofoil:0:noisy | failed → success | genuine_cad | accuracy → none | 0.072 → 0.070 | 94 → 34 |
| synth:bracket:0:coarse | failed → inconclusive | genuine_cad → faceted | accuracy → S4_inconclusive | 0.441 → 0.452 | 94 → 57 |
| synth:bracket:0:noisy | success | genuine_cad | none | 0.033 → 0.037 | 63 → 26 |
| synth:prim_cyl_cone:0:coarse | failed | genuine_cad | accuracy | 0.000 → 0.000 | 19 → 7 |
| synth:prim_sph_torus:0:coarse | failed → inconclusive | no_result → faceted | timeout → S4_inconclusive | - → 0.369 | - → 56 |
| synth:shaft:0:coarse | failed | genuine_cad | accuracy | 0.050 → 0.050 | 32 → 8 |
| step:abc:00001349_27327ddba7f64417ae1e69a3_000:coarse | inconclusive | mixed → faceted | S4_inconclusive | 0.072 → 0.100 | 181 → 118 |
| step:abc:00001913_9912faaee57b4176b1deb5d4_001:coarse | failed → warning | no_result → genuine_cad | timeout → accuracy | - → 0.000 | - → 16 |
| step:abc:00002238_9ce8f1afca4445c29d30e426_000:fine | inconclusive | mixed → faceted | S4_inconclusive | 0.033 → 0.033 | 235 → 137 |
| step:abc:00002286_72d1dd9f30ff49aeb51e1cd1_000:coarse | inconclusive → success | genuine_cad | S4_inconclusive → none | 0.000 → 0.000 | 243 → 96 |
| step:abc:00002562_fd4ab4d709a149d5a0158eb5_001:fine | failed → inconclusive | no_result → faceted | timeout → S4_inconclusive | - → 0.028 | - → 155 |
| step:fusion:116576_30739502_0:fine | success | mixed → genuine_cad | none | 0.056 → 0.056 | 557 → 91 |
| step:fusion:132527_404df1cf_0:fine | failed → warning | genuine_cad | accuracy | 0.121 → 0.121 | 115 → 28 |
| step:fusion:132527_404df1cf_0:coarse | failed → warning | genuine_cad | accuracy | 0.121 → 0.121 | 109 → 28 |
| nasa:combustor:coarse | failed | no_result | timeout | - → - | - → - |
| nasa:combustor:medium | failed | no_result | timeout | - → - | - → - |
| nasa:hpt_vane1:coarse | success | genuine_cad | none | 0.085 → 0.068 | 124 → 70 |
| nasa:hpt_vane1:medium | failed → success | no_result → genuine_cad | timeout → none | - → 0.029 | - → 89 |
| nasa:hpt_vane2:coarse | failed → warning | no_result → genuine_cad | timeout → accuracy | - → 0.079 | - → 122 |
| nasa:hpt_vane2:medium | failed → success | no_result → genuine_cad | timeout → none | - → 0.024 | - → 210 |
| nasa:lpt_vane5:coarse | failed | no_result | timeout | - → - | - → - |
| nasa:lpt_vane5:medium | failed | no_result | timeout | - → - | - → - |

### Mode 1, SimJEB mesh cases in the manifest (not in the previous 108)

| Case | Status | Class | Deciding | True max mm | Wall s |
|---|---|---|---|---|---|
| fe:simjeb:148 | failed | no_result | timeout | - | - |
| fe:simjeb:166 | failed | no_result | timeout | - | - |
| fe:simjeb:169 | inconclusive | faceted | S4_inconclusive | 0.144 | 443 |
| fe:simjeb:192 | failed | no_result | timeout | - | - |
| fe:simjeb:205 | failed | no_result | timeout | - | - |
| fe:simjeb:21 | failed | no_result | harness_error | - | - |

### Mode 2, every case that is not a success

| Case | Status (prev → now) | Deciding | True max mm (prev → now) | True P99 mm | Wall s (prev → now) |
|---|---|---|---|---|---|
| aerofoil_000_s811637165__combined_0.1 | inconclusive | round trip S4 | 0.039 → 0.039 | 0.031 | 49 → 49 |
| aerofoil_000_s811637165__bending_0.1 | inconclusive | S4_inconclusive | 0.029 → 0.029 | 0.021 | 117 → 122 |
| aerofoil_002_s1958856511__local_bump_0.1 | inconclusive | round trip S4 | 0.005 → 0.005 | 0.004 | 46 → 48 |
| aerofoil_002_s1958856511__bending_0.1 | inconclusive | S4_inconclusive | 0.039 → 0.039 | 0.005 | 112 → 127 |
| bracket_000_s1665945485__torsion_0.1 | failed | tessellation failed | - → - | - | 16 → 18 |
| bracket_001_s882844033__bending_0.1 | inconclusive | S4_inconclusive | 0.084 → 0.084 | 0.076 | 29 → 35 |
