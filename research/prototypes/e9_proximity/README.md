# E9: closest-point queries, trimesh+rtree vs cKDTree centroid candidates

Question: is `trimesh.proximity.closest_point` (rtree) adequate for the metrics on
needle-heavy CAD tessellations, or does a SciPy `cKDTree` candidate search do better?

Run: `python research/prototypes/e9_proximity/run_e9.py [--quick]` (about 4 min).
Results: `benchmarks/manifests/e9_proximity_results.json`.

## Methods
- **trimesh_rtree**: `trimesh.proximity.closest_point` (exact, rtree on triangle boxes).
- **kdtree_centroid**: KD-tree on triangle centroids. Per point: nearest centroid gives
  an upper bound `d_ub` (exact distance to that triangle); all triangles with centroid
  within `d_ub + r_max` are candidates; exact point-triangle distance
  (`trimesh.triangles.closest_point`) to every candidate; minimum. `r_max` is the largest
  centroid-to-vertex distance (guarantees the true closest triangle is a candidate).
  The circumradius is not a valid bound (right triangle (0,0),(1,0),(0,1): circumradius
  0.707, farthest vertex 0.745 from the centroid), so it was not used.
- **reference**: brute force over all triangles on a random subset (200 of 5000 queries).

Meshes: regular (icosphere 20480 triangles, height field 44402 triangles) and CAD
tessellations from `occ_utils.tessellate`: cylinder R=2 L=200 and a 200x20x20 bar with
R=2 fillets on the long edges, each at three deflections (coarse, fine, very fine).
Query sets: uniform in the bounding box +10 % diagonal, and near-surface (surface
samples + Gaussian noise of 1 % of the diagonal), 5000 points each.

## Results (validated numbers from the JSON)
| mesh | triangles | max aspect | trimesh s | kd s | trimesh Python peak MB* | kd peak MB* |
|---|---|---|---|---|---|---|
| icosphere (uniform queries) | 20480 | 1.5 | 3.5 | 0.9 | 193 | 33 |
| height field (uniform) | 44402 | 2.0 | 3.8 | 0.5 | 255 | 36 |
| cylinder, coarse | 100 | 415 | 0.38 | 0.31 | 26 | 30 |
| cylinder, fine | 500 | 2006 | 1.4 | 1.7 | 125 | 152 |
| cylinder, very fine | 5024 | 20006 | 13.4 | 21.4 | 1248 | 188 |
| filleted bar, very fine | 5052 | 20054 | 9.3 | 18.4 | 1015 | 189 |

*tracemalloc peak on the first 1000 queries of the same set. Aspect = longest edge
squared / (2 area) (longest edge over the altitude on it). Times are wall clock of
tree build + 5000 queries.

Findings
- **Accuracy**: both methods agree with brute force to <= 1.3e-9 mm (rtree) and 0.0
  (kd-tree) on all 16 mesh/query cases; the largest difference between the two methods
  is 5.5e-8 mm. Both are exact; the choice is about cost only.
- **Regular meshes**: the kd-tree is 3-7x faster than trimesh and uses about 6-7x less
  Python memory.
- **Needle meshes**: the advantage reverses. The kd-tree needs `r_max` (100 mm for the
  200 mm cylinder) so nearly every triangle is a candidate: 1.2-2x slower than trimesh at
  5000 triangles. trimesh is also slow there (13 s for 5000 queries on 5024 triangles,
  about 2.7 ms per query, versus 0.7 ms on the regular 20480-triangle sphere, uniform queries) and its
  Python peak is 1.0-1.3 GB for 1000 queries, 6-7x the kd-tree. Working-set growth in the
  JSON shows the same (5-6 GB for trimesh at 5000 queries, 0.2 GB for the kd-tree).
- Consequence: for needle-heavy CAD tessellations neither is a good default at scale;
  prefer point-to-B-Rep distances (exact, `distance_to_brep`) or a mesh of moderate
  aspect ratio (re-mesh with an edge-length limit) for large query sets. A
  per-triangle-radius search (BVH over triangle boxes, as trimesh does) is the right
  structure; its memory cost is the issue, not its correctness.

## Caveats
- The machine was heavily loaded by parallel jobs during the run; absolute times are
  inflated and noisy (a quick run of the same meshes was 3-10x faster), ratios are the
  usable part. Single run, no repetitions.
- Peak Python memory comes from tracemalloc on a 1000-query subset; tracemalloc itself
  was found to slow `query_ball_point`-style code by an order of magnitude and was
  therefore not used for the timing runs.
- Only a cylinder and a filleted bar were tested; meshes with many small needle
  triangles spread over a large part were not.
