# P24 — On the grid-based shape optimization of structures with internal flow and the feedback of shape changes into a CAD model

| Field | Value |
|---|---|
| Citation key | Baumgartner2020 |
| Authors | Daniel Baumgärtner |
| Title | On the grid-based shape optimization of structures with internal flow and the feedback of shape changes into a CAD model |
| Venue | Doctoral dissertation, Technische Universität München, Ingenieurfakultät Bau Geo Umwelt, Lehrstuhl für Statik (Schriftenreihe des Lehrstuhls für Statik, Band 46; ISBN 978-3-943683-63-9); submitted 15.06.2020, accepted 26.11.2020 |
| Year | 2020 |
| DOI | None printed on the title pages; DOI not confirmed |
| Local file | `references/Papers2/11. Daniel Baumgärtner (2020).pdf` (local only, not in Git) |
| Version read | Printed TUM dissertation, 254 PDF pages; scratch copy `P24_Baumgartner2020.pdf` |
| Page mapping | Arabic printed page = PDF page − 16 (PDF 17 = printed 1). Chapter 4 = printed 111–206 = PDF 127–222; Chapter 5 = printed 207–212 = PDF 223–228; Appendix A.2 = printed 214–220 = PDF 230–236. Page numbers below are printed pages. |
| Pages read | Read in full: abstract and Zusammenfassung (front matter), table of contents, Chapter 1 (printed 1–10), Chapter 4 B-Rep morphing (printed 111–206), Chapter 5 Conclusions (printed 207–212), Appendix A.2 racing car (printed 214–220). Equations (4.29), (4.41), (4.45), (4.48)–(4.49), (4.55), (4.58)–(4.62) and Tables 4.1, 4.3, 4.7 were checked on rendered pages. All figures in the chapters read in full (Fig. 1.x none; Fig. 4.1-4.47, A.1-A.5) were rendered at 75 dpi and inspected (see "Figure inspection" after Sec. 8). Scanned only: Chapter 2 (printed 11–34, chapter opening only), Chapter 3 (printed 35–110: chapter opening, 3.1 start, 3.3 start, 3.4.7 concluding remarks, 3.6 software framework, 3.8.1 start, closing summary of 3.8.2), Appendix A.1 (von Mises derivative, printed 213), Bibliography (printed 221–238, only entries [60], [61], [70], [93], [97], [100] and [86] looked up). Whole-text keyword search (Kratos, analytic, cylinder, rigid, Gaun, Louhichi, material coordinate, licence) covered all 254 pages. |
| Review status | Partially reviewed. Chapters 2–3 (Vertex Morphing, coupled adjoint sensitivity analysis for fluid–structure optimisation, valve-housing optimisation) were not read in full because they concern grid-based shape optimisation with internal flow, which is not part of the ReShape pipeline. Everything on the feedback of shape changes into CAD (Chapter 4, 1, 5, A.2) was read in full. |

Reading note: text layer via `pdftotext -layout` for the pages above; the text layer loses Greek symbols and equation structure, so every equation quoted here was taken from a rendered page image or, where only the text layer was used, is described in words (marked). Statements about Gaun et al. 2014 and Louhichi et al. 2015 are the thesis's description of them; those papers were not read.

## 1. Problem addressed

Vertex Morphing shape optimisation returns a discrete free-form surface (a mesh with a displacement field). Design processes need a NURBS-based CAD model (Ch. 1, p5). The thesis deforms the existing NURBS B-Rep of the initial design so that it matches the displacement field of the mesh ("B-Rep morphing", Ch. 1 p8, Sec. 4.1 p111–113). It handles multi-patch, trimmed B-Reps and tries to keep continuity between patches. The thesis states that the method "is applicable in all cases where a CAD model must be adapted to a simulated deformation" (abstract, p.iv; Ch. 5 p211: no optimisation-specific assumption).

## 2. Proposed methodology

Inputs assumed (Sec. 4.1, p111–112): (1) an unstructured surface mesh of finite elements; (2) a displacement field on it; (3) an initial B-Rep of NURBS faces. The initial CAD "matches the given finite element mesh or can be sufficiently aligned otherwise" (p112); no alignment tolerance is given.

Pipeline: (a) semi-automatic refinement of the CAD (degree elevation to p = q = 3, then uniform knot insertion up to a user-set maximum element size h_max, Sec. 4.8); (b) least-squares mapping of the displacement field onto the control-point displacements (Sec. 4.4); (c) regularisation (β: control-point displacement; α: control-point-to-surface distance; Sec. 4.5); (d) penalty constraints at B-Rep edges: displacement and rotation coupling, fixation of displacement and normal (Sec. 4.6); (e) optional shell-based (Kirchhoff–Love) smoothing (Sec. 4.7). All terms are added as quadratic penalties with no Lagrange multipliers (Sec. 4.6.1, p152).

Chapters 2–3 (scanned): Vertex Morphing (filter-based regularisation of mesh node coordinates; Ch. 1 p2), extended to volume meshes and several meshes; coupled discrete adjoint sensitivity for one-way fluid–structure interaction; valve-housing optimisation with about 16 % pressure-loss reduction under a stress constraint (Ch. 5 p209).

How analytic faces are handled: the method assumes every face is "a defined area on a rectangular NURBS patch" (Sec. 4.2.2, p116). No analytic surface type (plane, cylinder) is mentioned anywhere in Chapter 4; a whole-text search for "analytic" finds only derivative computations. So the thesis neither keeps analytic faces analytic nor discusses converting them; it simply works on NURBS. Chamfers, holes and cutouts of the car door "are well preserved" (Sec. 4.9.3, p203) but it is not stated how they are represented.

How the (u,v) of the FE data is obtained (Sec. 4.4.1–4.4.3, p127–132): it is not obtained for the nodes. Gauss points are generated on the initial CAD surface in its parameter space (ξ,η), each is projected orthogonally onto the initial mesh (tree search; planar elements, local approximation plane for non-planar ones; closest point inside the element if the projection falls outside), and the nodal displacement is interpolated with the element shape functions (Algorithm 4.1, "nearest element interpolation", from the Kratos implementation). The assignment "is only done once in the initial configuration" (p130). This is a Total Lagrange mortar-type mapping: integration is always over the initial surface S^(0).

## 3. Mathematical foundation

| Symbol | Meaning |
|---|---|
| P_i, ΔP_i | control points, their displacements (unknowns); weights are not unknowns |
| R_ij(ξ,η) | NURBS basis functions, Eq. (4.3) |
| ΔS = Σ R_ij ΔP_ij | displacement of the NURBS surface, Eq. (4.8) |
| ΔQ = Σ N_i ΔQ_i | mesh displacement, Eq. (4.28) (bi)linear shape functions by default |
| ∂S | B-Rep edge; superscripts M, S = master, slave |
| T1,T2,T3 | local frame along an edge; T3 = g1×g2/‖g1×g2‖ surface normal, Eq. (4.9)–(4.11) |
| α, β, γ | penalty factors of the three regularisations (point-to-surface, control-point displacement, shell stiffness) |
| p_disp, p_rot, p_fix,disp, p_fix,norm | penalty factors of the edge constraints |

- Mapping problem, Eq. (4.29): min over ΔP of Π(ΔP) = ½ ∫_{S^(0)} [ΔS − ΔQ]·[ΔS − ΔQ] dS^(0).
- Newton step, Eq. (4.31)–(4.32): ΔP_{n+1} = ΔP_n + (δΔP)_{n+1}, with A δΔP = b; b_r = −∂_r Π, A_rs = ∂²_rs Π. For the plain mapping: b_r = ∫ ∂_r(ΔS)·[ΔS − ΔQ] dS^(0) with the sign convention of Eq. (4.37)–(4.38), and A_rs = ∫ ∂_r(ΔS)·∂_s(ΔS) dS^(0). Element contributions by Gauss quadrature (Eq. 4.39–4.40) with p + 1 Gauss points per direction per knot span (Eq. 4.21). Trimmed elements: boundary polygonalisation, clipping, triangle/quad tessellation of the visible part, Gauss points on each piece (Sec. 4.3.1, after Oberbichler).
- Compromise function, Eq. (4.41): Π = Π_M + Π_α + Π_β = Π_M + α C_α + β C_β. β term (Eq. 4.42): Tikhonov penalty on control-point displacement, C_β = ½ Σ ΔP_i·ΔP_i (adds β to the diagonal of A, Eq. 4.44). α term, Eq. (4.45): Π_α = (α/2) Σ_i [P_i − S_i(ξ*,η*)]·[P_i − S_i(ξ*,η*)], with (ξ*,η*) the Greville abscissa of control point i (P and S are the current, deformed quantities; verified on the rendered page).
- Scaling, Eq. (4.48)–(4.49): Π_α = α ‖∂²Π_M/∂ΔP²‖_∞ ‖∂²C_α/∂ΔP²‖_∞^{-1} C_α, likewise for β (infinity norms of the matrices; so α, β = 1 means comparable matrix magnitudes). Surface and edge constraints are scaled the same way (Eq. 4.53–4.54); shell term Eq. (4.72).
- Displacement coupling, Eq. (4.55): Π_disp = (p_disp/2) ∫_{∂S^(0)} [ΔS^M − ΔS^S]·[ΔS^M − ΔS^S] d∂S^(0). Linear in ΔP (Eq. 4.56–4.57).
- Rotation coupling, Eq. (4.58)–(4.60): ω_T2 = arcsin(ω·T2); ω = T3 × (t3 − T3) (current normal t3, reference T3); Π_rot = (p_rot/2) ∫ [ω^M_T2 − ω^S_T2]·[ω^M_T2 − ω^S_T2] d∂S^(0), common tangent T2 = T2^M. Nonlinear; first and second derivatives by hyper-dual algorithmic differentiation (HyperJet, Sec. 4.6.1, p155; Eq. 4.61–4.62). arcsin means rotations must stay below 90° (p159). Rotation coupling keeps G1 transitions G1 and keeps kinks as kinks, so rectangular edges stay rectangular (p159).
- Fixation constraints, Eq. (4.63)–(4.64): penalise ΔS − ΔS_target on an edge or area, and (t1·t̂3)² + (t2·t̂3)² to hold a target normal t̂3.
- Shell smoothing, Eq. (4.69)–(4.74): Π = Π_M + α C_α + β C_β + γ W_in, W_in = ∫ [n:ε + m:κ] dS^(0), geometrically linear Kirchhoff–Love isogeometric shell, t = 1, ν = 0, E = 1.

Reviewer derivation (numerically checked, scratch script `nurbs_aff.py`): a rational quadratic cylinder patch (R = 2, length 5) with weights fixed and control points mapped by an affine map reproduces the mapped surface exactly: translation error 2.7e-15, rotation 4.4e-16, radial scaling ×1.3 (radius 2.0 → 2.6) 8.9e-16; the surface radius after scaling was 2.6 ± 1e-15. This is the textbook affine invariance of NURBS; it shows that a rigid motion, uniform expansion or cylinder radius change is exactly representable by ΔP alone, so Eq. (4.29) can reach zero residual for such fields when no penalty acts.

## 4. Inputs and outputs

Inputs: surface mesh with nodal displacements; initial trimmed NURBS B-Rep (faces, trimming curves in parameter space, edge coupling information); penalty factors (α, β, γ, p_disp, p_rot, p_fix); h_max and target degree for refinement; list of fixed or free edges. Output: control-point displacements, i.e. a deformed refined NURBS B-Rep. The mesh may be much larger than the CAD region ("we do not need to cut the car door's finite element mesh to only the optimized area", Sec. 4.9.2, p186–188).

## 5. Algorithm steps

1. Refine the CAD: degree elevation (p = q = 3), then knot insertion until each non-zero knot span has width ≤ h_max at its centre (Sec. 4.8, p175). For Vertex Morphing updates the suggested h_max is r ≤ h_max ≤ 2r with r the filter radius (p176–177).
2. Generate Gauss points on all faces (untrimmed, trimmed) and on all edges. For a coupled edge, a master curve is chosen and slave knot intersections are projected to it so that clipping points are common (Fig. 4.6, p126).
3. Assign ΔQ to every surface Gauss point by nearest-element interpolation (Algorithm 4.1).
4. Assemble A and b from mapping elements, β and α point elements, coupling, fixation and (optionally) shell elements; derivative contributions of the nonlinear terms by hyper-dual numbers.
5. Solve by Newton–Raphson; one iteration when everything is linear, two or three with rotation coupling.
6. Choose factors by a parameter study from the recommended start values (Sec. 4.5–4.7).

Recommended values (all after the scaling of Eq. 4.48–4.54): β first guess 1e-9 to 1e-5 (p143); α first try ≤ 1, say 1e-2, only above 1 for general smoothing (p149); p_disp, p_rot initial guess 1e3 (p154); shell γ initial 1e2 (p169). Used in the examples (Sec. 8 table notes): β from 1e-10 to 1e-6, α from 1e-6 to 5, p_disp 1e3 to 1e4, p_rot 1e2 to 1e4, γ = 50 (test case 2) and 500 (bead part).

## 6. Computational complexity

No complexity analysis. Problem sizes (Sec. 4.4.4, 4.9): test case 1 has 3468 control points, 1876 relevant, 5628 unknowns, mesh 28257 nodes / 54064 triangles; channel after refinement 5264 control points, 15792 unknowns, 7532 elements (Table 4.6); car door 37425 control points, 112275 unknowns, 45507 elements (Table 4.14). A direct factorisation is used. Trimmed elements accumulate many Gauss points near trimming curves, "unnecessarily high computational costs" (p134–135). No timings are given.

## 7. Accuracy and robustness (as reported)

- Mapping error: test case 1 (plate of diameter 180 units, displacement up to 40 units; 12 trimmed patches, p = q = 3...5): max ‖ΔS_i − ΔQ_i‖ = 2.32e-1 units, mean 3.47e-2 units (Table 4.1, p134; 0.13 % and 0.019 % of the diameter, reviewer arithmetic).
- Gaps and kinks without coupling constraints: positional deviation larger than 0.1 units versus a drawing tolerance of 0.001 units; rotational deviation up to almost 3° (Sec. 4.6.2, p159–160, Fig. 4.21). With displacement coupling alone, rotation deviations remain and are even amplified. With displacement and rotation coupling (p_disp = p_rot = 1e3), after three Newton iterations the plotted positional deviation axis is ±5e-4 units and the text states rotational deviation "not more than 0.01°" (Fig. 4.22, p161); rotation coupling "is already effective in the first solution iteration".
- Test cases 2 and 3 (Table 4.3, p172; initial diameter 180): max mapping error 1.02 (case 2) and 0.30 (case 3) units; mean 8.04e-2 and 4.68e-2; max positional coupling gap 1.68e-2 and 7.80e-3 units; max rotation difference 1.75e-2° and 1.10e-2°; mean gap 6.2e-5 and 1.37e-4 units; mean rotation 3.16e-3° and 2.40e-3°.
- Channel (Table 4.7, p182; channel diameter 2e-2 units): with constraints max mapping error 1.23e-5 (mean 1.86e-6); max coupling gap 4.58e-6 (mean 3.75e-8); max coupling rotation 1.14e-2° (mean 6.95e-4°); fixed-boundary displacement max 4.83e-10, fixed normal deviation 2.16e-5°. Without constraints: gap 3.34e-5, coupling rotation 1.57° (mean 0.25°), fixed boundary 5.39e-6 and 0.16°. The max mapping error is "three orders below the channel's initial diameter" (p182). The reflection pattern shows "G1 at least" (p181).
- Conditioning (Table 4.2, p141): cond(A) > 1e26 at β = 0, 1e9 at β = 1e-9, 1e6 at 1e-6, 1e5 at 1e-5, 1e4 at 1e-4, 9.3 at β = 1e-1; max |ΔP| 2e5 at β = 0, 622.74 at 1e-9, 62.19 at 1e-6, 54.09 at 1e-5, 52.77 at 1e-4, 29.19 at 1e-1. Large β "damps" the result (p142).
- Wrinkles: a coarse mesh with an over-refined CAD makes the mesh visible (test case 2, Fig. 4.13); trimmed boundaries produce flying control points (β = 0) and wrinkles (Fig. 4.15). Cured by α or shell smoothing at the cost of accuracy: "smoothing always leads to a less accurate map, especially in regions with big curvature changes" (p194).
- Car door: "excellent agreement" (qualitative); wrinkles at a few spots from too high a coupling penalty; the authors repaired one by hand (Fig. 4.47, p202–203). No numerical table for the car door.
- Gaps already present in the input CAD stay gaps; overlapping faces stay overlapping but follow the displacement (p204–205).

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Test case 1 (Sec. 4.4.4) | flat plate with holes, 12 trimmed patches, deformation to 40 units | basic mapping, gaps and kinks arise | max error 0.232, mean 0.0347 units (Table 4.1); gaps > 0.1 units, kinks ~3° |
| β sweep (Table 4.2, Fig. 4.14) | same | conditioning and damping | see Sec. 7 |
| Test cases 2, 3 (Sec. 4.5.2, 4.7) | coarse mesh + over-refined CAD; local refinement | wrinkling and cures | Table 4.3 |
| Fixation (Fig. 4.24) | test case 1, β high | fixed displacement and normal at inner ring | satisfied (qualitative) |
| Refinement (Fig. 4.29) | coarse 3×3 CAD | degree elevation and knot refinement | p = 2 gives only a parabolic shape; p = 3 and h_max = 5 satisfy (qualitative) |
| Valve channel (4.9.1) | 20 patches, 1236 control points, 19008 nodes | high accuracy under constraints | Table 4.7 |
| Valve housing (4.9.1) | 66 patches, 2160 control points, 813142 nodes, 155272 elements | general volume B-Rep | well matching (qualitative) |
| Bead part (4.9.2) | 40 patches, 1488 control points, 81061 nodes | combination of all terms | wrinkles without α or γ; best with α = 1e-3, γ = 500 |
| Car door (4.9.3) | 851 patches, 17308 control points, p up to 5, 81061 nodes | large deformation, complex model | p raised to 5, no refinement; a few wrinkles |
| Racing car (A.2) | 66 trimmed surfaces, 32284 nodes | integration of the result into assembly | no gaps (qualitative) |

Settings listed (columns α, β, p_disp, p_rot, p_fix,disp, p_fix,norm, γ; read on rendered pages): channel (Table 4.5): 1e-5, 1e-8, 1e3, 1e2, 1e3, 1e3, 0; bead part (Table 4.11): α = 0 or 5, β = 1e-8, p_disp = 1e3, p_rot = 1e4, p_fix,disp = 1e3, γ = 0 or 500 (the best design in the text uses α = 1e-3 with γ = 500, p. 194); car door (Table 4.13): α = 1e-6, β = 1e-10, p_disp = 1e3, p_rot = 1e4, no fixation, γ not used. Test case 1 with fixation (p. 165): α = 1e-1 (intentionally high), β = 1e-6, p_disp = p_rot = 1e3.

### Figure inspection (Chapter 4 and Appendix A.2, all figures)

- Fig. 4.1, 4.20 (p116, p156): trimmed NURBS face with local frames g1, g2, g3 and T1, T2, T3; coupled master/slave patches along ∂S. Confirm the definitions of Sec. 4.2 and 4.6.2.
- Fig. 4.2, 4.3 (p119, p120): zebra reflection patterns for G0, G1, G2 and a three-edge test body; these reflection lines are the only continuity measure the thesis uses in its qualitative judgements (no curvature or G2 numbers).
- Fig. 4.4, 4.5, 4.6 (p123, p124, p126): Gauss-point generation for untrimmed, trimmed and free/coupled edges (void/full/trimmed elements; master curve with slave knot intersections projected). Fig. 4.7 (p131): nearest-element interpolation (CAD Gauss points projected onto the mesh triangles).
- Fig. 4.8, 4.9 (p133, p134): test case 1 (plate with holes, 12 trimmed patches, displacement up to 40 units, labelled challenges (1)-(6)); mapping result. Fig. 4.10 (p135): Gauss points cluster densely along trimming curves. Fig. 4.11 (p136): visible gaps and kinks after the plain mapping (arrows).
- Fig. 4.12, 4.13 (p137): coarse mesh (1417 nodes) with 50×50-knot CAD gives visible mesh facets (wrinkles).
- Fig. 4.14 (p141): control points fly away at β = 0 and the model is damped at β = 1e-1 (rim distorted, visible gaps between patches), consistent with Table 4.2. Fig. 4.15–4.18 (p145–149): wrinkles along trimming curves and their removal by α; the untrimmed patch (Fig. 4.16, 4.15c) shows a steep ridge at the trim curve that α = 1e-2 to 1 smooths.
- Fig. 4.19 (p154): embedded area on a surface where a constraint can be placed.
- Fig. 4.21 (p160, polar plots over the angle around the internal ring edge): without constraint the positional deviation reaches the 0.15 axis limit and varies strongly around the ring, the rotational deviation reaches about 3°; displacement coupling reduces the positional deviation to about 3e-4 while the rotational deviation stays near 3° (dashed curve, slightly changed shape). Fig. 4.22 (p161): with rotation coupling the positional axis is ±5e-4 and the rotational axis ±0.01°; the iteration-3 curve has higher peaks than iteration 1, as the text says. These plots are by angle; they give peak and typical values only roughly.
- Fig. 4.23–4.24 (p163, p166): reflection pattern of the coupled result is continuous; fixation constraints restore target height 40 at the inner ring (a, b) and a vertical normal (c).
- Fig. 4.25–4.28 (p170–174): local knot refinement gives wrinkles in the reflection pattern; shell smoothing (γ = 1e2) removes them; test case 2 with γ = 50 smooth; γ = 1e-1 too weak, γ = 1e4 too stiff (flattened).
- Fig. 4.29 (p176): coarse 3×3 CAD (p = 2) deforms only to a parabola-like shape; p = q = 3 captures the trend; knot refinement with h_max = 5 resolves the details.
- Fig. 4.30–4.33 (p178–183): the valve channel is a tube-like NURBS surface (Fig. 4.31 unrefined: one patch per tube segment, control-point net shown; refined: dense knot grid); the deformed tube has a smooth, G1-looking reflection pattern. It is a tube (cylinder-like) surface represented as NURBS; the thesis does not comment on its original type.
- Fig. 4.34–4.35 (p184–185): valve housing CAD and mesh with displacement up to 0.00861; deformed CAD with the refined knot lines.
- Fig. 4.36–4.43 (p187–197): bead part; free, coupling and fixed edges marked; element types (Fig. 4.39: mapping, coupling, fixation and α point elements outside the trimmed area); α = 0 gives control points far outside the surface; α = 5 or γ = 500 remove wrinkles; coupling edges remain visible with α only (arrows in Fig. 4.41b); Fig. 4.42 deviation overlay: smoothing leaves visible gaps to the mesh at the beads.
- Fig. 4.44–4.47 (p200–204): car door structure, mapped displacement (49–260 units on a 730-unit part), deformed CAD with preserved holes and chamfers; Fig. 4.47c one visible wrinkle, 4.47d manual repair (blue).
- Fig. A.1–A.5 (p215–219): racing-car CAD, chassis section (66 patches), mesh, deformed CAD overlay and reinserted part; qualitative only.

Figures add no new numbers beyond the tables, except the rough peak levels read from Fig. 4.21–4.22 above; no figure contradicts the text. No figure shows an analytic (plane/cylinder) face kept analytic.

## 9. Limitations

**9.1 Stated by the authors.** Penalty and weighting factors need a parameter study, "may become a tedious balancing act" and there is "no guarantee that an acceptable solution is possible for any selection" (p196, p210–211). Gaps and kinks are unavoidable unless patch parametrisations match, "either by construction or by chance" (p136). The result depends on the discretisation of both models; the refinement needs manual input and tends to over-refine (p210). The weak-form coupling gives no control over peak values (p161). The impact of smoothing on the optimisation objective is case-dependent (Remark 2, p198). Rotation coupling is limited to rotations below 90° (arcsin, p159).

**9.2 Observed by the reviewer.**
- No analytic surface type is represented; every face is NURBS. The method gives no way to say that a face stays a plane or cylinder.
- Accuracy numbers are given for smooth displacement fields (Vertex Morphing output or artificial fields); a C0 FE field with a non-smooth distribution is only tested in the coarse-mesh case, which fails without smoothing.
- The alignment assumption between CAD and mesh has no tolerance; the nearest-element projection silently absorbs any offset into ΔQ.
- The statements on G1 are tested on a small number of patches (the plate, the channel); the car door is only judged visually.
- Quoted hand repair of the car door shows that the penalty method does not guarantee a defect-free result.
- No measurement of deviation from the true deformed geometry; the error measure is the deviation from ΔQ at Gauss points.
- Choice of factors is empirical; the printed settings span 4 orders of magnitude in α and β between examples.

## 10. Relevance to ReShape (reviewer interpretation)

**S3 (nominal CAD + FE displacement).** The thesis is a worked solution for the same data pair: nominal NURBS B-Rep plus FE displacement field. Key points:
- The fixed (u,v) of ReShape's "material-coordinate refit" are the parameters of the Gauss points on the initial CAD. The thesis does not give the FE nodes (u,v); it samples the CAD instead and transfers ΔQ by closest-point projection onto the initial mesh. This avoids inverting the node-to-surface mapping and the need for an edge-to-node correspondence (the thesis criticises Gaun et al. for needing that, Ch. 1 p7).
- Objective: continuous L2 (Eq. 4.29) rather than a node-based sum; trimmed faces are integrated by tessellation of the visible parameter domain.
- Edges are handled jointly in the same system by penalty coupling (displacement, rotation) instead of "edges first"; thesis numbers: gaps 4.6e-6 and 1.1e-2° on a 2e-2 diameter channel versus 3.3e-5 and 1.57° without (Table 4.7).
- This directly informs Q29 (projection error), Q30 (gaps and G1 jumps), Q32 (regularity), see Sec. 14.

**S2 (nominal CAD + deformed mesh).** The thesis starts after registration: the initial CAD must match the initial mesh "or can be sufficiently aligned" (p112). S2 would first need a node-to-node or point-to-surface correspondence to build ΔQ (not in the thesis).

**Deformation preservation audit.** The thesis has no statement on rigid motions, uniform expansion or radius change of analytic faces. From the formulation (reviewer interpretation, with the numerical check in Sec. 3):
- Rigid translation, rotation, uniform scaling and a cylinder radius change are exactly representable by ΔP for a NURBS face with fixed weights; the mapping has a zero-residual solution. The result is a NURBS face and no longer typed as a cylinder; recovering the type needs a separate refit.
- β (Eq. 4.42) penalises |ΔP|² and so biases large displacements: damping is stated explicitly (p141–142, Table 4.2: max |ΔP| 29.19 at β = 0.1 against 52.8 at 1e-4). For rigid translation t of n control points the penalty is β n |t|²/2 (reviewer algebra); with scaled β ≤ 1e-5 it is small, but it grows with the square of the displacement.
- α (Eq. 4.45) is invariant under rigid motions but not under radial scaling (distances control point to surface scale). γ shell stiffness uses a geometrically linear strain (Sec. 4.7), so a large rigid rotation gives spurious strain: for an in-plane rotation by θ the linearised strain is cos θ − 1 (−0.235 at 0.7 rad; reviewer algebra, not verified in code).
- Consequently, large rigid-body components in a deformation field should be removed (registration) before the mapping if regularisation is active (reviewer interpretation).

**Q27 (analytic faces stay analytic).** Not addressed by the thesis. It supports the opposite default for S3: all faces become NURBS.

## 11. Implementation feasibility with the ReShape stack

- Mapping system, β and α terms, coupling and fixation terms: feasible with NumPy/SciPy sparse (`scipy.sparse.linalg`), with the effort in assembly.
- NURBS basis functions at (ξ,η) for each control point: OpenCascade gives surface points and derivatives (`Geom_BSplineSurface`), but not the per-control-point basis values; they can be built from `scipy.interpolate.BSpline` basis elements (tensor product, rational) or by a custom Cox–de Boor routine.
- Trimmed integration: face parameter domain from `BRepTools`/`BRep_Tool.CurveOnSurface` pcurves; tessellate with `BRepMesh_IncrementalMesh` or a polygon clipping; plausible but custom.
- Edge coupling: pcurves on both faces, master/slave projection of knot intersections (Fig. 4.6): custom.
- Rotation coupling needs second derivatives of ω; thesis uses hyper-dual AD (HyperJet, C++). In Python without a derivative library use finite differences or a linearised version (G1 coupling by normal-vector difference, linear in ΔP for small rotations); no ML or CAD framework needed.
- Closest-point projection onto the mesh: trimesh `nearest.on_surface` without rtree is slow; use `scipy.spatial.cKDTree` on face centroids plus local projection.
- Software named by the thesis: Kratos Multiphysics (open source; Vertex Morphing, nearest element interpolation, mapping, structural analysis), SU2 (open source; fluid and adjoint), ANurbs and HyperJet (Oberbichler, GitHub). The thesis says "open-source" and "publicly available"/"freely usable" for Kratos and SU2 (p60, p62), but does not state licences. Carat++ is not mentioned in the thesis. It is not stated whether the B-Rep morphing code is released.

## 12. Key cited references worth following

- Gaun, Bestle, Huppertz, "Hot-to-Cold CAD Geometry Transformation of Aero Engine Parts Based on B-Spline Morphing", ASME Turbo Expo 2014, GT2014-26683, DOI 10.1115/gt2014-26683 (Crossref-confirmed). Thesis description (Ch. 1 p7): handles multi-patch and trimmed CAD, considers continuity, fits edges and surfaces separately and enforces G1 by an extra continuity correction (stitching); requires that all CAD edges have enough nodes in the simulation mesh within a tolerance, which "limits the method's applicability"; separate fitting and stitching "is sub-optimal in the case of heavily trimmed models". Not read.
- Louhichi, Abenhaim, Tahan, "CAD/CAE integration: updating the CAD model after a FEM analysis", Int. J. Adv. Manuf. Technol. 76, 391–400 (2015), DOI 10.1007/s00170-014-6248-y (Crossref-confirmed). Thesis description (p7–8): reconstructs edges and surfaces after the simulated displacement; needs the model edges identified in the deformed mesh; watertight by construction but G1 not addressed. Not read.
- Brujic, Ristic, Ainsworth, "Measurement-based modification of NURBS surfaces", Computer-Aided Design 34(3), 173–183 (2002), DOI 10.1016/s0010-4485(01)00060-4 (Crossref-confirmed). Source of the α and β regularisation (Sec. 4.5).
- Breitenberger et al. (IBRA coupling; thesis ref. [82]) and Breitenberger's dissertation [85]: edge coupling and integration. DOI not confirmed.
- Weiss, Andor, Renner, Várady, "Advanced surface fitting techniques" (thesis ref. [53]): trimming ill-conditioning ("flying nodes" context). DOI not confirmed.

## 13. Open questions and items needing verification

- Gaun et al. 2014 should be read to confirm the thesis's description (edge-node correspondence requirement).
- Behaviour of the method with a C0 FE displacement on a mesh coarser than the CAD refinement and no smoothing (wrinkles in test case 2); what h_max a tolerance requires (Q29).
- Whether G1 coupling stays effective for sharp, non-tangent edges and for large rotations (arcsin limit).
- How α/β/γ should be chosen without a parameter study for an automatic pipeline.
- Which settings the car door needed to avoid the wrinkle (only a single parameter set is printed; the defect came from "a locally overestimated penalty factor", p. 202).

## 14. Impact on the ReShape Phase 1 findings

### 14.1 Open questions addressed

- **Q29 (partly answers).** Mapping error of the L2 projection onto NURBS: Table 4.1 (max 0.232, mean 0.0347 units on a 180-unit plate; 28257-node mesh), Table 4.3 (max 0.30 and 1.02, mean 0.047 and 0.080 units), Table 4.7 (channel max 1.23e-5 on diameter 2e-2, about 0.06 %). Refinement rule: h_max between r and 2r for filter radius r, p ≥ 3 (p176–177). Not tested: nonsmooth, unfiltered C0 fields, and a tolerance-driven refinement rule.
- **Q30 (partly answers).** Gaps and G1 jumps: no coupling > 0.1 units gap and ≈3° (Fig. 4.21); with coupling 4.58e-6 units and 1.14e-2° on the channel (Table 4.7), 7.8e-3 units and 1.1e-2° on test case 3 (Table 4.3). Only for smoothly deformed NURBS models with nominal G1.
- **Q32 (only bears on).** The thesis states G1 matters for flow guidance (p183) but gives no analysis accuracy requirement and no re-analysis.
- **Q33 (only bears on).** Topology and gaps are preserved as in the input (p204–205); no contact, no topology change, no defeaturing.
- **Q27 (only bears on; negative).** Analytic faces are not treated; see Sec. 10.
- **Q34 (only bears on).** The method deforms an existing intent model "to preserve knowledge and design intents inherent to the original model" (Ch. 1 p6) but no feature or intent semantics are kept.

### 14.2 Confirms or contradicts

- Confirms the S3 plan "least squares on control-point displacements at fixed (u,v), edges first": the thesis uses fixed (ξ,η) of the initial configuration (Total Lagrange, p128) and a least-squares functional on the CAD surface, plus regularisation.
- Qualifies "edges first": the thesis solves surfaces and edges together by penalty coupling; the reason given is that separate fitting plus stitching produces local modifications along boundaries and is poor for trimmed surfaces (Ch. 1 p6, p7). The conclusion is the author's argument; the thesis does not compare numerically with an edges-first scheme.
- Confirms Gaun2014 limitation from the thesis's description (edge-node correspondence needed) but this rests on the thesis, not on Gaun et al.

### 14.3 Recommendation change

Improves the S3 recommendation. Replace "edges first" with a joint penalty least-squares problem: Gauss-point sampling of the nominal CAD, closest-point transfer of the displacement field, β and α regularisation (scaled), displacement-and-rotation coupling at shared edges (and no coupling at gaps already in the CAD), optional fixation. The formulation is mathematically sound (quadratic, Newton). Cost: penalty factors need tuning and there is no guarantee; the authors report a visible defect on the car door. It does not solve exact G1 (the penalty gives near-G1), which is consistent with Q17 (G1 within tolerance). Does not change recommendations for S1 and S2, and does not address "analytic or freeform per face"; for faces that should remain analytic, a type-preserving refit (cylinder axis, radius) must follow or replace the NURBS update (reviewer interpretation). Not a licensing issue: concepts only; the thesis's code (Kratos/ANurbs) is not needed.

### 14.4 Implementable with the current stack

Partly. Yes for the linear part (mapping, β, α, displacement coupling, fixation) with NumPy/SciPy and OpenCascade surface evaluation. Missing: per-control-point basis evaluation (custom), trimmed-face quadrature (custom), pcurve-based edge integration with master/slave clipping (custom), second derivatives for rotation coupling (use finite differences or a linearised normal coupling).

### 14.5 Still needs experimental verification

- Run S3 on OpenCascade-tessellated nominal parts with a known analytic deformation (rigid motion, uniform expansion, cylinder radius change, bending): measure ΔS − ΔQ, gaps and normal jumps at edges, and the effect of β, α on rigid and affine fields (damping).
- Compare joint penalty coupling with an "edges first" scheme on the same data (gap, G1 angle, residual).
- Test whether h_max in [r, 2r] is a useful refinement rule for FE displacement fields without Vertex Morphing filtering; error versus knot density.
- Test whether a NURBS cylinder face after the update can be re-typed as a cylinder within the vertex tolerance (type recovery after S3).
