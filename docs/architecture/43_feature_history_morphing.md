# 43. Feature-history-preserving hot-to-cold CAD morphing

**ReShape research report | 26 December 2026 | Inverse geometric design | NX 2506**

## 1. Decision and scope

**Keep Mode 3 as the geometry authority.** Given a validated target and the original native model, search for the least disruptive edit to a private copy of the original. The original feature history is an executable, constrained description of a family of shapes. The cold target may lie outside that family. The first useful deliverable is a decision about which parts of the family suffice, with evidence for each decision.

The recommended first experiment is a patterned flange with a driven hole circle, support datum, bore, Boolean cut and downstream blend. Make one target by an admissible native edit, a second by introducing a two-lobed bore error and a third by swapping two indistinguishable hole references. These separate parameter recovery, mathematical impossibility and loss of design intent. A single visually convincing blade example cannot distinguish the three.

### What can be returned

- **L1. Original graph, parameter edits.** Change values of existing independent drivers. Retain formulas linking drivers, constraints, operations, references, configuration and suppression. Verify the responses of the regenerated graph.
- **L2. Original features, edited definitions.** Edit supported sketch geometry, construction objects, guides or spline definitions in place. Preserve feature identities and dependency roles. Report every changed internal definition. Rebuilding an equivalent feature fails the identity test.
- **L3. Local hybrid.** Keep the verified native subgraph and add bounded local geometry where necessary. Report the source and influence of each patch, all rebindings and any features that no longer affect the result.
- **Geometry only, unresolved or rejected.** Preserve the independently available Mode 3 result and evidence. A fresh native reconstruction, a STEP body, or a solid with a few newly constructed native operations does not inherit the original history.

### Decision rule

A retained model must satisfy both geometry and semantics. Choose the lowest permitted level that passes, then minimize loss of protected behavior, affected dependencies, intervention extent and unnecessary parameter motion. Report open lower levels if the search exhausted its budget. A failed search does not establish a minimum.

This is a research design. It supplies derivations, counterexamples, an API audit and verification specifications. No new NX part was edited, no new performance or pass rate was measured, and no physical load, thermal or structural problem was solved.

## 2. What Development already does

**Source boundary.** Local Development and cached origin/Development resolve to `cf6ff494ac082918072bd78590a4b54668628ed1`, 26 December 2026. A live remote check could not connect. Existing working changes include reconstruction and NX measurement/session code. The baseline below is the committed pipeline and published reports. No result is inferred from the unstaged changes. Source paths are under `src/reshape/` or `src/reshape_adapters/`. The four project reports are `docs/architecture/39_surface_network.md`, `40_nx_export.md`, `41_surface_consolidation.md` and `42_large_exact_meshes.md`.

### The geometry path

`reshape/pipeline/mode3.py` reads the STEP reference, checks units, closure, uncertainty and node coverage, and dispatches through `affine_path.py` or `morph_path.py`. A native part therefore needs a checked, frame-consistent reference handover. The hot part and that reference must agree before an inverse solve. Export healing is a potential source of apparent displacement.

`reshape/morph/transfer.py` orders vertices, edge curves, candidate analytic faces, the shared skeleton and the face solves. `morph/network.py` uses joint primitive fitting, shared edges and corner treatment. `surfnet/correction.py` and `surfnet/bounded.py` distinguish reaching feasibility from seeking a least correction. Report 39, sections 2, 4 and 6, describes fixed-skeleton local solves, graded clearances and whole-span bounds. At 0.10 mm its working allocations include 0.050 mm for surface fitting, 0.025 mm for an edge and 0.0125 mm per face trace. These are internal allocations. They do not supply an independent NX error budget.

`reshape/validation/morph_accuracy.py` judges displaced foot points on the result, separating training and holdout nodes. `pipeline/acceptance.py` allows some local excess or boundary uncertainty with warnings. Require inspection of the actual findings before enabling a strict native claim. Report 39 sections 13–14 give **32/32** Mode 3 SimJEB cases, zero failed or inconclusive cases, Eq. 21 median / P95 / largest **0.048 / 0.054 / 0.060 mm**, and 32 STEP round-trip passes. Tangency remains limited. Of 10,004 smooth edges, 655 exceeded one degree. A shared-edge bound is distinct from a bound on the distance between two entire shapes.

### The export path

`reshape/ir/history.py` represents a replayable recipe. `reshape_adapters/nx_features.py` plans recognized operations. `nx_journal/define.py` dimensions new sketches and `nx_journal/tree.py` builds and probes the result. `nx.py` handles solid export and checks. A verified replay establishes geometric agreement within its checks. It supplies no ancestry proof for another part's expressions, selection rules or internal features.

## 3. What the evidence permits

### Report 40 | NX export

Section 12 reports 296 verified exports across five groups, including 108 Mode 1 benchmark solids. Of those 108, 79 had a native base, three an imported body with native operations and 26 a solid alone. The report describes 4,129 of 4,614 named numbers exercised under a time limit, 14 refused changes and 206 numbers with no effect. These figures describe reconstructed models. There is no measured original-tree retention rate.

Reuse the isolated job, save/reopen, reciprocal measurements and reversible edits. Extend `try_one` and `try_out` conceptually with role-specific observations. A translated hole can preserve mass. A replaced wall can mask an upstream dimension. Neither case is adequately classified by a volume check. Section 10's successful extended replacement face on a prism is valuable evidence for a special geometry. It does not guarantee successful insertion ahead of arbitrary downstream features.

### Report 41 | Surface consolidation

Sections 3 and 11–12 identify 722 of 12,590 reference faces in the Mode 3 set as consolidation opportunities and discuss loss of common support after independent fitting. Sections 5, 8 and 17 separate family-specific impossibility bounds from heuristic selection. Use common-support groups as **virtual observation regions**. Preserve individual native splits where another feature references a side. No consolidation of the supplied target is required. A surface equivalence class, a native feature and a material region are three different objects. Report 41 is research.

### Report 42 | Large exact meshes

Section 7 describes a staged Mode 1 blade rehearsal. One closed solid retained 91 holes, 134 pins and 239 through-openings, with RMS 0.012 mm and P99 0.022 mm. Yet 0.06% of area exceeded 0.10 mm, S4 remained undecided at four places and NX reported 64 crossing findings and seven zero-area faces. This was neither a complete final-code run nor a Mode 3 failure. It is a strong negative control for relying on area statistics, kernel success or STEP round trips alone.

### Earlier network research

The 21 December design `ReShape_Surface_Network_Design.md`, sections 2–6 and 11, distinguishes exact trace identity from bounded assembly, includes oriented edge uses and requires readback. Report 39 implements a practical subset. Its section 11 records unsuccessful sliding-foot and trust-region trials for particular surface corrections. Here the outer trust region limits expensive **native parameter** steps. It does not replace that validated geometry solver.

## 4. Prior work and the novelty boundary

### Gaun, Bestle and Huppertz [1]

Sections 2–3 project nodes to the original geometry, hold parameters during fitting and solve linear equations for displacements of curve and surface poles. In fixed rational bases the observation matrix has entries $A_{ij}=R_j(u_i,v_i)$. After removing prescribed boundary contributions $b$, the interior problem is $\min_D\|AD-(U-b)\|_F^2$. Poorly observed modes require singular-value treatment. Sections 4–5 address missing information on trimmed patches with artificial data and correct continuity near transitions. Fixed-parameter residuals include tangential motion. Eq. 21 uses closest distance.

Section 6 describes an NX 7.5 C++ plug-in accessing body, face, edge and spline data, with scope for modifying or creating geometric entities. It discusses selection of the aerofoil region and re-forming the root fillet in the industrial workflow. The compressor aerofoil and mixer examples measure surface transformation. **The paper does not demonstrate recovering or editing the original sketch constraints, expressions, Boolean graph and downstream feature references.** It also does not prove the internal implementation discarded every original feature. Both stronger readings exceed its evidence.

### The closest precedents

**Lecallard, Robinson and Marques [2]** already use a parameterized CATIA V5 model, a target displacement field, B-Rep matching and design velocities to reduce shape mismatch. See equations 2–4 and figure 10. Their discussion includes virtual topology for appearing or disappearing faces. This is the closest precedent for the proposed inverse loop. A claim to have invented displacement-driven native parameter fitting would be untenable.

Commercial CAD design velocities and adjoint coupling, including NX and CATIA, are prior art [3]. Parametric effectiveness and automatic enrichment of a CAD tree are prior art [4]. Shah et al. [5] fit constrained sketches and assemblies to scans using a modeler and simulated annealing. Bidirectional editing through differentiable CAD programs [6] infers program inputs under validity constraints. Variational direct modeling [7] addresses inconsistencies between direct edits and parametric relations.

### Defensible contribution to investigate

The candidate contribution is a combined decision procedure linking a fixed Mode 3 B-Rep, tolerance witnesses in named feature families, the cost of disturbing actual reference consumers and behavioral tests of the reopened source graph. Each ingredient has antecedents. Sections 10, 17, 25 and 29 specify falsifiable improvements over parameter least squares, unconstrained patch insertion and feature counting. No priority or patent claim follows from this review.

## 5. The inverse problem and its tolerances

Let $H_0$ be the original configured history, $p_0$ its independent continuous inputs and $T$ the fixed, validated Mode 3 boundary in a declared frame. Input metadata must identify units, displacement convention, node coordinates, assembly occurrence, body roles and the reference revision. For a field supplied on the hot reference in the desired direction, Mode 3 uses displaced reference feet $y_i=\pi_{G_0}(X_i)+U_i$. If instead $x_h=x_c+u(x_c)$, simply subtracting $u(x_h)$ is generally wrong. Resolve the convention upstream. Never choose the sign by which tree fits better.

### Three geometry contracts

For compact boundaries $A,B$, define $d(x,B)=\inf_{b\in B}\|x-b\|_2$ and

$$
D(A,B)=\max\{\sup_{a\in A}d(a,B),\ \sup_{b\in B}d(b,A)\}.
$$

Require $D(G,T)\le\tau_T$ in the prescribed datum frame. Default $\tau_T=0.10$ mm unless specified otherwise. Repeat on designated role pairs such as opposite skins and bore walls. Require oriented inside/outside, topology and feature checks separately. A close boundary can enclose the wrong material. Preserve labelled landmarks if the supplied contract concerns material motion. Shape distance alone cannot identify sliding.

Report separately $E_N(G)=\max_{i\in I}d(y_i,G)$ over the judged Mode 3 node set, retaining all exclusions. If that budget must also hold, enforce $E_N(G)\le\tau_N$ directly. Triangle inequality gives

$$
E_N(G)\le E_N(T)+D(T,G).
$$

Thus for a particular target at 0.060 mm, a **sufficient** transfer allowance for a 0.100 mm nodal limit is 0.040 mm, inclusive of measurement uncertainty. A larger transfer may still pass a direct nodal test. Neither 0.040 nor 0.060 is a universal surface budget. Between observations the supplied field gives no independent physical guarantee.

### Error accounting

Declare whether $T$ means the internal B-Rep or its delivered serialization. If the verifier compares proxies $\hat G,\hat T$ and their respective boundary error bounds are $\epsilon_G,\epsilon_T$, then $D(G,T)\le D(\hat G,\hat T)+\epsilon_G+\epsilon_T$. Charge frame and numerical uncertainty once. A mesh deflection setting, an NX modeling tolerance or a STEP success flag is insufficient evidence of a proxy bound. Where no bound exists report a measured interval or an unresolved upper bound.

## 6. Extract the native model as a typed graph

### The executable object

Represent the part as $H=(V,E,\mathcal C,\mathcal R,\sigma)$ with versioned vertex roles, typed relations, constraint systems, selection recipes and discrete configuration. Separate features and internal subfeatures, expressions, sketches and entities, datum frames, bodies before and after each operation, collectors, rule inputs and external links. Model a Boolean as a directed hyperedge from ordered target and tool sets to material results. A shared body tag alone loses the time at which a cut saw that body.

Use edges for ownership, value use, construction, constraint incidence, support, selection, material consumption, grouping and update order. Time is supporting evidence, never a substitute for dependencies. Represent a coupled sketch as an implicit constraint block. Condense strongly connected components for scheduling, preserving the original equations. Cycles in the neutral evidence graph can come from bidirectional relations. They do not authorize cyclic feature construction.

### Extraction procedure

1. Open a private copy with the intended references loaded. Capture part revision, units, occurrence transform, active arrangement, suppression, bodies, alerts and baseline validity. Test a zero edit, full update and reopen. Stop on unexplained drift.
2. Enumerate all features, including internal ones. Cross-check parent lists against immediate child lists. Build expression-use chains in both directions. Store literal, formula, unit, ownership, bounds, locks, measured/driven state and provenance. User-named does not imply independent.
3. Read sketch constraint types, argument geometry and point roles, dimensional state, associated expressions, included geometry, datum supports and remaining freedom. Store driving and reference dimensions separately. Preserve branch information such as arc sense and which side of an axis a point occupies.
4. Inspect supported builders without committing changes. Record section laws, collector rules, resolved members, seeds, end conditions and alternate solutions. Compare the snapshot before and after inspection. Opaque custom features retain their native implementation and a conservative dependency envelope.
5. Mark each edge **observed**, **inferred**, **conflicting** or **unknown**. Treat uncertainty as possible influence for derivative scheduling. For preservation scoring, uncertainty is unverified. An absent getter is no evidence of independence.

Do not flatten interpart formulas, unlock expressions, delete constraints or unsuppress dormant branches to gain degrees of freedom. External references require a resolved, authorized context. Otherwise freeze them, state the scope and block affected claims.

## 7. Constrained geometry and local coordinates

Write the native evaluation as a partial map. $a$ denotes an authorized change of definition or local insertion, $b$ a discrete branch and $q$ solved sketch, expression and feature state.

$$
F_b(q,p,a)=0,\qquad G_b(p,a)=\partial\mathcal B_b(q,p,a).
$$

A failed regeneration has no valid geometric value. Treat it as a feasibility event. For a given level and branch, with robust loss $\rho$, scaled independent variables $x=S^{-1}(p-p_0)$ and prior operator $L$, solve

$$
\min_{p,q}\ \sum_i w_i\rho(\|r_i\|/s_i)+\tfrac{\lambda}{2}\|Lx\|^2
$$

subject to $F_b=0$, bounds, $h(p,q)=0$, $g(p,q)\ge0$, unchanged protected values and relations, successful evaluation, the geometry limits of section 5 and successful semantic tests. Use $h$ for required invariants and $g$ for supplied wall, clearance, tooling or other inequalities. A locked output such as thickness may depend on several free inputs. Freezing its expression text alone cannot protect its value.

**Weighting.** $S$ encodes meaningful permissible change in mm, radians or unitless quantities. Use patch area quadrature, edge length and explicitly separate weights for structural landmarks. $s_i$ describes scale or uncertainty. Preserve local maxima as hard constraints even when a robust loss suppresses a mismatched observation. Use the prior to select among feasible edits. Do not allow it to purchase a tolerance violation.

### Eliminating implicit variables

On a regular branch after resolving gauges, differentiation gives

$$
q_p=-F_q^{-1}F_p,\qquad J=r_p-r_q F_q^{-1}F_p.
$$

These are linear solves. Use rank-revealing QR or SVD for redundant constraints, testing right-hand-side consistency. If $F_q$ is singular, the free component $N\eta$ in $\delta q=-F_q^\dagger F_p\delta p+N\eta$ may affect geometry. Record actual solver choices or freeze the ambiguous freedoms. A minimum-norm solution is a modeling choice.

For remaining scaled equalities $C\delta x=0$, construct an orthonormal null basis $Z$ or use a sparse constrained solve. Write $\delta p=SZz$. At active one-sided limits the tangent set is a cone. Retain the inequalities instead of projecting out every active direction. Verify nonlinear feasibility again after each native update.

## 8. Geometry observations and shape derivatives

### Distances that survive a change of parameterization

For target sample $y$ and a unique regular interior closest point $X(p,u,v)$ on a corresponding candidate face, use signed normal residual $r=n^T(X-y)$. At the foot $X-y=rn$. Since $n^TX_u=n^TX_v=0$ and $n^Tdn=0$,

$$
dr=n^T X_p\,dp.
$$

This is the local design velocity [3, 9]. It eliminates unobservable tangential reparameterization. Near a trim, crease, pole or competing foot the argument can fail. For a smooth matched edge with unit tangent $t$, use the two normal components in a transported orthonormal basis of $t^\perp$. At endpoints, corners and specified material anchors use all three coordinates. Edge sliding is free only along the active smooth branch. Use labelled axial positions for stations where sliding is forbidden.

### Sampling in both directions

Hold target anchor IDs fixed when probing the native model. For the reverse direction use transported candidate samples and distance to their target roles. For both directions distribute samples over interior knot cells, trim arcs, fillets, singular neighborhoods and narrow walls. Keep separate validation samples. Normalize quadrature by each zone so retessellation cannot change its priority. Restrict correspondences by material side, frame, feature and incidence before proximity.

Stack these residuals, with normal-angle and functional measures in separately scaled rows. Freeze the local matching branch when constructing a Jacobian. Re-evaluate true distances, active constraints and matches after a trial. If a foot is nonunique, keep competing constraints or leave the smooth model. Never differentiate face array indices or a changing number of triangles.

### Why bidirectionality matters

Consider a thin boss removed from a plate. Most remaining candidate points lie on the target. Target points on the cap have no nearby candidate surface. Reversing the example hides a spurious boss from a target-only metric. Two neighboring skins can also exchange nearest partners within tolerance. Simultaneous checks on ordered wall pairs, their signed separation and their support normals detect this failure. The unsigned global maximum remains a separate requirement.

No free best-fit registration is permitted once the engineering frame is declared. If rigid placement is explicitly free, factor it out with named gauge conditions, report it separately and recompute all protected interface errors in their required frames. A missing location datum can otherwise be absorbed by a rigid fit.

## 9. Representability and identifiability

Let $r$ denote candidate minus target at the current feasible point. Set $A=W^{1/2}JSZ$, $d=-W^{1/2}r$, with $W$ fixed and positive on the retained data rows. Use the compact SVD $A=U\Sigma V^T$. Ignoring inequalities for this diagnostic, the minimum-norm correction is $z_*=V\Sigma^{-1}U^Td$. The identity

$$
\|Az-d\|^2=\|(I-UU^T)d\|^2+\|\Sigma V^Tz-U^Td\|^2
$$

separates unreachable first-order motion from poor choice of step. Report $\|U^Td\|^2/\|d\|^2$ for nonzero $d$, the orthogonal residual by region, and the required size of each parameter mode. This is a weighted local explanatory fraction. A large fraction can hide a failed bore.

### Four different reasons for residual error

- **Outside the tangent image.** Full-column-rank fitting can still leave a large orthogonal component. More iterations on the same linear model will not remove it.
- **Weak observations.** Truncating the SVD moves some reachable components into the discarded space. Report those separately from the true null space. A mode with $\sigma_j\Delta$ below measured residual noise over radius $\Delta$ is unresolved. Use repeat updates and step doubling to estimate the noise, including Jacobian uncertainty.
- **Blocked motion.** Bounds or manufacturing constraints may exclude $z_*$. Compute constrained distance to the feasible tangent cone and compare with the unconstrained value. The difference in squared minima is the cost of those linearized restrictions.
- **Nonlinear or discrete effects.** $f(p)=p^2$ has zero derivative at zero and reaches every small positive target. A full revolution has multiple equivalent phases. Do not infer global impossibility or uniqueness from one SVD.

### Identifiability of individual dimensions

For a visible wall at $x=a+b$, $J=[1,1]$. A 0.06 mm shift admits infinitely many edits. Equal-scaled minimum change gives 0.03 mm each. Protecting $a$ gives $(0,0.06)$. A datum measurement of $a$ adds the row $[1,0]$ and restores rank. A regularizer picks an answer without producing new evidence. Report scaled column correlations, weak right singular vectors and feasible parameter ranges obtained by minimizing and maximizing each critical driver under the tolerance constraints. Explore disconnected solutions with alternate seeds and symmetry classes. Local ranges are branch-specific.

## 10. When can a feature family be ruled out?

### A lower bound with explicit scope

Use necessary scalar observations $f_i$, normalized by their allowed errors, such that passing the specified contract implies $|f_i|\le1$. Examples are signed distances of fixed target points to the entire candidate boundary, or required labelled measurements. An arbitrary fixed-UV error or a nearest point on the wrong restricted face is not a valid necessity for global Hausdorff agreement.

On a declared branch and radius, enclose all admissible increments in $K$. Assume $f(z)=Az-d+e(z)$ and $|e_i|\le\beta_i$. For any vector $v$ with $\|v\|_1\le1$, let $h_K(w)=\sup_{z\in K} w^Tz$. By duality of the maximum and sum norms,

$$
\inf_{z\in K}\|f(z)\|_\infty
\ \ge\ v^Td-h_K(A^Tv)-|v|^T\beta .
$$

Indeed $\|f\|_\infty\ge-v^Tf$ and each subtracted term is bounded above. For a ball, $h_K(w)=\Delta\|w\|_2$. A validated derivative Lipschitz constant $L_i$ gives $\beta_i=L_i\Delta^2/2+\eta_i+\Delta\gamma_i$ with value error $\eta_i$ and row derivative error $\gamma_i$. Include rounding. Use a valid outer enclosure for the curved feasible set, including chart error. The linearized tangent plane alone need not contain finite feasible moves.

A verified right side above one excludes that branch region. Solve a minimax LP for a box or a conic problem for a ball to find witnesses. Check the dual inequality independently with conservative bounds. For affine observations this can be global. For arbitrary NX regeneration, reliable remainder bounds are seldom available. In that case use the same calculation only to prioritize probes.

### Decision labels

**Verified feasible** requires regenerated and independently validated evidence. **Excluded in domain** needs a family invariant or a verified cover of all admissible boxes and branches in that domain. **Locally inadequate** records persistent violations under refined sampling, refreshed derivatives, conservative bounds and several radii. **Unresolved** covers ambiguous matching, inaccessible controls, failed updates and exhausted budgets. Only the second label justifies an impossibility claim. Escalation from the other two is pragmatic and must retain the qualification.

## 11. Exact witnesses and minimum changes

### A bore whose cold shape is oval

Take a protected axis and a transverse section far from end effects. The admissible family is a coaxial circular bore of radius $R+c$. The target radial graph is $R+b+a\cos(2\theta)$ with $R>|a|+|b|$. At the major and minor axes the signed target-to-cylinder residuals are $b+a-c$ and $b-a-c$. Their difference is $2a$, so one absolute error is at least $|a|$. Setting $c=b$ achieves that bound in both directions by same-angle comparison on the common axial interval. The minimax error for the labelled lateral walls is exactly $|a|$.

With $b=0.04$ and $a=0.12$ mm, the best diameter change is 0.08 mm and the best maximum error is 0.12 mm. RMS over uniformly spaced angles is only $0.12/\sqrt2=0.08485$ mm. A 0.10 mm RMS gate would accept a mathematically impossible maximum specification. With $a=0.06$ mm, L1 can meet the 0.10 mm shape limit, but ovality is still lost. Report the discarded harmonic, and require a separate ovality constraint when physically important. If a resolved deformation mode would be discarded and its functional status is unknown, flag the loss for disposition or retain it at a higher level. Do not default to a nominal analytic shape.

The proof is scoped to this cylinder family and wall coverage. It does not exclude an off-axis, differently trimmed feature or a definition change. It also illustrates the dual witness $v=(1,-1)/2$ orthogonal to the radius column.

### How many edits are necessary?

For a fixed set of candidate changes $k$ with costs $c_k$, use activation flags $u_k$ and scaled steps $z_k$. A local model solves

$$
\min\sum_k c_k u_k,\qquad
\|Az-d\|_\infty\le1,\quad \|z_k\|_2\le M_k u_k,\quad u_k\in\{0,1\}.
$$

Include prerequisite and incompatibility constraints. Obtain $M_k$ from authorized ranges. For a lower bound relax the tolerance by certified remainder allowances and use outer bounds. For a practical candidate use group penalties and re-optimize surviving groups. A conflict witness excludes solutions that leave all its influential groups unchanged only if the remaining groups provably cannot affect it. Multiple such witnesses give a hitting-set bound. A failing NX trial excludes that tested configuration alone. Claim minimality only if a certified lower bound and verified feasible cost coincide for the declared candidate universe.

## 12. Sensitivities with a regeneration budget

### What to differentiate

Use the final observed, regenerated output for a native derivative. A derivative of an intermediate feature is a predictor. For a black-box evaluator, forward differences require $n$ extra successful updates and central differences $2n$ for $n$ independent columns. For per-evaluation noise $\eta$ the scalar error bounds are approximately $M_2 h/2+2\eta/h$ and $M_3h^2/6+\eta/h$ under bounded derivatives. Balancing gives $h\sim\sqrt{\eta/M_2}$ or $(\eta/M_3)^{1/3}$ up to constants. Estimate noise by rollback, repeated regeneration and reopening. Compare $h$ with $h/2$, use actual accepted values, respect units and stay inside limits. Unstable differences are unknown, never zero.

**Analytic blocks** for planes, radii, rigid frames and fixed-basis splines are cheap. Propagate them through known ordered transforms and analytic expressions. Test a directional prediction on actual final witnesses. Stop propagation at unsupported trims, selected branches or proprietary features. Use a local secant correction for downstream effects.

**Automatic differentiation** can handle neutral expressions and transparent geometry. Research differentiation of Open CASCADE [10] required access to kernel operations. It cannot differentiate a journal call through NX. Complex-step differentiation likewise requires a compatible analytic evaluator. Neither is assumed here.

**Adjoints** apply to a scalar $l(q,p)$ in a known implicit subsystem. Solve $F_q^T\psi=l_q^T$ and compute $dl/dp=l_p-\psi^TF_p$. This saves solves for many controls and few outputs. It cannot return the entire residual Jacobian at scalar cost. No NX kernel adjoint was established. The external FEM field is fixed.

### Secant reuse

For an accepted scaled step $s$ and same-coordinate change $y$, update $B^+=B+(y-Bs)s^T/(s^Ts)$ [14]. To retain sparsity, use row-specific $s_{I_i}$ on allowed supports and the full row prediction error. Skip noise-sized denominators. A large residual on a row with no predicted support invalidates the sparsity hypothesis. Rebuild affected columns after a branch change, repeated poor predictions or a changed correspondence. Recompute changed quadrature weights outside the secant. A rejected or failed update contributes no fictitious residual.

## 13. Scaling to a large native tree

### Compressed probing

Compute a conservative bipartite influence relation from independent drivers through expressions, sketches, datums, operation inputs, selection rules, intersections and downstream witnesses. Treat a Boolean or global datum as potentially affecting all descendants. Include nearby potential contacts, reverse-direction matches and manufacturing constraints. Ambiguous supports remain dense. Separate cheap global summaries such as volume from the compressed decoding rows.

Color the column conflict graph so no decoded row depends on two columns in a color [13]. Perturb one color together. If row $i$ has unique active column $j$ in that color, divide its change by $h_j$. This is exact for a linear map with correct structure. For nonlinear models constrain total step size, audit random mixed directions against predicted changes, and periodically compare isolated columns. For inconsistent rows split the color and expand support. An update that swaps two references invalidates the compressed observation even if the numeric residual barely changes.

### Reduction and elimination

Begin with physical modes such as common offset, radial expansion, linear taper and low-order section twist. Obtain subsequent modes from measured residuals and local spline bases. For local variables $l$ and shared variables $g$, solve the damped block equations by eliminating $l$ with the Schur complement $H_{gg}-H_{gl}H_{ll}^{-1}H_{lg}$. Factor small local blocks, retaining shared constraints. Use square-root QR or an iterative augmented system near singularity. Release omitted modes before declaring an entire family infeasible. A dense null basis can destroy sparsity. Color primitive driver columns before constraint reduction when individual probes are admissible.

### Cost model

Let $m$ be residual count, $s$ structural nonzeros, $k$ colors, $r$ reduced directions, $I$ outer iterations and $t$ inner Krylov iterations. Storage is $O(s+m+n)$ plus graph, geometry and factors. A sparse iteration costs $O(ts)$ for products, excluding preconditioning and constraints. Dense thin SVD costs $O(mn^2)$ for $m\ge n$. Coloring can generate $O(\sum_i d_i^2)$ conflicts for row degrees $d_i$. Use incidence lists for large groups.

Forward rebuilds cost $k$ probes, central $2k$, or $r$ directional probes for a separate reduced model. Add baseline, trials, failed updates, audits and final probes. With 1,000 controls and **assumed** 25 valid colors, a central refresh takes 50 instead of 2,000 probes. A dense row can make $k=n$. Total time is the sum of actual update and measurement times, plus setup and verification. Session reuse helps. No partial NX regeneration speedup is assumed.

## 14. Native feature families and their limits

### Sketches and datum geometry

Map a sketch point $u$ to $x=o+Eu$ in an orthonormal plane frame. Then $\delta x=\delta o+\omega\times Eu+E\delta u$. Fit its planar coordinates subject to coincidence, tangent, symmetry, dimension, projection and external constraints. For example equal length is $\|u_2-u_1\|^2-\|u_4-u_3\|^2=0$. Preserve arc orientation and incidence, detect zero lengths and compare solver freedom after editing. An out-of-plane bend cannot be an edit of a single planar sketch. In L1 change its driving dimensions. In L2 modify admissible construction geometry or existing spline definitions without silently relaxing relations.

For a datum plane $n^Tx=d$, the variation at fixed $x$ is $x^T(\omega\times n)-\delta d$. Use two tilt components and one offset. For an axis use two transverse translations and two tilts. An axial translation or spin is invisible to an unmarked infinite axis. If a plane is defined through three parents, edit those parents when authorized and non-collinear. Substituting an absolute plane breaks attachment behavior.

### Extrusion and revolution

A straight undrafted prism satisfies $X=C(s)+[a+t(b-a)]v$ for $0\le t\le1$. Differentiation adds $\delta C+[(1-t)\delta a+t\delta b]v+[a+t(b-a)]\delta v$. The section must translate consistently along a single direction and cap laws must match. Compare separated sections after transport. Barrel distortion and twist need additional freedoms. A face-limited termination retains its reference and must be differentiated through that face. A numerical depth changes design intent.

For a fixed-axis revolve, $X=o+z(s)e+r(s)e_r(\theta)$. Profile columns are $e$ and $e_r$, plus allowed changes of frame and sector endpoints. On full rings a common meridian requires radii independent of angle at a fixed axial station. Test angular range and Fourier residuals only on complete, correctly matched stations. A radial function with range $w$ has minimum constant-fit maximum radial error $w/2$. This bounds a labelled station, not arbitrary closest distance on a sloped meridian. Fit all adjoining profile arcs with their common endpoints and tangents.

### Boolean history

For a bijection $D$ on the whole construction domain, $D(A\setminus B)=D(A)\setminus D(B)$. The final boundary does not determine the deformation of hidden tools or buried material. Keep operation, order, target/tool roles and retention options. Re-evaluate intersection loops and component counts. Do not extrapolate a unique tool from the visible cut.

## 15. Holes, repeated details and blends

### Holes

A cylinder with line $(c,e)$, unit $e$, has implicit residual $\phi=\|(I-ee^T)(x-c)\|-R$. With $z=e^T(x-c)$ and radial unit $n$, its differential at fixed $x$ is

$$
\delta\phi=-n^T\delta c-z\,n^T\delta e-\delta R.
$$

Use two center and two tilt variables with $e^T\delta e=0$, and $\delta R=\delta D/2$. Center and tilt become correlated on a short observed depth. Center the axial coordinate, use both rims and constrain end faces, seat, thread, direction and drill law independently. A changing centerline curvature, varying radius or oval section cannot be represented by an ordinary straight constant-diameter hole. Recheck near-wall ligaments and exit identity after a through cut. Protect standard sizes when specified.

### Pattern and mirror constraints

For instances $x_j=o+R_e(\phi+j\alpha)(x_0-o)$, differentiate seed, center and axis together. The phase and pitch columns are $e\times(x_j-o)$ and $j$ times that vector. A full $N$-member closed pattern may enforce $\alpha=2\pi/N$. Do not treat pitch as independent in that case. Retain count, indexing, skips and orientation law. Pull target landmarks back by each inverse instance transform. With fixed transforms and a free common seed, feasibility within $\tau$ means the corresponding radius-$\tau$ balls intersect. Pairwise distances above $2\tau$ prove conflict. Smaller pairwise distances alone do not suffice in 3D.

A mirrored point obeys $x'=x-2n(n^Tx-d)$. Fit the source and shared mirror plane together and inspect transformed normals with the proper orientation. A unilateral detail change is unavailable under a fixed mirror. Treat pattern count, seed replacement or exploding a pattern as a separate structural change outside strict L1/L2.

### Blends and chamfers

A rolling-ball blend requires a common center locus $c=x_1+s_1Rn_1=x_2+s_2Rn_2$ on offset supports with fixed contact signs. Evaluate the center mismatch, radius variation and tangent-plane residuals along the chain. Recheck endpoints, setbacks, neighboring blends and chain membership. Near tangent intersections small support shifts can change the contact branch. Use a variable radius only when an editable law exists or an authorized definition edit supports it. For a straight chamfer solve the two setback distances or distance and angle, preserving their coupling and side order. A bowed transition generally leaves both families.

## 16. Freeform definitions and a local hybrid

### Splines, sweeps and lofts

For $X=\sum_i R_iP_i$ with fixed knots, homogeneous weights $w_i>0$ and normalized rational basis $R_i$, the derivative with respect to $P_i$ is $R_i I$ and that with respect to $\log w_i$ is $R_i(P_i-X)$. Fix a common weight gauge. Prefer fixed weights and the existing basis. Solve for allowed poles with second-difference penalties on displacement. Knot insertion can preserve a curve exactly while enriching subsequent motion, but changes its definition and may invalidate index-based references. Revalidate consumers. A through-point spline is controlled by its interpolation constraints, not generally by independently editable poles.

For a sweep $X(s,t)=c(t)+Q(t)A(t)u(s)$, differentiate the guide, transported frame, scale and section. Recover the native frame rule, twist law, spine, anchoring and end conditions. Parallel transport is a useful predictor only if consistent with regeneration. Test residuals after pulling sections back to their frames. A general change of section shape cannot follow from moving a rigid guide alone.

For lofts and Through Curve Mesh, jointly fit the existing section and guide curves. Preserve section sequence, orientation, seam anchors, coupling and continuity constraints. At each crossing enforce $C_i(s_{ij})=D_j(t_{ij})$ with ordered parameters. Linearization includes $C'_i\delta s_{ij}-D'_j\delta t_{ij}$. Near-parallel crossings are ill-conditioned. Native rebuilding or fairing can change the implied surface between guides. Acceptance concerns that final surface.

### Which patch should change?

Cluster persistent violations on the face adjacency graph. Add whole trim loops and a collar where normal continuity requires it. For a candidate patch $P$ at history position $k$ let $B(P,k)$ be its set of crossing reference consumers. Minimize a documented combination of changed area, new supports, distinct exposed consumers, weak rebindings and estimated verification cost. Prohibit crossing a protected reference with no verified continuation. Count overlapping consumers once. Compare L2 guide changes first. Keep a Pareto list where priorities are unspecified.

A terminal correction minimizes exposure to later features but can mask earlier motion. An upstream correction may preserve true followers at increased reference risk. Evaluate both on the reopened model. A single sheet that covers most of a tree can leave all old nodes visible yet remove their engineering effect. Disclose its override footprint.

## 17. Watertight replacement and downstream survival

### Interface contract

Use the accepted native neighborhood as the patch boundary. Do not insert the entire target into a parent state that predates holes and cuts. Reconstruct the underlying support across later cuts only where defined and supported by data. Otherwise prefer a terminal edit or declare that insertion unsupported. Solve for a shared vertex/edge skeleton $C_e$ and oriented pcurves $q_{ef}$, including both uses at a periodic seam. Require for each use

$$
\sup_t\|S_f(q_{ef}(t))-C_e(t)\|\le\epsilon_{ef}.
$$

For adjacent traces $T_1,T_2$ the triangle inequality gives $\|T_1-T_2\|\le\epsilon_1+\epsilon_2$. If the fixed traces violate this, moving the edge alone cannot close the gap. Fix the outside trace where possible, grade budgets toward corners and thin clearances, reconstruct outer and inner wires and retain degenerate uses. Impose common tangent planes where specified and test orientation, nonzero regular Jacobian and fold/self-intersection margins independently.

For a common rational span with trace $X/W$ and edge $Y/w$, put $R=Xw-YW$ and $D=Ww$. On a common Bernstein basis, $D_j>0$ and $\|R_j\|\le\epsilon D_j$ imply the bound by nonnegativity and partition of unity. Exact identity requires zero residual polynomial. Failure of this sufficient test warrants subdivision or an alternative enclosure. Nonrational analytic trims need separate bounds. Report 39 uses span bounds including Chebyshev evaluations. Preserve the distinction between an exact trace and a bounded kernel assembly [11, 12].

### NX transaction

1. Validate a scratch history prefix. Try native guide edits first, then a selected replacement with a support extending beyond anticipated intersections. Check extension margins over the permitted edit envelope. Do not assume Report 40's 10% extension always works.
2. At a permitted insertion position, map each affected section, edge chain, datum and collector by semantic role. Keep a selection rule when its resolved domain still means the same thing. Rebind only an allowed unique equivalent. Test regeneration, material side and scope after each affected group.
3. Re-run the complete suffix including nominally unaffected dependents. Compare boundaries and pcurves after native readback where available. Exercise upstream drivers through the new support. Roll back on ambiguity, broken links, invalid geometry or changed protected response. If a consumer must be recreated, record its identity loss. Never equate successful sewing with retained editability.

## 18. Topological correspondence across four states

### Preserve lineage, then test it geometrically

Maintain relations from the original NX state $O$ to the aligned hot reference $R$, from $R$ to Mode 3 target $T$, from $O$ through accepted regenerations $G_k$, and finally to the reopened $G_f$. Close the loop by comparing $G_f$ independently with $T$. Carry evidence on each link. An original STEP index is not a persistent NX name. At import track transformed occurrences, healed edges, split seams and missing regions explicitly.

Use owner and contributing features, input role, selection rule, seed and instance, incident support groups, oriented loops, material side, convexity, curvature and transported interior anchors. NX tags are session-local evidence. Handle resolution and journal identifiers are hints. A resolved identifier can still denote the wrong engineering role. Kripac [8] motivates explicit history-based mappings. Virtual topology in [2] motivates comparing unions independently of partition.

### Assignment

Reject incompatible part, body, side and protected-role candidates. For each remaining pair use a dimensionless cost combining trimmed bidirectional anchor distance, normal discrepancy, uncovered area or length, adjacency disagreement and lineage penalties. Compare adjacent matched loops, including cyclic shift and reversal. Allow unmatched mass with explicit penalties. Solve a sparse transport or min-cost flow on samples with normalized area or length weights. Use geometry-aware transport weights if areas change. Add adjacency by iterating local costs or solving small ambiguous subgraphs jointly. Review competitors within geometric uncertainty. A low cost without a separation margin cannot establish uniqueness.

- **Split.** Require the union of descendants to cover the old role and conversely, with consistent exterior loops. A chain collector may accept the union. A dimension to one edge requires a unique continued edge.
- **Merge or disappearance.** Preserve distinct semantic subdomains on a merged support for observation. A vanished referenced edge cannot be restored by a virtual label. Require an approved equivalent datum or stop. Do not attach it to the closest new edge.
- **Periodic surfaces.** Lift angles to an unwrapped chart relative to an anchor. Match modulo period, keep the seam's two oriented uses and compare winding. Use 3D anchors near poles.
- **Changing fillets.** Track supporting pair, contact rails, convexity, endpoint roles and chain extent. A branch change or failing fillet ends the local derivative model. Roll back, bracket the event and re-evaluate allowed branches separately.

For symmetric holes the geometry may admit several permutations. Use a functional seed and handed order. If ambiguity remains, report an equivalence class and withhold specific identity credit. A regenerated rule that silently expands onto an adjacent chain fails even if the surface distance passes.

## 19. Optimization policy

### Continuous steps

Use an outer trust region with a constrained Gauss–Newton model on the currently matched observations [15]. At a feasible point solve, schematically,

$$
\min_z \tfrac12\|Az-d\|^2+\tfrac{\lambda}{2}\|L(x+Zz)\|^2+\tfrac{\mu}{2}\|z\|^2,
\qquad \|z\|\le\Delta .
$$

Include linearized manufacturing, protected-output, range and active distance constraints. When far from the target, first minimize maximum normalized violation with elastic slacks only on recoverable target rows. Reach feasibility before minimizing unnecessary change. Treat hard native validity, unauthorized edits and protected references as nonnegotiable. Use a filter on violation and cost. If the current state violates a supplied final manufacturing constraint, any provisional violation remains in scratch and must be eliminated.

- **Gauss–Newton** is efficient near a good fit on a stable branch. Low rank needs scaling and factorization safeguards.
- **Levenberg–Marquardt** damping controls weak modes. The algorithmic damping $\mu$ changes with model quality. The design prior $\lambda$ is independent. Damping alone cannot enforce clearance or maximum error.
- **Trust regions** permit rejection after real regeneration. Compare actual to predicted merit reduction on identical rows. Shrink after failure or poor agreement, enlarge after reliable boundary steps. Refresh correspondences and the active set before accepting a milestone.
- **SQP** is appropriate for interacting nonlinear inequalities, signed clearances and active functional limits. Use a Gauss–Newton objective approximation or safeguarded quasi-Newton Lagrangian model. Diagnose infeasible constraint linearizations before shrinking indefinitely.
- **Block coordinates** reduce evaluation cost for weakly coupled subtrees. Alternate shared datums and profiles, dependent sections, patterns, then blends. Reopen earlier blocks and finish with a coupled solve. A permanently frozen prefix can make a reachable target appear impossible.
- **Derivative-free search** belongs on small, explicitly allowed discrete choices or nonsmooth local blocks. Enumerate low-cardinality branch alternatives, poll feasible directions and cache failures. Avoid global stochastic search over thousands of drivers.

Continuation can interpolate target landmarks or ramp desired offsets. Use intermediate shapes only as guidance. A straight interpolation of two valid boundaries can self-intersect. Final acceptance always uses the original frozen target. Stop on verified feasibility, a scoped exclusion, a resolution floor or a declared call budget. Log which condition fired.

## 20. Proposed end-to-end algorithm

The following pseudocode uses neutral operations. Names in this block are specifications, not NXOpen methods.

```text
INPUT  native revision O, validated Mode 3 target T, policy P
freeze target, frame, node masks, tolerances and verification set
open isolated copy of O with declared dependencies
H0, G0 = snapshot after baseline update and clean reopen
require agreement with hot reference and baseline role checks
inventory usable edits, protected outputs and opaque dependencies
build correspondence O <-> reference <-> T
for level in [drivers, in-place definitions, local hybrid]:
    propose allowed edits from remaining witnesses and their consumers
    for each prioritized branch within the declared budget:
        restore a verified checkpoint and match by lineage
        repeat while progress and calls remain:
            form labelled two-way residuals and hard violations
            test exact family invariants and scoped lower bounds
            if proven excluded: record domain and witness, break
            if trial meets working limits:
                save a separate candidate and validate after reopen
                if all gates pass: retain its costs and responses, break
                if a geometric counterexample exists: add its rows
                otherwise record failing relation, revisit branch or stop
            refresh or audit the scaled derivative and rank
            solve bounded feasibility or improvement subproblem
            set undo mark, apply one batch, update, inspect alerts
            if failed or protected semantics changed:
                rollback, verify restoration, restrict or stop branch
            else if topology or active selection changed:
                isolate event, test legal rematch in scratch
                rollback or accept new verified state and reset model
            else:
                compare actual and predicted reduction
                accept and update secants, or restore and shrink
        archive best feasible and unresolved regions separately
    if independently verified candidates exist: select by policy and exit
return selected native copy with evidence, or original Mode 3 result
```

### Transaction invariants

An accepted state includes shape, graph, reference bindings, solver status, explicit tolerances and revision. A cached evaluation is keyed by all of those plus parameter values, configuration, NX build, target and measurement plan. After an exception NX may already have rolled back. Inspect the mark and state before any further undo. If restoration is uncertain, discard the process and reload the checkpoint. Never save probes into the deliverable. Publish only an independently checked copy. Preserve an existing destination on failure.

## 21. What NXOpen 2506 exposes

**Evidence level.** Examined `NXOpen.xml` and `NXOpen.UF.xml` in `C:\Program Files\Siemens\NX2506\NXBIN\managed`. The installed managed NXOpen DLL reports file version 2506.0.0.0. Cross-checked signatures by metadata reflection on the corresponding `managed_core` assemblies. Appendix A lists the observed members. This establishes a managed API surface. It does not establish Python parity, license entitlement, successful editing for every legacy variant, or runtime behavior on a particular part. Report 40 supplies limited, separate runtime evidence for export.

### Read and edit boundaries

**Features.** `FeatureCollection.GetFeatures()` can include non-browsable features and has no stable order. `GetParents()` and `GetAllChildren()` refer to immediate links. Recurse to obtain descendants. The XML warns that `GetChildren()` can miss Boolean or body-modifying children. Reconcile both directions with target/tool collectors and created entities. `GetExpressions()` returns expressions created by a feature, without significant ordering. Inspect the whole part expression collection and uses as well. Suppression is readable and controllable. Keep initial states fixed.

**Sketches.** Use `SketchFeature.Sketch`. The unfiltered combination is `Sketch.ConstraintClass.Any` with `Sketch.ConstraintType.NoCon`. Read geometry, constraint arguments, included parents and dimension state. `GetStatus` also reports remaining freedoms. `EditSplinePoles` takes existing xyzw groups, `EditSplineDefiningPoints` existing xyz groups. Neither call changes counts or knots. There is no demonstrated extraction of every internal solver equation, branch or derivative.

**Expressions.** Reverse `GetReferencingExpressions()` into input-to-consumer arcs. Capture formulas and owning part. Use `EditExpression` or `EditExpressionWithUnits` on the owning collection. The documentation warns that editing via a different owner can create an expression. Check owner, unit, formula and count after every trial. Preserve all derived definitions and locked or measurement outputs. The legacy `EditWithUnits` is discouraged by the XML.

**References.** `SectionData` and `ScCollector` expose rules. Inspect actual resolved members separately. Replacing rules changes semantics unless equivalence is proved. `NXObject.FindObject` is journal-oriented and its documentation generally discourages handwritten reliance. UF handle conversion exists. No unconditional identity guarantee across split, merge, deletion or copy was found. Freeze unresolved protected references.

## 22. Native editing and regeneration limits

### Builder routes

The managed factories in Appendix A accept existing objects for supported families. A null argument can mean creation for some builders. Never use a null fallback during an in-place edit. Distinguish writable properties from read-only handles to mutable child objects. For example, the simple hole diameter property returns an expression. Resolve its controlling formula before editing. The projection direction returns an options object. Hole position returns a section. Neither is a universal writable vector.

Read extrusion and revolution sections, limits, axis or direction. Read blend chain collectors and radius expressions, chamfer offsets, plane parents and axis method. Preserve the pattern service, seed list and mirror support. Use the Boolean collector-aware route when appropriate. The old `FeatureCollection.CreateSweptBuilder` and `CreateThroughCurvesBuilder` were deprecated in NX 2412. The installed alternatives are on `FeatureCollection.FreeformSurfaceCollection`, with names ending in `Builder1`. Through Curve Mesh has its own factory. Studio Spline exposes constraints and knot information. Do not infer arbitrary stored face-net editing from a spline-curve builder.

### Transaction and runtime qualification

Set an undo mark. For an edit requiring rollback, qualify `StartEditWithRollbackManager`, its update and stop lifecycle and cleanup on a fixture. Validate and commit the relevant builder, then destroy it even on failure. Inspect the returned feature and compare identity. `Update.DoUpdate` updates the session and may throw and roll back. Check the error list, feature errors, warnings and out-of-date status. Do not equate an ordinary dirty update with a forced whole-part rebuild. `UFModl.UpdateAllFeatures()` is an installed wrapper for the full-update candidate. Establish its actual scope and failure behavior on fixtures, including suppressed and linked features, before claiming complete regeneration. Avoid internal `Update.UpdateModel`.

`ReorderFeature` exists. Successful reorder at an arbitrary history position is unproven. `ReplaceFaceBuilder` exposes target and replacement collectors. Its licensing includes synchronous modeling requirements. Swept editing lists a freeform license. Query capabilities per session and per feature variant. Unsupported direct edits, inaccessible formulas, interpart dependencies and opaque user features must remain explicit limitations.

For verification, inspect save status, close and reopen with load status and perform the full check again. Preserve exact exception codes and diagnostics. Batch automation must operate on copies isolated from live collaborators. For managed data require an authorized revision workflow. No universal safe extraction or editing of every native history was established.

## 23. Independent geometric verification

### Acceptance sequence

1. Establish baseline validity and association with the hot reference. Check the frozen Mode 3 result, strict criteria, excluded zones, inherited contacts, STEP readback and any local warnings. An unresolved target issue remains visible even if a new native fit seems smoother.
2. Regenerate the edited part. Inspect affected and unaffected features, sketches, bodies, solid/sheet roles, tolerance, area, volume, orientation, connectivity and unintended material. Run NX geometry checks, then save to a new path, inspect save status, close and load into a clean session with the same dependencies. Force the qualified full update, check warnings and compare with pre-save state.
3. Independently interrogate reopened NX and the target in both directions. Measure target points in NX and native points against the original target with OpenCascade, using fresh samples, trim-aware projections and non-overlapping validation data. Recheck suspicious whole-body minima face by face. Report 40 and `nx_journal/measure.py` identify local minima and misleading integral checks.
4. Check a neutral readback independently with `validation/strict.py` and applicable STEP checks in `validation/roundtrip.py`. Include absolute self-intersection, shell and containment checks as appropriate. A relative S4 check can exclude inherited contacts. Explicitly account for them. Preserve the Mode 3 predicate. Assess legitimate splits between native and target separately from topology stability during export.

### Continuous upper and lower bounds

For a trimmed source cell $C$ covered by a ball of radius $r_C$ about an actual source point $x_C$, obtain $l_C\le d(x_C,B)\le u_C$. Distance to a closed set is 1-Lipschitz, hence

$$
\max_C l_C\le\sup_{x\in A}d(x,B)\le\max_C(u_C+r_C).
$$

Use rational control hulls after subdivision or derivative bounds on full parameter boxes, including every boundary, seam and singular cell. Cull only proven exterior trim cells. A verified point on the opposite trimmed face gives an upper bound. Lower bounds require enclosing all plausible nearest regions, for example by branch-and-bound over boxes. An approximate closest point alone cannot prove failure. Refine cells straddling the threshold. Repeat in reverse, charge proxy and arithmetic error and retain witnesses.

An alternative uses bounded-error mesh distance [16] plus proven two-way tessellation envelopes. Dense samples alone establish no upper bound. If only the exchanged geometry has a bound, qualify it as such. The native comparison remains measured unless the exchange or native enclosure is justified. Under a strict global requirement, unresolved coverage blocks verified status.

## 24. Measuring retained behavior

Fix denominators on the original snapshot before searching. For objects of kind $K$, let $W_K$ be total declared weight, $P_K$ verified preserved weight, $U_K$ unknown weight. Report $[P_K/W_K,(P_K+U_K)/W_K]$, raw counts, failed objects and scope. An empty denominator is inapplicable. List suppressed and internal features separately. Show both uniform and policy weights. No score compensates for a failed hard requirement.

- **Identity.** Require continuous source lineage with the same feature kind, role and expected active state. A recreated equivalent receives zero identity credit. Report retained active effect separately from identity.
- **Dependencies.** Match directed typed operand roles, formula uses, selection rules and reference resolutions. Report preserved original edges divided by original edges and by final edges, plus added, removed and rebound edges. Distinguish exact rule retention from approved equivalent behavior.
- **Sketch constraints.** Match type, ordered geometry and subentity roles, driving state and expression relation. Compare degrees of freedom, branch and solver status. A deleted relation replaced by a fixed coordinate fails even if the shape agrees.
- **Editability.** Report drivers tested over original eligible drivers, those passing over tested, and those passing over eligible. Mark dormant, opaque, one-sided and untested separately. Also report effective rank of paired response measurements and newly lost modes.
- **Intent.** Define signed tests for declared relationships, for example shared bolt-circle motion, datum tracking, pitch equality, wall ordering or fixed interface diameter. Give each invariant its own tolerance and maximum violation. Undocumented designer intent is unknowable.
- **Regeneration.** Count fully successful affected descendants over expected active descendants, before and after reopen and across perturbations. Track external consumers separately. A clean part with untested assemblies has part-only coverage.
- **Geometry.** Report both directional maxima or enclosures, location, area-weighted RMS and P99, protected zones, node error, angular changes, gaps, contacts and uncertainty.
- **Cost.** Report update calls, failed probes, cache hits, colors, numerical rank, wall time by stage, peak memory, session count and license use. Report hybrid area share and exposed consumers.

Example with unit weights. A part with 100 original features, 98 verified identities, one replaced and one ambiguous has 98–99% identity coverage. If 18 of 20 eligible drivers are tested and two are ineffective, the demonstrated editability is 16/20, despite 16/18 conditional success. One failed protected driver vetoes acceptance.

## 25. Perturbation tests on the reopened copy

### A causal test of editability

For each originally editable driver $j$, define response witnesses $m_j$ for the intended feature, its dependent operations and protected non-followers. Include intermediate entities where observable and always include the final body. Capture a reference response on the hot part, then use feasible signed perturbations around the cold result. Compare semantic relationships, not necessarily identical derivatives at different operating points.

Choose $h$ large enough that the predicted response exceeds repeatability and readback noise, smaller than available domain and event margins. Try two scales. If one direction is legitimately limited, document one-sided evidence. A fixed percentage fails for zero, tiny, angular and catalog dimensions. Where a coordinate cannot move independently perturb a feasible combination and credit that independent mode only.

$$
R_j(h)=\frac{m_j(p+h e_j)-m_j(p-h e_j)}{2h}.
$$

Require successful propagation through the entire suffix, a response distinguishable from noise in the expected channels, compliance with known invariants and no forbidden effects. Compare $R_j(h)$ and $R_j(h/2)$ for branch stability. A true nonlinear stationary point may have zero derivative. Inspect finite changes and second differences before classifying a control as dead. The perturbed design need not coincide with the cold target. Require the restored result to do so.

### A concrete canary

For a radial bolt-circle driver $R_b$, let $c_k=o+R_b e_k$. A change of $h$ should give $(c_k^+-c_k)\cdot e_k=h$, zero tangential motion and unchanged bore diameters, unless the native formula says otherwise. Test all instance identities and hole exits. For a plane offset, check that a pocket with a depth relative to that plane follows it. A replacement support fixed in space may let the tree solve while the resulting wall stays still. That driver has lost effective control.

Perform coupled perturbations of shared parents, limiting walls and pattern/seed pairs. Use perturb–undo–reopen and edit–save–reopen on expendable copies, comparing parameters, relations, residuals and bodies against the checkpoint. Repeat in reversed order for suspected path dependence. Do not mutate the accepted file. A time-limited sample establishes coverage only for tested modes. Claim complete retained editability only for the declared envelope and tests, never for arbitrary future edits.

## 26. Architecture and staged qualification

### Optional adapter boundary

Maintain the current Mode 3 job, result and export paths. A separate opt-in service consumes an immutable target bundle, native revision reference and policy. Keep `reshape.feature_history` version 2 as the recognized replay recipe. Define a separate versioned native-history snapshot and edit transaction log. A recipe lacks the original identifiers, constraints and behavioral observations needed here.

The neutral representation contains typed records for feature, local coordinate system, sketch entity, constraint arguments, expression and unit, material state, selection recipe, role anchor, configuration, dependency, admissible edit and evidence. Each has a stable run-local key, origin revision, scope, confidence and optional opaque adapter token. Preserve the native formula verbatim along with a parsed neutral subset when possible. Store normalized mm and radians plus original units and conversion. The current recipe uses degrees. Require explicit conversion. Opaque tokens never become kernel pointers in the core.

The core owns observations, matching, optimization, witnesses, numerical limits and reporting. A session worker owns licensed handles, transactions, snapshots, batch edits, regeneration, geometry queries, diagnostics, save/reopen and rollback. Capability negotiation is per operation and variant. Reuse isolation and timeout ideas from `nx_batch.py`. Add a session protocol for repeated trials, checkpointing and crash recovery. A future CATIA worker maps its own parameters, relations and selection semantics to the same contract, returning unsupported where necessary. No NX imports or licenses are required to run ordinary Mode 3.

### Roadmap with exit conditions

1. **Read-only baseline.** Snapshot a small family of known parts. Reopen, resolve links, catch reordered arrays and identify opaque references. Exit when an unchanged model has no unexplained graph or geometry differences.
2. **L1 controls.** Qualify expressions, datums, sketches, revolutions, prismatic cuts, patterns and blends. Recover manufactured targets with full response checks and reject protected changes. Establish a dense finite-difference reference on tiny fixtures.
3. **Efficient inverse solve.** Add analytic predictors, compression, rank tests, trust management and conflict witnesses. Require agreement with uncompressed control probes. Measure real update savings.
4. **L2 definitions.** Qualify one curve and section family at a time. Require same feature identity, crossing consistency and downstream tests. Reject ambiguous remapping.
5. **L3 bounded repair.** Start with the terminal prism case, then a single upstream replacement and one dependent hole. Require interface bounds, readback and perturbation evidence. Extend to multiple patches only after these pass.
6. **Wider qualification.** Add industrial, multi-body and interpart cases, compare independent evaluators and exercise a second adapter. Keep unsupported cases explicit.

## 27. Proposed verification cases

Use two complementary tracks. In the first, generate known admissible changes in a scratch native model, compare directly with that exact test target, then supply corresponding sampled fields to Mode 3 and measure the separate target-generation discrepancy. In the second, construct fields violating a named family invariant. Production runs always fit the actual frozen Mode 3 target. Recheck any analytic witness on that realized target. All outcomes below are hypotheses or required tests.

- **Disk and shaft.** Move a meridional station with a protected bore, then bend the shaft centerline. Check L1 recovery in the first case and loss of straight-axis representability in the second. Probe a hub dimension and the following rim blend.
- **Cover plate.** Apply coning, then circumferential waviness. Check a revolved profile against separate axial and radial landmarks, opposing skins and hole seats. A protected flat interface may conflict with the target.
- **Case and retainer ring.** Combine ovality with split-gap changes. Use section 11 only on complete labelled sections. For the split ring check opening endpoints, handedness, periodic seam and minimum clearance separately.
- **Patterned flange.** Retain the master pitch expression, skip one instance, then impose unequal radial shifts. Test pulled-back ball feasibility, incorrect seed permutation, Boolean tool identity and downstream chain selection.
- **Compressor and turbine blades.** Apply known section twist, then localized camber and cooling-exit distortion. Compare editable guides, end slopes, root support, leading/trailing edges, thin webs and all exits. A visually smooth loft can fail locally.
- **Thin housing.** Deflect the inner skin near a rib. Introduce a nearest-wall swap and a missed sliver. Require signed wall pairs, critical thickness and independent intersection checks.
- **Non-turbine freeform part.** Use a pump volute or molded enclosure with loft, mirror, datum-driven boss and Boolean pocket. Exercise a moving guide, a disappearing blend and a replacement that masks the boss height.
- **Negative controls.** Test a history-free solid, locked spreadsheet input, missing external reference, changed units, singular sketch, wrong displacement frame, rollback failure and saved-copy drift. Require explicit refusals or unknowns.

Compare driver-only fitting, enriched definitions and local hybrids on identical targets. Ablate semantic matching, dual screening, grouped derivatives and suffix probes separately. Measure false acceptance of planted defects, unnecessary escalation, exposed consumers and update calls. A reduction in calls at the expense of undetected reference drift is a failure. The strongest early result would be correct discrimination among the three flange cases in section 1.

## 28. Worked decision for a six-hole flange

Consider a fixture with a master datum, a revolved blank, a bore, a through-hole, a six-instance pattern and an edge blend. Fix the axis and angular seed. The sketch defines bolt radius $R_b=R_o-e$, where $R_o$ is outside radius and $e$ is a protected edge offset. A diameter $D_h$ controls all six holes. A selected radial datum points at instance zero. The examples below are algebraic predictions for idealized measurements, independent of any NX trial.

### Recovery

Take observations in mm of outer radius change, six radial center changes and six hole radius changes. For $z=(\delta R_o,\delta D_h)$ the columns of $A$ are seven ones followed by six zeros, and seven zeros followed by six halves. Thus $A^TA=\operatorname{diag}(7,1.5)$. A requested common radial shift of 0.18 mm and hole-radius increase of 0.03 mm produces the exact edit $(0.18,0.06)$ mm. The offset formula is unchanged. If $R_o$ is locked, the radial shift is unavailable. Modifying $e$ would violate protection. The distal blend and part validity still need regeneration.

### A conflict with apparently good fit

Keep the common growth and superpose $(0.12,-0.12,0.12,-0.12,0.12,-0.12)$ mm on the six radial centers. The vector sums to zero and lies orthogonal to both columns. Equal-weight least squares returns the previous edit. The 13-row RMS is $\sqrt{6(0.12)^2/13}=0.08152$ mm, while any common shift misses at least one center by 0.12 mm. A pair of opposite residual signs gives a dual bound of 1.2 for a 0.10 mm center tolerance. This is a labelled center requirement. To transfer it to wall distance, verify equal-radius separated bore sections, fixed labels and absence of competing faces. Otherwise keep it as a functional conflict.

### A perfect fit with incorrect meaning

Rotate the resolved seed assignment by one pitch on an otherwise symmetric blank. The unlabelled boundary can have zero Hausdorff error and all six radii can match. The selected datum now points 60 degrees away from its specified instance. Reject the result by selection lineage or a perturbation of the affected consumer. If no distinguishing information exists, the seed is unidentifiable. Report the sixfold ambiguity.

The proposed first qualification should reproduce all three decisions and one rollback failure before moving to blades. The first case establishes recovery, the second checks principled refusal, and the third tests silent reference drift.

## 29. A testable rule for choosing additional freedom

### Score what cannot already be done

Let $A$ include all usable L1 directions on the current smooth branch. Let $B_k$ predict the effect of candidate definition change $k$ on the **same final** weighted observations. Write $P=AA^\dagger$, $r_\perp=(I-P)d$ and $Q_k=(I-P)B_k$. At fixed $u$, minimizing over the old controls leaves $\|r_\perp-Q_ku\|^2$. With a positive quadratic cost $\lambda\|u\|^2$, the predicted reduction in regularized squared error is

$$
g_k=r_\perp^T Q_k(Q_k^T Q_k+\lambda I)^{-1}Q_k^T r_\perp.
$$

Thus adding a duplicate radial parameter offers zero new reach. A two-lobe spline mode aligned with the residual can offer nearly its full squared energy. This formula assumes unconstrained old directions, fixed weights and a stable branch. For active bounds recompute the constrained subproblem with and without $k$. Duplicated directions may then help. A zero derivative at an event still calls for a finite trial.

### Screen by the worst error first

Suppose a section 10 witness gives a verified lower bound $L_v>1$. An additional block $B_k$ in the same normalized **maximum-error** rows, with $\|u\|\le M_k$, can reduce that witness by at most $M_k\|B_k^Tv\|_2$ plus an allowance for changes in the remainder. This follows by the support function of the added ball. For independent blocks add those upper bounds. If the sum is smaller than $L_v-1$ even after allowing uncertainty, that combination cannot resolve this witness in the stated domain. A branch or reference change voids the screen until re-established.

For the bore's two extreme observations, a second constant offset cannot affect $v$. An adjustable harmonic of at most 0.015 mm can reduce 0.12 mm to no less than 0.105 mm. At least 0.020 mm is necessary to meet 0.10 mm. This does not authorize erasing the remaining ovality. A separate harmonic fidelity requirement may demand much more.

### Rank survivors by verified consequences

Use active maximum-error relief first, then $g_k$ and exposure of the union of downstream consumers. Report predicted relief, changed reference roles and measured relief side by side. Recompute after each accepted addition because candidate subspaces overlap. Compare against ranking by raw residual energy and against terminal-only repair on section 27 fixtures. The research hypothesis is fewer needless interventions at equal accuracy and equal or better tested driver coverage. This claim remains unmeasured.

## 30. Sources and reproducibility

The links below identify technical antecedents. The project findings are keyed to sections 2–3 and the installed API audit to sections 21–22. The examples and proposed decision tests are derivations in this report.

[1] Gaun, Bestle & Huppertz (2014). [Hot-to-Cold CAD Geometry Transformation of Aero Engine Parts Based on B-Spline Morphing](https://doi.org/10.1115/GT2014-26683). ASME Turbo Expo. Local full text `references/Papers2/10-gaun2014.pdf`, especially sections 2–6.

[2] Lecallard, Robinson & Marques (2021). [Mesh and Geometry Manipulation for Optimization and Inverse Design](https://doi.org/10.2514/6.2021-1901). AIAA SciTech, section II and inverse-design workflow.

[3] Agarwal et al. (2018). [Parametric design velocity computation for CAD-based design optimization using adjoint methods](https://doi.org/10.1007/s00366-017-0534-x). Engineering with Computers 34.

[4] Agarwal et al. [Enhancing CAD-based shape optimisation by automatically updating the CAD model’s parameterisation](https://doi.org/10.1007/s00158-018-2152-7). Structural and Multidisciplinary Optimization.

[5] Shah et al. (2019). [Towards the fitting of parametric 2D sketches and 3D CAD models to point clouds of digitized assemblies for Reverse Engineering](https://doi.org/10.2312/egp.20191044). Eurographics poster.

[6] Cascaval et al. (2022). [Differentiable 3D CAD Programs for Bidirectional Editing](https://doi.org/10.1111/cgf.14476). Computer Graphics Forum 41(2).

[7] Zou, Feng & Gao (2023). [Variational Direct Modeling](https://doi.org/10.1016/j.cad.2022.103465). Computer-Aided Design 157.

[8] Kripac (1997). [A mechanism for persistently naming topological entities in history-based parametric solid models](https://doi.org/10.1016/S0010-4485(96)00040-1). Computer-Aided Design.

[9] Pottmann & Leopoldseder (2003). [A concept for parametric surface fitting which avoids the parametrization problem](https://doi.org/10.1016/S0167-8396(03)00078-5). Computer Aided Geometric Design.

[10] Banovic et al. (2018). [Algorithmic differentiation of the Open CASCADE Technology CAD kernel and its coupling with an adjoint CFD solver](https://doi.org/10.1080/10556788.2018.1431235).

[11] Urick et al. (2019). [Watertight Boolean operations](https://doi.org/10.1016/j.cad.2019.05.034). Gap-free spline construction and editable solids.

[12] Marussig & Hughes. [A review of trimming in isogeometric analysis](https://doi.org/10.1007/s11831-017-9220-9). Representation and exchange limitations.

[13] Curtis, Powell & Reid (1974). [On the estimation of sparse Jacobian matrices](https://doi.org/10.1093/imamat/13.1.117).

[14] Broyden (1965). [A class of methods for solving nonlinear simultaneous equations](https://doi.org/10.1090/S0025-5718-1965-0198670-6).

[15] Nocedal & Wright (2006). [Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5), second edition.

[16] CGAL. [Polygon Mesh Processing, distance functions](https://doc.cgal.org/latest/Polygon_mesh_processing/group__PMP__distance__grp.html). Mesh-level bounded Hausdorff distance.

## A1. Feature inventory and factories

Selected NX 2506 managed metadata. Owners are relative to NXOpen. For readability, signatures omit common namespace qualifiers. ByRef is a managed reference parameter, [r] a getter and [rw] a getter and setter. These are reflected signatures, not journal syntax. Read-only objects may expose editable children.

```text
Features.FeatureCollection
  ExtrudeBuilder CreateExtrudeBuilder(Feature)
  RevolveBuilder CreateRevolveBuilder(Feature)
  DatumAxisBuilder CreateDatumAxisBuilder(Feature)
  DatumPlaneBuilder CreateDatumPlaneBuilder(Feature)
  ChamferBuilder CreateChamferBuilder(Feature)
  EdgeBlendBuilder CreateEdgeBlendBuilder(Feature)
  Feature[] GetFeatures()
  BooleanBuilder CreateBooleanBuilder(BooleanFeature)
  BooleanBuilder CreateBooleanBuilderUsingCollector(BooleanFeature)
  MirrorFeatureBuilder CreateMirrorFeatureBuilder(Feature)
  ThroughCurveMeshBuilder CreateThroughCurveMeshBuilder(Feature)
  ReplaceFaceBuilder CreateReplaceFaceBuilder(Feature)
  HolePackageBuilder CreateHolePackageBuilder(HolePackage)
  Void ReorderFeature(Feature[], Feature, ReorderType)
  PatternFeatureBuilder CreatePatternFeatureBuilder(Feature)
  StudioSplineBuilderEx CreateStudioSplineBuilderEx(NXObject)
  Feature[] GetAssociatedFeaturesOfFace(Face)
  Feature[] GetParentFeaturesOfEdge(Edge)
  Feature[] GetAssociatedFeaturesOfEdge(Edge)
  EditWithRollbackManager StartEditWithRollbackManager(Feature, UndoMarkId)
  FreeformSurfaceCollection FreeformSurfaceCollection [r]

Features.FreeformSurfaceCollection
  SweptBuilder1 CreateSweptBuilder1(Swept)
  ThroughCurvesBuilder1 CreateThroughCurvesBuilder1(Feature)

Features.Feature
  Expression[] GetExpressions()
  Body[] GetBodies()
  Face[] GetFaces()
  Edge[] GetEdges()
  Feature[] GetParents()
  Feature[] GetAllChildren()
  Void Suppress()
  Void Unsuppress()
  String[] GetFeatureErrorMessages()
  String[] GetFeatureWarningMessages()
  Section[] GetSections()
  Boolean IsOutOfDate()
  Boolean IsAssociative()
  String FeatureType [r]
  Boolean IsInternal [r]
  Boolean Suppressed [r]
  Int32 Timestamp [r]

Features.EditWithRollbackManager
  Void UpdateFeature(Boolean)
  Void Stop()
  Void Destroy()
```

## A2. Sketch, expression and solid controls

Check role, units, parent scope and actual editability before changing a value. The following entries expose observation or editing routes, subject to licensing and the specific feature definition.

```text
Features.SketchFeature
  Sketch Sketch [r]

Sketch
  Void LocalUpdate()
  Status GetStatus(Int32 ByRef)
  SketchConstraint[] GetAllConstraintsOfType(ConstraintClass, ConstraintType)
  Expression[] GetAllExpressions()
  NXObject[] GetAllGeometry()
  Void EditSplinePoles(Spline, Double[])
  Void EditSplineDefiningPoints(Spline, Double[])
  NXObject GetParentOfIncludedGeometry(SmartObject)

SketchGeometricConstraint
  ConstraintGeometry[] GetGeometry()

SketchDimensionalConstraint
  DimensionGeometry[] GetDimensionGeometry()
  Expression AssociatedExpression [r]
  DimensionStateType DimensionState [r]

SketchConstraint
  ConstraintType ConstraintType [r]

Expression
  String GetFormula()
  Boolean GetPersistentlyLocked()
  Feature[] GetUsingFeatures()
  Feature GetOwningFeature()
  Expression[] GetReferencingExpressions()
  Boolean IsInterpartExpression [r]
  Boolean IsMeasurementExpression [r]
  Boolean IsNoEdit [rw]
  Boolean IsRightHandSideLockedFromEdit [r]
  Boolean IsUserLocked [rw]
  Unit Units [rw]

ExpressionCollection
  Void EditExpression(Expression, String)
  Void EditExpressionWithUnits(Expression, Unit, String)

Features.ExtrudeBuilder
  GeometricUtilities.BooleanOperation BooleanOperation [r]
  Direction Direction [rw]
  GeometricUtilities.Limits Limits [r]
  Section Section [rw]

Features.RevolveBuilder
  Axis Axis [rw]
  GeometricUtilities.Limits Limits [r]
  Section Section [rw]

Features.HolePackageBuilder
  Expression GeneralSimpleHoleDepth [r]
  Expression GeneralSimpleHoleDiameter [r]
  Section HolePosition [r]
  GeometricUtilities.ProjectionOptions ProjectionDirection [r]
```

## A3. Blend, datum and freeform controls

These handles identify family-specific inputs. They give no general guarantee of replacing a face, changing a pole or editing an arbitrary imported feature in place.

```text
Features.EdgeBlendBuilder
  Void GetChainset(Int32, ScCollector ByRef, Expression ByRef)
  Void GetVariableRadiusDataNew(Edge, Expression[] ByRef, Expression[] ByRef, Point[] ByRef,
      Boolean[] ByRef)

Features.ChamferBuilder
  Expression AngleExp [r]
  Expression FirstOffsetExp [r]
  Expression SecondOffsetExp [r]
  ScCollector SmartCollector [rw]

Features.DatumPlaneBuilder
  Plane GetPlane()

Plane
  NXObject[] GetGeometry()
  Void SetOffsetExpression(String)

Features.DatumAxisBuilder
  Void SetTwoPoints(Point, Point, UseArcLength)

Features.PatternFeatureBuilder
  SelectFeatureList FeatureList [r]
  GeometricUtilities.PatternDefinition PatternService [r]

Features.MirrorFeatureBuilder
  SelectFeatureList FeatureSet [r]
  SelectISurface Plane [r]

Features.SweptBuilder1
  SectionList GuideList [r]
  SectionList SectionList [r]

Features.ThroughCurvesBuilder1
  SectionList SectionsList [r]

Features.ThroughCurveMeshBuilder
  SectionList CrossCurvesList [r]
  SectionList PrimaryCurvesList [r]

Features.StudioSplineBuilderEx
  Double[] GetKnots()
  Void InsertPole(Int32)
  GeometricConstraintDataManager ConstraintManager [r]

Features.BooleanBuilder
  BooleanType Operation [rw]
  ScCollector TargetBodyCollector [rw]
  ScCollector ToolBodyCollector [rw]

Features.ReplaceFaceBuilder
  ScCollector ReplaceFaces [r]
  ScCollector ReplacementFaces [r]
```

## A4. Selection, transaction and verification

Keep session handles inside the adapter. Check readback after every irreversible boundary. The UF wrappers below are present in NXOpen.UF. Their exact operational scope requires runtime qualification.

```text
Section
  Void GetSectionData(SectionData[] ByRef)
  Void GetSectionData(Boolean, SectionData[] ByRef)

SectionData
  Void GetRules(SelectionIntentRule[] ByRef)
  Void GetSectionElementsData(SectionElementData[] ByRef)

ScCollector
  Void ReplaceRules(SelectionIntentRule[], Boolean)
  Void ReplaceRules(SelectionIntentRule[], DisplayableObject[], Boolean)
  TaggedObject[] GetObjects()
  Void GetRules(SelectionIntentRule[] ByRef)

NXObject
  INXObject FindObject(String)
  String JournalIdentifier [r]

Session
  UndoMarkId SetUndoMark(MarkVisibility, String)
  Void UndoToMark(UndoMarkId, String)
  Void DeleteUndoMark(UndoMarkId, String)

Update
  Int32 DoUpdate(UndoMarkId)
  Void LogForUpdate(TaggedObject)
  ErrorList ErrorList [r]

BasePart
  PartSaveStatus SaveAs(String)
  Void Close(CloseWholeTree, CloseModified, PartCloseResponses)

PartCollection
  BasePart OpenBaseDisplay(String, PartLoadStatus ByRef)

PartSaveStatus
  Int32 NumberUnsavedObjects [r]
  Int32 NumberUnsavedParts [r]

Builder
  NXObject Commit()
  Void Destroy()
  Boolean Validate()

Features.FeatureBuilder
  Feature CommitFeature()

UF.UFModl
  Void AskFaceProps(Tag, Double[], Double[], Double[], Double[], Double[], Double[], Double[],
      Double[])
  Void AskMinimumDist3(Int32, Tag, Tag, Int32, Double[], Int32, Double[], Double ByRef, Double[],
      Double[], Double ByRef)
  Void UpdateAllFeatures()
  Void ValidateBody(Int32, Tag[], Int32 ByRef)

UF.UFTag
  Void AskHandleFromTag(Tag, String ByRef)
  Tag AskTagOfHandle(String)
```
