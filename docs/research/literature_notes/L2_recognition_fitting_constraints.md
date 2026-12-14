# L2: Analytic surface recognition, geometric surface fitting, robust estimation, and geometric constraints / regularisation

Literature research for ReShape. Compiled 2026-12-14. All bibliographic data below were confirmed through Crossref, OpenAlex, Semantic Scholar, doi.org or a fetched publisher / author page unless marked otherwise. Statements are limited to what was actually read; the access level is given for every publication. Text marked "ReShape note" or "my analysis" is my own reasoning, not a claim from the cited source.

---

## 1. Scope and search log

### Scope
Questions A to E of the assignment: (A) fitting of planes, spheres, cylinders, cones, tori (algebraic vs geometric, bias, initial values, conditioning); (B) metrology reference algorithms and validation; (C) recognition / model selection, kinematic (slippage, line geometry) analysis, surfaces of revolution and extrusion; (D) robust estimation; (E) constrained fitting, beautification and global regularisation. Papers in the local collection (Lukács 1998, Benkő 2002 CAGD, GlobFit, Schnabel 2007, Bénière 2013, etc.) were treated as known and are only referred to, not re-reviewed.

### Tools and sources used
- Crossref API (batch bibliographic queries; two runs hit transient HTTP 429, retried successfully).
- Semantic Scholar Graph API (DOI lookups, batch endpoint for abstracts and open-access links). It returns no abstracts for Elsevier titles, and one open-access link was wrong (see below).
- OpenAlex API (abstracts via inverted index, open-access locations).
- WebSearch (about 12 queries) and WebFetch.
- curl + `pdftotext` (Git-Bash mingw64) for open PDFs, stored only in my work folder.
- GitHub raw files for licence checks (the GitHub REST API was rate-limited).

### Main queries (abridged)
Crossref bibliographic queries for every seed lead, plus: "Besl Jain variable-order surface fitting", "Kanatani geometric information criterion", "Kanatani uncertainty modeling and model selection", "Al-Sharadqah Chernov error analysis circle fitting", "Kanatani Rangarajan hyper least squares", "Petitjean survey quadrics triangle meshes", "Andrews Séquin kinematic surface fitting", "Hofer line element geometry", "Liu Pottmann Wang constrained 3D shape reconstruction", "Randrup approximation by cylinder surfaces", "Fit4CAD", "Forbes uncertainty fitting geometric surfaces", "Forbes Minh numerical artefacts", "Shakarji Srinivasan weighted total least squares", "Nurunnabi robust cylinder fitting", "Li Langbein Martin design intent symmetry", "Lebeda fixing LO-RANSAC", "Barath graph-cut RANSAC", "Mills approximate symmetry detection", "Kós rolling ball blends".
WebSearch: open PDFs of Langbein 2004, Gelfand 2004, Pottmann 2004, Kovács 2015 (three variants), Marshall 2001, Ahn 2002, Petitjean 2002, Benkő & Várady 2004, Kanatani G-AIC, and one search for evidence on over-regularisation vs as-built geometry.

### Sources reached (full text)
NIST J. Res. (Shakarji 1998); Brown University (Taubin 1991); arXiv (Al-Sharadqah & Chernov 2009, Birdal 2019, Raffo 2022, Romanengo 2023, SHREC 2022); Oxford ORA (MLESAC); UC Berkeley (Andrews & Séquin 2013); cad-journal.net (Andrews & Séquin 2014); Geometric Tools (Eberly); Stanford (Gelfand & Guibas 2004, via WebFetch); Springer (Pottmann et al. 2004 ECCV, open; Benkő & Várady IFIP 2002 and Várady et al. IFIP 1999, open chapters); TU Wien (Hofer et al. 2005, via WebFetch); Eurographics digital library (Langbein et al. SMI 2004); University of Edinburgh (Werghi et al. 2002 preprint, Fisher 2004 report); CTU Prague (Chum et al. 2003); Toyohashi Univ. of Technology (Kanatani 2004); ISPRS Archives (Nurunnabi 2017).

### Tools / sites that failed
- Cardiff ORCA (all Langbein / Marshall / Martin PDFs): JavaScript bot challenge for curl, HTTP 403 for WebFetch. The open-access author versions exist (OpenAlex lists them) but I could not read them.
- HAL (inria.hal.science: Oesau 2016, RAPter 2015, Kaiser 2019; hal-lirmm): Anubis bot protection.
- ScienceDirect, ACM Digital Library (Pratt 1987, Petitjean 2002), metrology-journal.org (Forbes & Minh 2012), Fraunhofer publica (Ahn): HTTP 403 or bot protection.
- sam.ensam.eu (a 2021 JCISE paper on constrained fitting of editable CAD models): returned HTML, not read, not reported.
- Semantic Scholar gave a wrong open-access URL for Andrews & Séquin 2014 (it pointed at a different CAD&A paper); the correct file was located by its page range.
- I did not use a third-party course-site copy of Petitjean 2002 because it appeared to be an unauthorised copy.

---

## 2. Topic synthesis

### 2.1 Two families of fitting: algebraic (direct) and geometric (orthogonal distance)

**Planes** are the trivial case: the orthogonal-distance least-squares plane passes through the centroid, and its normal is the right singular vector of the centred N x 3 data matrix for the smallest singular value; the smallest eigenvalue equals the residual sum of squares [Shakarji1998, sec. 2.1]. This is exact orthogonal distance fitting (ODF), not an approximation.

**Algebraic fits** write the surface as f(c, x) = 0, linear in a coefficient vector c, and minimise sum f(c, x_i)^2 = c^T M c under a quadratic normalisation c^T N c = 1. The minimiser is the generalised eigenvector of M c = eta N c with the smallest non-negative eta [AlSharadqahChernov2009, eqs. 21-26; AndrewsSequin2014, sec. 2.2]. The choice of N is the whole story:
- Kåsa (N fixes the leading coefficient): for circles, f_i = (r_i - R)(r_i + R), roughly 2R d_i, so it minimises about 4R^2 sum d_i^2 and is pulled toward small radii. Its essential bias contains a term in 1/(xx - xbar^2) that diverges as the observed arc shrinks [AlSharadqahChernov2009, eqs. 15, 98].
- Pratt: constraint B^2 + C^2 - 4AD = 1 for A(x^2+y^2) + Bx + Cy + D = 0, which makes lines (A = 0) regular members of the family and is invariant to rotation and translation [AlSharadqahChernov2009, eqs. 9-12, 23; Pratt1987 secondary].
- Taubin: normalise by the mean squared gradient, (1/n) sum ||grad f(c, x_i)||^2 = 1. It comes from the first-order distance approximation delta(x) = |f(x)| / ||grad f(x)|| and reduces to a generalised eigenproblem in the linear case; for polynomial families the fit is invariant to similarity transforms [Taubin1991, abstract, secs. IV, VII, IX]. Taubin also proposes a reweighting procedure followed by Levenberg-Marquardt on the approximate distance (sec. X).
- Hyper: N = 2T - P (a combination of the Taubin and Pratt matrices). It has zero essential bias [AlSharadqahChernov2009, eq. 85].

The second-order error analysis of circle fits gives the quantitative ranking: all fits share the same leading-order variance; the essential radius bias is sigma^2/(2R) for the geometric fit, sigma^2/R for Taubin, 2 sigma^2/R for Pratt and 0 for Hyper. Kåsa is much worse on short arcs [AlSharadqahChernov2009, eqs. 59, 95-98]. In their experiment (100 points on a semicircle, sigma = 0.05) Hyper had the lowest MSE, below even the geometric fit, and the gap grew with n up to 10,000 (sec. 9, Tables 2-3). This contradicts the common view that ODF is always the most accurate [Fisher2004, sec. 5]. It is shown only for circles, though; for spheres the same algebra applies, but I found no published 3D analysis.

**General quadric fits do not preserve type.** A small sphere patch with noise of 1 % of the bounding box was best fitted by a hyperboloid of two sheets, and general quadric fitting "almost never" returns cylinders, cones or rotational types [AndrewsSequin2014, sec. 1, Fig. 1]. Birdal et al. conclude that their generic minimal-quadric detector is outperformed by type-specific fits, and that planes come out as nearby non-degenerate quadrics [Birdal2020, sec. 7, Fig. 14]. For CAD reconstruction the fit must therefore be type-specific. Andrews & Séquin note that no known linear least-squares method fits circular cylinders or cones from positions alone. With normals, a two-step method works [AndrewsSequin2014, sec. 4]: first a kinematic field fit finds the axis (translational field for a cylinder), the apex (scaling field v = gamma p + a, apex = -a/gamma, for a cone) or the rotation axis; then a reduced algebraic fit is made in a canonical frame (circle in the cross-section plane; centred cone c4 x^2 + ... = 0; rotational quadric c0 + c3 z + c4(x^2 + y^2) + c6 z^2 = 0). If |gamma| or ||r|| falls below t_cyl = 1e-6, the cone or rotational fit is demoted to a cylinder (secs. 4.3-4.4). That is an explicit, if scale-dependent, rule for the cone/cylinder degeneracy.

**Geometric (orthogonal distance) fits** minimise J = sum d_i^2 with the true point-to-surface distance. The NIST reference algorithms [Shakarji1998, secs. 3.1-3.8] use f_i = |a x (x_i - x0)| (distance to the axis) and g_i = a . (x_i - x0) (signed distance to a plane through x0 perpendicular to a):
- sphere d = |x_i - c| - r;
- cylinder d = f_i - r;
- cone d = f_i cos(phi) + g_i sin(phi) - s (phi = apex semi-angle, s = distance from x0 to the cone);
- torus d = sqrt(g_i^2 + (f_i - r)^2) - R (r major, R minor radius).

The axis is parameterised by unnormalised direction numbers A, which are normalised after every step, and x0 is reset to the axis point closest to the origin. The solver is Levenberg-Marquardt with Nash's damping D^T D = I + diag(F^T F), and lambda is multiplied by 10 or 0.04 (Appendix A). Validation checks grad J = 0 at the solution (Appendix B). The paper reports that cylinders and cones sampled over a small patch were the hardest cases for commercial CMM software, and that ATS restarts the cylinder and cone searches after a first solution (sec. 4). Ahn et al. generalise ODF to any implicit surface with a distance-based and a coordinate-based algorithm, grouping the parameters into form, position and rotation [Ahn2002, abstract only; the indexing keywords list Gauss-Newton].

**Faithful parameterisations (local collection, Lukács 1998; Marshall2001 abstract).** The exact distance is replaced by an expression with the same zero set and the same first derivatives on it. The parameters (a surface point direction and curvature k, etc.) are chosen so that, as curvature goes to 0, the fit degrades gracefully to the simpler type (sphere to plane; torus to sphere, cone or cylinder in the limiting cases) instead of diverging. Marshall et al. state this as the method's main advantage in the presence of "geometric degeneracy" [Marshall2001, abstract]. Benkő & Várady add an "efficient" form f(p, a) = h1(p)^T h2(a), so that the data enter only through a precomputed moment matrix A = sum h1 h1^T and every iteration costs O(1) in the number of points. For circles and spheres, an efficient faithful form exists in which a line or plane is a regular (curvature 0) member; cones and tori have no form that is both efficient and faithful [BenkoVarady2002, sec. 1.1-1.3].

**Eberly's widely copied cylinder fit** [Eberly2024, sec. 7] minimises the algebraic error sum [(X_i - C)^T (I - W W^T)(X_i - C) - r^2]^2. This is a Kåsa-type squared-distance difference (my analysis: so it inherits the small-arc radius bias above). For a fixed direction W, C and r^2 are closed form, and W is found by exhaustive sampling of the hemisphere. Two practical points: PCA of the points gives the wrong axis for a cylinder cut obliquely (sec. 7.7, Fig. 3). And for a triangle mesh the axis can be found by minimising the summed area of the triangles projected onto the plane perpendicular to D, followed by a 2D circle fit (sec. 7.8). The cone initialiser assumes samples spread over a full frustum, and the text warns that small patches make the problem ill-conditioned (sec. 8).

**Mesh-specific sampling.** Andrews & Séquin show that measuring the error only at the vertices of a sparse, non-uniform mesh can make a general quadric fit collapse to a double plane through the vertices. Integrating the error over the triangles (Dunavant six-point rule, exact for the quartic algebraic error) instead recovered the cylinder [AndrewsSequin2014, sec. 6, Fig. 10]. ReShape note (my analysis): in a CAD tessellation the vertices lie on the true surface while the triangle interiors lie on chords. Integration therefore adds a systematic inward (sag) bias of about R(1 - cos(theta/2)) for a facet subtending theta. With type-specific fits the double-plane failure cannot happen, so area-weighted vertex samples are preferable for tessellated CAD. Integration is mainly useful for general quadric or freeform fits on very sparse meshes.

### 2.2 Initial values and numerical conditioning

Every geometric fit is a local optimisation, so the initial estimate decides convergence. Published strategies:
- **Axis from normals.** The cross product of two normals estimates a cylinder axis, averaged over pairs. A cone apex is the point closest to all tangent planes. For a torus: fit a plane, get circle sections, then the minor-circle centres give the axis and major radius [Raffo2022, sec. 3.2.2]. Lukács et al. (local) take the axis from four-tuples of normals; Pottmann's line-space fit (below) gives a least-squares axis.
- **Kinematic and line-geometry eigenproblems** [Pottmann2004; Hofer2005; AndrewsSequin2013] give axis, apex and type together (sec. 2.3).
- **Algebraic fit, then ODF** [Taubin1991; AndrewsSequin2014, sec. 1; Shakarji1998 for the 3D circle: plane fit, project, 2D circle fit, then full 3D LM].

Conditioning problems documented in the sources:
- A small neighbourhood "looks planar", so a shallow cylinder patch is misclassified as 3-slippable (planar) [GelfandGuibas2004, sec. 4.1, Fig. 3].
- In the SHREC 2022 benchmark, cones and tori were the hardest classes, small segments were the most frequently misclassified, and one method produced 11 outlier cones whose half-angle was close to zero with the vertex far from the origin [Romanengo2022SHREC, sec. 6]. This is the cone/cylinder degeneracy in practice.
- Axis estimates degrade on narrow meridian strips of surfaces of revolution [Pottmann2004, sec. 3, Fig. 2].
- Kåsa-type radii diverge on short arcs [AlSharadqahChernov2009].
- PCA-based cylinder directions require an elongated cylinder: with 10 % outliers on quarter cylinders, a PCA-based method returned an average radius of 3.63 m for a true radius of 1 m [Nurunnabi2017, abstract].
- Kinematic fits under the "unit" normalisation are basis dependent: a box acquires a false rotation and a cone a false axis offset, depending on the scale of the data. Taubin normalisation, which fixes the mean of ||v(p_i)||^2, removes this [AndrewsSequin2013, secs. 3-4].

### 2.3 Recognition: kinematic (slippage / line-geometry) analysis

The most rigorous and explainable recognition tools in this literature are linear eigenproblems on points and normals:
- **Rigid slippage** [GelfandGuibas2004, sec. 2.2]. With x_i = [p_i x n_i; n_i] in R^6, C = sum x_i x_i^T, and the near-null eigenvectors of C are the motions [r; t] that keep the surface in place. Classification by the number of small eigenvalues: 3 = sphere or plane; 2 = cylinder; 1 = extrusion (translation), surface of revolution (rotation) or helix. An eigenvalue is "small" if lambda_6/lambda_k > g, with g between 100 and 300. Points are centred and scaled to unit mean radius per patch. Segmentation merges patches by the (k+1)-th singular value of the combined signature matrix, in passes k = 3, 2, 1. Rigid motions cannot separate a cone from other surfaces of revolution.
- **Line geometry** [Pottmann2004, secs. 1-2]. A normal line has normalised Plücker coordinates (l, l_bar = x x l). The normals of a helical, rotational or cylindrical surface lie in a linear complex c_bar . l + c . l_bar = 0 (Prop. 1). The minimiser of sum (c_bar . l_i + c . l_bar_i)^2 with ||c||^2 + ||c_bar||^2 = 1 is the smallest eigenvector of a 6x6 matrix. The pitch p = c . c_bar / c^2 decides: small p means a surface of revolution, large p (c to 0) a cylinder. Two small eigenvalues mean a right circular cylinder; three mean a sphere or plane. A refined, reweighted version approximates the geodesic distance on the line manifold. Profile (meridian) curves come from rotating the points into a plane through the axis; for a pottery scan the maximum deviation from the reconstructed surface of revolution was 2.6 % of the diameter (sec. 3).
- **Line-element geometry** [Hofer2005, secs. 2-4] adds a 7th coordinate lambda = x . n and covers equiform motions (rigid plus scaling): v(y) = c_bar x y + gamma y + c. The number k of near-null eigenvectors of M = sum (l, l_bar, lambda)(l, l_bar, lambda)^T classifies the surface: 4 = plane; 3 = sphere; 2 = cylinder of revolution, cone of revolution or spiral cylinder; 1 = general cylinder (extrusion), general cone, surface of revolution, helical or spiral surface. For k = 2, the spiral centres of combinations of the two eigenvectors stay at infinity for a cylinder and cluster at the vertex for a cone (Fig. 3). This is a direct test for the cone-vs-cylinder ambiguity. Two small eigenvalues are declared if lambda_3/lambda_2 > lambda_2/lambda_1 or both are below a threshold. Segmentation is top-down in three passes: RANSAC planes and spheres; then cylinders and cones of revolution (7-element RANSAC, about 100 rounds); then the remaining types; radii and apertures are taken as medians.
- **Generalised kinematic fitting** [AndrewsSequin2013, secs. 2-6]: the same framework with the Taubin constraint (N = sum grad f grad f^T) or HEIV iterations (w_p = 1e-3), and a general linear field v = A p + c that also covers ellipsoids and other quadrics.

These methods recognise **extrusion (translational) surfaces and surfaces of revolution** directly, which is what ReShape needs for profile-based features. After the axis or direction is known, the profile is reconstructed in a plane. Benkő & Várady fit a chain of lines and arcs with tangency constraints between neighbours, plus auxiliary join points that are forced to approximate the data; they note that the "thickness" of the projected point set reflects both noise and the error in the estimated axis [BenkoVarady2002, sec. 2.2]. Randrup1998, Pottmann & Randrup 1998 and Liu, Pottmann & Wang 2006 extend this to cylinder surfaces and kinematic surfaces in a registration-plus-fitting framework (abstract or metadata only).

**Hough-based recognition** [Raffo2022; Romanengo2023]: each segment is first put into a canonical pose using estimates from normals. Hough voting then runs in a 1- to 2-parameter space. The type is chosen by the lowest mean fitting error (normalised by the bounding-box diagonal), and a segment is rejected if every error exceeds 5 % of the model diagonal [Raffo2022, sec. 3.3]. Romanengo et al. add generalised cylinders and cones, surfaces of revolution and helical surfaces, plus aggregation of non-adjacent parts of the same primitive. On the Fit4CAD benchmark they report a better Dice index than a primitive-growing method, ParSeNet and HPNet, with an average of 50.7 s per model against 286.0 s for primitive growing [Romanengo2023, sec. 6.2].

### 2.4 Model selection between nested types

Plane is contained in sphere and cylinder; cylinder in cone; sphere and cylinder in torus (as limits). With exact least squares, a more general type never fits worse, so "lowest residual" [Raffo2022] is biased toward complex types unless the search is discretised or penalised. The rigorous alternative is Kanatani's geometric AIC [Kanatani2004, sec. 6]: G-AIC = J_hat + 2(N d + p) sigma^2, with d the manifold dimension (2 for surfaces) and p the number of parameters. sigma^2 can be estimated from the residual of the most general valid model as J_hat/(r N - p), with r the codimension (1 for surfaces) [Kanatani2004, sec. 8, Remark 10]. For surfaces the N d term is the same for every type, so comparing types reduces to J_hat + 2 p sigma^2.

The geometric MDL (G-MDL = J_hat - (N d + p) sigma^2 log(sigma/L)^2, with L a reference length) penalises complexity more strongly. In Kanatani's tests, G-AIC detected degeneracies (line vs ellipse, circle vs ellipse) sharply but sometimes kept the general model. G-MDL almost always chose the degenerate model, even for moderately non-degenerate data (sec. 9). Torr's GRIC [Torr2002, metadata] belongs to the same family.

ReShape note (my analysis): G-MDL's preference for the simpler model suits Design-Intent reconstruction. G-AIC with sigma set from the export tolerance suits As-Is reconstruction. Neither criterion has been evaluated on tessellated CAD or FEA meshes, where the residual is systematic (chordal sag, or real deformation), not Gaussian noise.

Simple-to-complex ordering is the norm: variable-order fitting [BeslJain1988, metadata]; planes and spheres first, then cylinders and cones, then the rest [Hofer2005, sec. 4]; Gelfand's multi-pass k = 3, 2, 1; Andrews & Séquin accept a simpler type if its error is within a user tolerance of the general fit [AndrewsSequin2014, sec. 5].

### 2.5 Robust estimation and what it means for clean meshes

- RANSAC [FischlerBolles1981] counts inliers.
- MSAC replaces the 0/1 score with a truncated quadratic: inliers score e^2, outliers a constant T^2, with T chosen so that Gaussian inliers are wrongly rejected about 5 % of the time. MLESAC scores the negative log-likelihood of an inlier/outlier mixture. On their synthetic tests both beat RANSAC and LMS; MLESAC is slightly better at extra cost [TorrZisserman2000, secs. 5-6].
- LO-RANSAC adds local optimisation to so-far-best hypotheses: a 2-3x speed-up and 10-20 % more inliers on epipolar and homography problems; plain RANSAC drew 2.5-3.3x more samples than theory predicts [Chum2003, abstract, sec. 4].
- USAC unifies these stages in one framework with a C++ library [Raguram2013, abstract].
- M-estimators (Huber) and least trimmed squares, as in Nurunnabi's LTS + Hyper circle fit, are the non-sampling alternatives [Nurunnabi2017, sec. 2].
- Andrews & Séquin recommend iterative reweighting (M-estimators) for large outliers and note that their direct fits are not robust [AndrewsSequin2014, sec. 7].

ReShape note (my analysis): for clean tessellated CAD and FEA meshes, "outliers" are rarely sensor errors. They are mostly:
- vertices from neighbouring faces or fillets that leak into a region at segmentation boundaries;
- vertices of sliver or degenerate triangles;
- in FEA exports, nodes on locally deformed zones.

So the right robust tool is a bounded-influence loss in the final ODF (MSAC-like truncation or Huber / soft-L1, available in `scipy.optimize.least_squares`), with the scale tied to the known chordal tolerance. Full RANSAC is needed only when segmentation is unreliable or for scans.

### 2.6 Constraints and regularisation

**Formulations.**
- Werghi/Fisher (Edinburgh): minimise p^T H p + sum lambda_k C_k(p)^2, with an algebraic least-squares data term H and squared constraint penalties. The lambda_k are increased gradually (sequential unconstrained minimisation, starting from lambda_k = F(p0)/C_k(p0)), and each subproblem is solved with LM. The paper notes ill-conditioning of the Hessian for large lambda [Werghi2002, secs. 4.1-4.3; Fisher2004, sec. 2].
- Benkő & Várady (Budapest): minimise a weighted sum of faithful squared distances on the zero set of c(a) = 0 by Newton steps on the tangent space of the constraint manifold. Constraints are processed sequentially; one that follows from earlier constraints, or contradicts them, is dropped, so the constraint priority order decides the result (a worked example gives four different outcomes for four orderings). Auxiliary objects (a point, line or plane not fitted to data) express complex constraints [BenkoVarady2002, secs. 1-2.1].
- Liu, Pottmann & Wang combine registration and constrained fitting in squared-distance minimisation [LiuPottmannWang2006, abstract].
- Karniel et al. decompose large constrained-fitting problems [Karniel2005, metadata].
- Kovács, Várady & Salvi present an integrated, largely automatic constraint detection and enforcement system for models built from pre-segmented meshes [Kovacs2015, metadata only; see acquisition requests].

**Detection and consistent selection (beautification)** [Langbein2004SMI, secs. 2-7]:
- regularities (parallel and symmetric directions, aligned or equispaced axes, equal or special scalar values, and so on; Table 1) are found by clustering features with tolerances detected automatically, so that clusters are consistent at their tolerance level;
- they are ranked by a priority that combines how accurately they hold in the raw model, a figure of merit, and how common the regularity type is;
- they are added greedily, keeping a regularity only if a degrees-of-freedom solvability test still passes;
- the final system is solved by a quasi-Newton least-squares method and the model is rebuilt by re-intersecting the faces.

On four test models, 25, 152, 287 and 144 regularities were detected and 14, 33, 45 and 23 were selected (Fig. 2). The authors' own assessment: major regularities, such as global symmetries and dominant orthogonal systems, are recovered robustly. Minor regularities, such as special angles between two faces, are often ambiguous and "do not always represent" the design (sec. 7).

**Global regularities after GlobFit.** RAPter selects planes together with inter-plane relations and keeps less dominant orientations from being absorbed by the dominant ones [Monszpart2015, abstract]. Oesau et al. interleave region growing with detection and reinforcement of coplanar, parallel and orthogonal relations, and evaluate fidelity, coverage, regularity and run time [Oesau2016, abstract]. Raffo and Romanengo cluster position-independent descriptors to find equal axes and radii, coaxiality and parallelism [Raffo2022, sec. 4; Romanengo2023, sec. 5].

**Evidence on benefit and harm.**
- Benefit with noisy data: a cylinder with a true radius of 60 mm was fitted as an elliptic cylinder with radii of 33-46 mm without constraints, and as 59.54 mm with seven relation constraints [Fisher2004, sec. 2].
- Harm, or ambiguity, is described qualitatively: minor regularities [Langbein2004SMI]; priority-dependent results with contradictory constraints [BenkoVarady2002].
- I found no publication that measures how much enforced constraints distort genuinely non-ideal (worn, deformed) geometry, and none on FEA-deformed parts. Langbein et al. list wear of the scanned object as one source of inaccuracy that beautification removes, which is exactly what As-Is mode must avoid.

ReShape note (my analysis): this gap argues for a statistical acceptance test per constraint. Accept a candidate constraint only if the increase in residual it causes, J_constrained - J_free, is consistent with the noise or tolerance model (G-AIC / chi-square), and in As-Is mode report the constraints instead of enforcing them.

### 2.7 Metrology reference practice

The NIST Algorithm Testing System has three parts: a data generator with form-error models, reference ODR algorithms, and a comparator. The reference algorithms supported the ASME B89.4.10 software-evaluation standard [Shakarji1998, sec. 1]. Forbes derives maximum-likelihood surface fits under full, structured coordinate-uncertainty matrices, and the uncertainty of the fitted parameters, including systematic effects such as scale error. He notes that standard ODR implicitly assumes uncorrelated, isotropic uncertainty [Forbes2006, abstract]. Forbes & Minh generate numerical artefacts (reference data sets with known solutions) for form and tolerance assessment (metadata only). ReShape can borrow the validation pattern directly: synthetic data with known parameters, a gradient check at the optimum, and comparison with a reference implementation.

### 2.8 What matters for clean coarse CAD and FEA meshes, and for deformed geometry

My synthesis:
1. In tessellated CAD the vertices are exact surface samples. A correct type-specific ODF should reach a residual near floating-point level, so type recognition for full, well-sampled faces is easy and residual thresholds can be tight.
2. The real difficulties are geometric, not statistical: few vertex rows on small fillets, narrow arcs (radius and axis strongly correlated), cones with small half-angles, near-planar large-radius cylinders, partial tori. Degeneracy-aware parameterisations (Lukács/Marshall faithful forms, Hofer's spiral-centre test, the t_cyl rule of Andrews) and Jacobian condition checks address these.
3. Normals: face normals of coarse tessellations are chord normals. Vertex normals averaged from faces are biased on curved faces, while the kinematic methods tolerate this through least squares. Exact normals are not available from STL.
4. For FEA-deformed parts the residual of the ideal type is real geometry. As-Is mode should keep a freeform (B-spline) surface whenever the ideal-type residual exceeds the export tolerance, and use the analytic fit only as a reference. Design-Intent mode can use G-MDL-like penalties and constraint enforcement, but should report the per-face deviation it introduces.

---

## 3. Publication records

Priority scale for ReShape review: P1 (read and implement from it), P2 (important background), P3 (peripheral).

### 3.1 Fitting mathematics and metrology

**[Shakarji1998]** Shakarji, C. M. Least-squares fitting algorithms of the NIST Algorithm Testing System. *Journal of Research of the National Institute of Standards and Technology* 103(6):633-641, 1998.
- DOI: 10.6028/jres.103.043 (confirmed, Crossref). OA: https://nvlpubs.nist.gov/nistpubs/jres/103/6/j36sha.pdf
- Access: FULL.
- Contribution: reference ODR algorithms for lines, planes, spheres, 2D/3D circles, cylinders, cones and tori, with distance functions, analytic derivatives, normalisation rules, LM details and a gradient check.
- Key equations: plane = centroid plus SVD smallest singular vector (sec. 2.1); line = largest singular vector (2.2); f_i = |a x (x_i - x0)|, g_i = a . (x_i - x0) (3.1); sphere d = |x_i - x| - r (3.3); 3D circle d = sqrt(g^2 + (f - r)^2), initialised by plane fit, projection and 2D fit (3.5); cylinder d = f - r (3.6); cone d = f cos(phi) + g sin(phi) - s with sign/angle normalisation rules (3.7); torus d = sqrt(g^2 + (f - r)^2) - R (3.8); LM with D^T D = I + diag(F^T F), lambda factors 10 and 0.04 (App. A); grad J = 0 check (App. B).
- Limitations: no explicit initialisation strategy for cylinders, cones and tori beyond "broad convergence" and restarts; no statistics or uncertainty; cone parameterisation becomes ill-defined as phi goes to 0 (my analysis).
- Open source: none verified.
- Relevance: P1. Directly implementable reference for ReShape's ODF stage and test oracle.

**[Taubin1991]** Taubin, G. Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations with applications to edge and range image segmentation. *IEEE TPAMI* 13(11):1115-1138, 1991.
- DOI: 10.1109/34.103273 (confirmed). OA: http://mesh.brown.edu/taubin/pdfs/taubin-pami91.pdf
- Access: PARTIAL (abstract; secs. I, IV, VII, IX and parts of X and XII).
- Contribution: first-order approximate distance |f|/||grad f||; generalised eigenvector fit (min sum f^2 subject to mean ||grad f||^2 = 1); reweighting procedure; LM refinement; similarity invariance for polynomial families; variable-order segmentation.
- Key equations: approximate distance (sec. IV); generalised eigenproblem (sec. VII); invariance proof (sec. IX); reweight (sec. X).
- Limitations: no type control; general algebraic fits can match data well yet differ greatly from the true surface off the data (sec. VII discussion of Fig. 10).
- Relevance: P1 (the Taubin normalisation is the basis of the recommended direct fits).

**[AlSharadqahChernov2009]** Al-Sharadqah, A.; Chernov, N. Error analysis for circle fitting algorithms. *Electronic Journal of Statistics* 3:886-911, 2009.
- DOI: 10.1214/09-ejs419 (confirmed). OA: https://arxiv.org/abs/0907.0421
- Access: PARTIAL (secs. 1-5, bias results in sec. 8, sec. 9).
- Contribution: second-order bias analysis of the geometric, Kåsa, Pratt and Taubin circle fits; new "Hyper" algebraic fit with zero essential bias.
- Key equations: matrix form M A = eta N A with Pratt P, Taubin T, Kåsa K (eqs. 21-26); essential radius bias: geometric sigma^2/(2R) (eq. 59), Pratt 2 sigma^2/R (95), Taubin sigma^2/R (96), Hyper 0 with N = H = 2T - P (85); Kåsa bias diverges on short arcs (98); stable SVD-based Hyper algorithm (sec. 7).
- Results: Hyper lowest MSE on a semicircle, n = 100, sigma = 0.05; gap grows up to n = 10,000 (Tables 2-3).
- Limitations: circles in 2D only; isotropic Gaussian noise; small-noise asymptotics.
- Open source: the authors mention MATLAB code on their web page (not verified).
- Relevance: P1 for the cylinder cross-section and sphere direct fits.

**[Eberly2024]** Eberly, D. Least Squares Fitting of Data by Linear or Quadratic Structures. Geometric Tools technical document, created 1999, last modified 25 Feb 2024.
- DOI: none. URL: https://www.geometrictools.com/Documentation/LeastSquaresFitting.pdf (CC BY 4.0).
- Access: PARTIAL (secs. 7-8 on cylinders and cones; table of contents).
- Contribution: closed-form centre and radius for a given cylinder axis, exhaustive hemisphere search for the axis (with a GPU-friendly precomputation); mesh-specific axis estimation by minimum projected triangle area (7.8); cone initialisation from frustum moments plus LM (8).
- Key equations: E = sum [(X_i - C)^T (I - W W^T)(X_i - C) - r^2]^2 (76); r^2 is the mean projected squared distance (79); centre via the adjugate of the projected covariance (92); G(W) as a rational function of the components of W (94).
- Limitations: algebraic (Kåsa-type) error, biased on short arcs (my analysis); cone initialiser assumes a complete frustum; the document itself warns about small-patch ill-conditioning.
- Open source: GeometricTools GTE, Boost Software License 1.0 (verified in repository README).
- Relevance: P2. The mesh projected-area axis idea is attractive for tessellated input.

**[AndrewsSequin2014]** Andrews, J.; Séquin, C. H. Type-constrained direct fitting of quadric surfaces. *Computer-Aided Design and Applications* 11(1):107-119, 2014 (page footer says 2013).
- DOI: 10.1080/16864360.2013.834155 (confirmed). OA: http://www.cad-journal.net/files/vol_11/CAD_11(1)_2014_107-119.pdf
- Access: FULL.
- Contribution: catalogue of type-specific direct quadric fits using the Taubin metric. For ellipsoids, hyperboloids and paraboloids: line search in the span of the two best eigenvectors, using the proof that the best quadric of a type other than the overall best lies on the type boundary (a paraboloid) (sec. 3.2). For cylinders, cones and rotational quadrics: kinematic field fit, then a reduced algebraic fit (sec. 4).
- Key equations: Taubin M = sum l l^T, N = sum_i sum_j l_j l_j^T (sec. 2.2); determinant cubic for type transitions (3.1); scaling field apex -a/gamma and t_cyl = 1e-6 (4.3); rotational quadric c0 + c3 z + c4(x^2 + y^2) + c6 z^2 = 0 (4.4); Dunavant six-point triangle integration (sec. 6).
- Results: qualitative figures; noisy sphere patch becomes a hyperboloid without type constraint (Fig. 1); double-plane vs cylinder on a sparse mesh (Fig. 10).
- Limitations: not robust to outliers; direct (initial) fits only, ODF refinement is left to other methods; scale-dependent threshold t_cyl.
- Relevance: P1.

**[Ahn2002]** Ahn, S. J.; Rauh, W.; Cho, H. S.; Warnecke, H.-J. Orthogonal distance fitting of implicit curves and surfaces. *IEEE TPAMI* 24(5):620-638, 2002.
- DOI: 10.1109/34.1000237 (confirmed). No OA copy found.
- Access: ABSTRACT (OpenAlex).
- Contribution (abstract): two general ODF algorithms for implicit surfaces and plane curves, distance-based and coordinate-based, with simultaneous estimation of form, position and rotation parameters.
- Limitations: not read.
- Relevance: P2. The book version [Ahn2004, LNCS 3151, DOI 10.1007/978-3-540-28627-1, chapters confirmed via Crossref, METADATA] is the fuller reference.

**[Marshall2001]** Marshall, D.; Lukács, G.; Martin, R. Robust segmentation of primitives from range data in the presence of geometric degeneracy. *IEEE TPAMI* 23(3):304-314, 2001.
- DOI: 10.1109/34.910883 (confirmed). OA: not found (Cardiff ORCA record 1825; SZTAKI eprint 2647 has no full text).
- Access: ABSTRACT.
- Contribution (abstract): least-squares fitting of spheres, cylinders, cones and tori in a segmentation framework; as principal curvatures decrease, results tend to the simpler surface types instead of diverging.
- Relevance: P1 (journal version of the known Lukács 1998 paper; acquisition request).

**[Forbes2006]** Forbes, A. B. Uncertainty evaluation associated with fitting geometric surfaces to coordinate data. *Metrologia* 43(4):S282-S290, 2006.
- DOI: 10.1088/0026-1394/43/4/s16 (confirmed).
- Access: ABSTRACT.
- Contribution (abstract): ML surface fitting with structured, correlated coordinate-uncertainty matrices, using efficient ODR adaptations that exploit factorisation; uncertainty of the fitted parameters including systematic effects; probe radius.
- Relevance: P2 (parameter-uncertainty propagation for thresholds and reporting).

**[Forbes1990]** Forbes, A. B. Least squares best fit geometric elements. In *Algorithms for Approximation II*, Springer, pp. 311-319, 1990 (published version of NPL Report DITC 140/89).
- DOI: 10.1007/978-1-4899-3442-0_28 (confirmed).
- Access: METADATA. The NPL report itself was not found online.
- Relevance: P2 (classic parameterisation of geometric elements for metrology).

### 3.2 Recognition, kinematic analysis, model selection

**[GelfandGuibas2004]** Gelfand, N.; Guibas, L. J. Shape segmentation using local slippage analysis. *Proc. Eurographics/ACM SIGGRAPH Symposium on Geometry Processing (SGP)*, 2004, pp. 214-223 (ACM) / 219-228 (EG).
- DOI: 10.1145/1057432.1057461 (confirmed, Crossref) and 10.2312/SGP/SGP04/219-228 (confirmed, doi.org). OA: https://geometry.stanford.edu/lgl_2024/papers/gg-ssulsa-04/gg-ssulsa-04.pdf
- Access: PARTIAL (secs. 1-4.1; results not read in detail).
- Contribution: 6x6 slippage matrix from points and normals; counting small eigenvalues classifies sphere/plane, cylinder, extrusion, revolution, helix; bottom-up multi-pass merging.
- Key equations: v = r x x + t (2); min sum ((r x p_i + t) . n_i)^2 (5); C = sum [p x n; n][p x n; n]^T (6); s(P) = argmax_k {lambda_6/lambda_k > g}, g in [100, 300] (7); similarity from the (k+1)-th singular value of [X Y] (8-10); Algorithm 1.
- Limitations: cones are not separated from general surfaces of revolution (rigid motions only); small patches look planar (Fig. 3); thresholds heuristic; normalisation choice later criticised by [AndrewsSequin2013].
- Relevance: P1 (recognition signature; also a stability measure for any fit).

**[Pottmann2004]** Pottmann, H.; Hofer, M.; Odehnal, B.; Wallner, J. Line geometry for 3D shape understanding and reconstruction. *ECCV 2004*, LNCS 3021, pp. 297-309, 2004.
- DOI: 10.1007/978-3-540-24670-1_23 (confirmed). OA PDF from Springer (downloaded without authentication).
- Access: FULL.
- Contribution: Plücker-coordinate model of line space (a 4-manifold in R^6); normal congruence of helical, rotational and cylindrical surfaces lies in a linear complex (Prop. 1); locally intersecting normals I(x) classify canal, pipe, moulding and developable surfaces, rotational cones, tori and cyclides (Prop. 2); PCA plus reweighting.
- Key equations: (l, l_bar = x x l); complex c_bar . l + c . l_bar = 0 (3); minimise F(c, c_bar) under ||c||^2 + ||c_bar||^2 = 1 (4); pitch p = c . c_bar / c^2; axis; reweighting 1/w_i = 1 - (c_bar . l_i)^2 - (c_bar . l_bar_n + c . l_n)^2 (Lemma 1); vertex estimation by min sum w_i (l_bar_i - s x l_i)^2 (5).
- Results: pottery surface of revolution, max deviation 2.6 % of diameter; helical gear; ankle-joint example.
- Limitations: thresholds not specified; accuracy falls on narrow strips; scale and origin dependence of the line distance (sec. 1).
- Relevance: P1.

**[Hofer2005]** Hofer, M.; Odehnal, B.; Pottmann, H.; Steiner, T.; Wallner, J. 3D shape recognition and reconstruction based on line element geometry. *Proc. ICCV 2005*, vol. 2, pp. 1532-1538, 2005.
- DOI: 10.1109/iccv.2005.2 (confirmed). OA: https://www.geometrie.tuwien.ac.at/ig/publications/oldpub/2005/hopsw_line_05/paper_docs/line.pdf
- Access: PARTIAL (secs. 1-4; examples skimmed).
- Contribution: line elements (l, l_bar, lambda = x . l) in R^7; linear complexes of line elements correspond to equiform kinematic surfaces (Theorem 1); classification by the number k of null vectors (4 plane, 3 sphere, 2 cylinder/cone of revolution/spiral cylinder, 1 general cylinder/cone/revolution/helical/spiral); cone vertex and cylinder at infinity via spiral centres; top-down RANSAC segmentation.
- Key equations: velocity v(y) = c_bar x y + gamma y + c (1); centre z and axis A (2); complex c . l_bar + c_bar . l + gamma lambda = 0 (4); F = sum (...)^2 under ||c||^2 + ||c_bar||^2 + gamma^2 = 1 (6-7); decision rule lambda_3/lambda_2 > lambda_2/lambda_1 (sec. 3 step ii); robust weights (8); support trimming (9).
- Limitations: thresholds application dependent; data must be scaled to about unit size; spiral surfaces rare in machined parts (the authors' own remark).
- Relevance: P1 (most complete normal-based recogniser; resolves cone vs cylinder).

**[AndrewsSequin2013]** Andrews, J.; Séquin, C. H. Generalized, basis-independent kinematic surface fitting. *Computer-Aided Design* 45(3):615-620, 2013.
- DOI: 10.1016/j.cad.2012.10.047 (confirmed). OA preprint: http://graphics.berkeley.edu/papers/Andrews-GBI-2013-03/Andrews-GBI-2013-03.pdf
- Access: FULL (preprint).
- Contribution: shows that the unit and rotation normalisations used in kinematic fitting are biased (false rotation on a box, false axis offset on a cone, underestimated helix pitch); proposes the Taubin normalisation (basis-independent) and HEIV iterative AML; general linear fields v = A p + c.
- Key equations: M = sum f f^T with f = (p x n, n, p . n) (4); generalised eigenproblem (7); AML distance (10-12); Taubin N (14); reduced-method reweighting (15).
- Limitations: HEIV needs w_p of about 1e-3 for stability (Fig. 7); qualitative evaluation only.
- Relevance: P1 (use its normalisation in any slippage or line-geometry implementation).

**[Raffo2022]** Raffo, A.; Romanengo, C.; Falcidieno, B.; Biasotti, S. Fitting and recognition of geometric primitives in segmented 3D point clouds using a localized voting procedure. *Computer Aided Geometric Design* 97:102123, 2022.
- DOI: 10.1016/j.cagd.2022.102123 (confirmed). OA: https://arxiv.org/abs/2205.15426
- Access: PARTIAL (secs. 1-3).
- Contribution: initial estimates from normals (axis as the mean of n_i x n_j; cone apex by voting over tangent planes; torus via circle sections), canonical pose, low-dimensional Hough voting; type = lowest MFE.
- Key equations: MFE = mean distance / bounding-box diagonal (1); normal points selected by MFE below 2 % of the largest bounding-box dimension; reject if all MFE exceed 5 % of the model diagonal (sec. 3.3); complexity O(M S).
- Limitations: no complexity penalty in type selection; initial estimates fail on very small, noisy segments (sec. 3.4).
- Open source: https://github.com/chiararomanengo/fitting_geometric_primitives (MATLAB, GPL-3.0, verified LICENSE).
- Relevance: P2.

**[Romanengo2023]** Romanengo, C.; Raffo, A.; Biasotti, S.; Falcidieno, B. Recognizing geometric primitives in 3D point clouds of mechanical CAD objects. *Computer-Aided Design* 157:103479, 2023.
- DOI: 10.1016/j.cad.2023.103479 (confirmed). OA: https://arxiv.org/abs/2301.04371
- Access: PARTIAL (abstract, intro, sec. 4 list, sec. 5 parts, sec. 6.2, conclusions).
- Contribution: Hough recognition extended to generalised cylinders and cones, surfaces of revolution, helical surfaces; aggregation into maximal and compound primitives by clustering.
- Results: Fit4CAD comparison against primitive growing, ParSeNet and HPNet, best Dice index; 50.7 s per model vs 286.0 s for primitive growing (sec. 6.2); point-removal threshold 1-3 % of bounding-box diagonal.
- Limitations: cost grows exponentially with the number of parameters; splines not handled (sec. 7).
- Relevance: P2.

**[Romanengo2022SHREC]** Romanengo, C.; Raffo, A.; Biasotti, S.; Falcidieno, B.; et al. (20 authors). SHREC 2022: Fitting and recognition of simple geometric primitives on point clouds. *Computers & Graphics* 107:32-49, 2022.
- DOI: 10.1016/j.cag.2022.07.004 (confirmed). OA: https://arxiv.org/abs/2206.07636
- Access: PARTIAL (secs. 1-3, method summaries, results text).
- Contribution: benchmark of six methods (two direct, four learning or hybrid) on synthetic segments with ten artefact types.
- Results: all accuracies above 90 %; cones and tori hardest; small segments most error-prone; outlier cones with near-zero half-angle and far vertex.
- Open source: participants used the Python library geomfitty (https://github.com/mark-boer/geomfitty, MIT, verified; it fits line, plane, sphere, circle, cylinder and torus by SciPy, but no cone).
- Relevance: P2 (test data idea, failure statistics).

**[Birdal2020]** Birdal, T.; Busam, B.; Navab, N.; Ilic, S.; Sturm, P. Generic primitive detection in point clouds using novel minimal quadric fits. *IEEE TPAMI* 42(6):1333-1347, 2020 (CVPR 2018 version: DOI 10.1109/cvpr.2018.00372).
- DOI: 10.1109/tpami.2019.2900309 (confirmed). OA: https://arxiv.org/abs/1901.01255
- Access: PARTIAL (abstract, intro, parts of secs. 4-6, conclusion).
- Contribution: quadric fit from four oriented points (normals aligned with gradients), three-point variant with null-space Hough voting inside RANSAC.
- Limitations: by the authors' statement, detection is surpassed by type-specific fits; degenerate types (planes) come out as nearby non-degenerate quadrics.
- Relevance: P3 (not suited to CAD type recognition).

**[Kanatani2004]** Kanatani, K. Uncertainty modeling and model selection for geometric inference. *IEEE TPAMI* 26(10):1307-1319, 2004.
- DOI: 10.1109/tpami.2004.93 (confirmed). OA: https://iim.cs.tut.ac.jp/member/kanatani/papers/pamodel2.pdf
- Access: PARTIAL (secs. 6-9).
- Contribution: derivation of geometric AIC and geometric MDL under small-noise asymptotics; noise estimation from the general model; degeneracy-detection experiments.
- Key equations: G-AIC = J_hat + 2(N d + p) sigma^2 (19); G-MDL = J_hat - (N d + p) sigma^2 log(sigma/L)^2 (39); sigma_hat^2 = J_hat/(r N - p) (45, Remark 10); line/circle/ellipse and line/plane examples (sec. 9).
- Results: G-AIC sharp but sometimes keeps the general model; G-MDL strongly favours degenerate (simpler) models (Figs. 4-5).
- Limitations: Gaussian small-noise model; 2D and simple 3D examples only.
- Relevance: P1 (principled type selection).

**[Petitjean2002]** Petitjean, S. A survey of methods for recovering quadrics in triangle meshes. *ACM Computing Surveys* 34(2):211-262, 2002.
- DOI: 10.1145/508352.508354 (confirmed). HAL record inria-00100762 (blocked for automated access).
- Access: ABSTRACT.
- Contribution (abstract): survey of each subtask of extracting quadrics from triangulations (local geometry estimation, segmentation, fitting).
- Relevance: P2 (mesh-specific; acquisition request).

**[Nurunnabi2017]** Nurunnabi, A.; Sadahiro, Y.; Lindenbergh, R. Robust cylinder fitting in three-dimensional point cloud data. *ISPRS Archives* XLII-1/W1:63-70, 2017.
- DOI: 10.5194/isprs-archives-xlii-1-w1-63-2017 (confirmed). OA (ISPRS).
- Access: PARTIAL (abstract, secs. 1-3).
- Contribution: robust PCA for the axis plus LTS-trimmed Hyper circle fit.
- Results: 1000 quarter cylinders, R = 1 m, 10 % outliers: PCA-based method average radius 3.63 m, proposed 1.02 m.
- Limitations: axis from principal components requires elongated cylinders (my analysis: unsuitable for short holes or bosses).
- Relevance: P3. The journal follow-up [Nurunnabi2019, *Measurement* 138:632-651, DOI 10.1016/j.measurement.2019.01.095, ABSTRACT] reports, with 20 % clustered outliers, PCA radius 2.84 m and axis bias 9.65° against 1 m and 0.27° for the robust method.

**[Kaiser2019]** Kaiser, A.; Ybanez Zepeda, J. A.; Boubekeur, T. A survey of simple geometric primitives detection methods for captured 3D data. *Computer Graphics Forum* 38(1):167-196, 2019.
- DOI: 10.1111/cgf.13451 (confirmed). OA: HAL hal-04363076 (blocked for the tool).
- Access: ABSTRACT.
- Relevance: P3 (survey for scans; classification into stochastic, parameter-space and clustering families, as cited by [Raffo2022]).

**[Romanengo2022Fit4CAD]** Romanengo, C.; Raffo, A.; Qie, Y.; Anwer, N.; Falcidieno, B. Fit4CAD: A point cloud benchmark for fitting simple geometric primitives in CAD objects. *Computers & Graphics* 102:133-143, 2022.
- DOI: 10.1016/j.cag.2021.09.013 (confirmed).
- Access: ABSTRACT. 225 point clouds sampled from CAD objects, with training and test split and evaluation measures.
- Relevance: P2 (possible external test set).

**[VaradyEtAl1999]** Várady, T.; Benkő, P.; Kós, G.; Renner, G.; Weiß, V. Segmentation and surface fitting in reverse engineering. IFIP AICT, Springer, pp. 167-172, 1999.
- DOI: 10.1007/978-0-387-35392-0_17 (confirmed). Springer PDF downloaded.
- Access: PARTIAL (skimmed).
- Contribution: hierarchy of surface types (simple surfaces, then translational and rotational sweeps, then freeform); "direct segmentation" via Gaussian-sphere clustering and circle detection; functional decomposition into primary surfaces and features.
- Relevance: P3 (historical context of the Budapest pipeline).

### 3.3 Robust estimation

**[TorrZisserman2000]** Torr, P. H. S.; Zisserman, A. MLESAC: A new robust estimator with application to estimating image geometry. *Computer Vision and Image Understanding* 78(1):138-156, 2000.
- DOI: 10.1006/cviu.1999.0832 (confirmed). OA: Oxford ORA, https://ora.ox.ac.uk/objects/uuid:89cf013d-be86-44dc-b723-e997f04a3d02
- Access: PARTIAL (sections on MSAC, MLESAC and the comparison).
- Contribution: MSAC (truncated quadratic, a redescending M-estimator inside RANSAC, at no extra cost) and MLESAC (mixture likelihood with the mixing parameter estimated by EM).
- Results: MSAC and MLESAC outperform RANSAC and LMS on synthetic fundamental matrices; MLESAC slightly better but slower.
- Relevance: P2 (use MSAC scoring wherever sampling is used).

**[Chum2003]** Chum, O.; Matas, J.; Kittler, J. Locally optimized RANSAC. *DAGM 2003*, LNCS, pp. 236-243, 2003.
- DOI: 10.1007/978-3-540-45243-0_31 (confirmed). OA: https://cmp.felk.cvut.cz/~chum/papers/chum-DAGM03.pdf
- Access: PARTIAL (abstract, secs. 1, 3-5).
- Contribution: local optimisation (inner RANSAC, iterative least squares) applied to so-far-best hypotheses.
- Results: 2-3x speed-up and 10-20 % more inliers; standard RANSAC draws 2.5-3.3x the theoretically needed samples.
- Relevance: P2.

**[Raguram2013]** Raguram, R.; Chum, O.; Pollefeys, M.; Matas, J.; Frahm, J.-M. USAC: A universal framework for random sample consensus. *IEEE TPAMI* 35(8):2022-2038, 2013.
- DOI: 10.1109/tpami.2012.257 (confirmed).
- Access: ABSTRACT. Survey and unified framework, plus a C++ library (licence not verified).
- Relevance: P3.

### 3.4 Constraints, beautification, regularisation

**[Langbein2004SMI]** Langbein, F. C.; Gao, C. H.; Mills, B. I.; Marshall, A. D.; Martin, R. R. Topological and geometric beautification of reverse engineered geometric models. *ACM Symposium on Solid Modeling and Applications (SM 2004)*, Eurographics Association, pp. 255-260, 2004.
- DOI: not confirmed (EG handle 10.2312/sm20041398 did not resolve at doi.org). OA: https://diglib7.eg.org/bitstream/handle/10.2312/sm20041398/255-260_langbein.pdf
- Access: FULL.
- Contribution: complete beautification pipeline: 11 ordered topological repairs; approximate-symmetry-based regularity detection with automatically found consistent tolerances; priority-ordered greedy selection with a DOF-based solvability test; quasi-Newton least-squares solve; rebuild by re-intersection.
- Key equations / algorithm: approximate symmetry definition (sec. 4, tolerance-consistent equivalence on the distance set); Table 1 regularity types; steps I-V (sec. 2); solvability by dimension counting (sec. 5).
- Results: regularities detected vs selected on four models: 25/14, 152/33, 287/45, 144/23, with times (Fig. 2).
- Limitations: minor regularities often wrong; tolerance ambiguity is "fundamental" (sec. 7); topological changes decided before geometry; only low to medium complexity.
- Relevance: P1 (the most explicit algorithm for automatic constraint selection).

**[Langbein2004CAD]** Langbein, F. C.; Marshall, A. D.; Martin, R. R. Choosing consistent constraints for beautification of reverse engineered geometric models. *Computer-Aided Design* 36(3):261-278, 2004.
- DOI: 10.1016/s0010-4485(03)00108-8 (confirmed). OA author version listed at https://orca.cardiff.ac.uk/id/eprint/1849/1/choosing_constraints.pdf (bot challenge; not read).
- Access: METADATA. Content known only as summarised in [Langbein2004SMI] (secondary: Langbein2004SMI): priority computation and solvability test details.
- Relevance: P1 (acquisition request). Related, all confirmed via Crossref and METADATA only: Langbein, Mills, Marshall, Martin, Approximate geometric regularities, *Int. J. Shape Modeling* 7(2):129-162, 2001, DOI 10.1142/s0218654301000096; Recognizing geometric patterns for beautification of reconstructed solid models, *SMI 2001* pp. 10-19, DOI 10.1109/sma.2001.923370; Numerical methods for beautification of reverse engineered geometric models, *GMP 2002* pp. 159-168, DOI 10.1109/gmap.2002.1027507; Mills et al., Approximate symmetry detection for reverse engineering, *ACM SMA 2001* pp. 241-248, DOI 10.1145/376957.376985; Li, Langbein, Martin, Detecting design intent in approximate CAD models using symmetry, *CAD* 42(3):183-201, 2010, DOI 10.1016/j.cad.2009.10.001.

**[BenkoVarady2002]** Benkő, P.; Várady, T. Constrained fitting: a key issue in reverse engineering conventional parts. In *Digital Enterprise Challenges* (PROLAMAT 2001), IFIP AICT, Springer, pp. 95-105, 2002.
- DOI: 10.1007/978-0-387-35492-7_10 (confirmed). Springer PDF downloaded (open).
- Access: FULL.
- Contribution: constrained minimisation on the constraint manifold with a single projection step per iteration; sequential constraint processing that drops redundant or contradictory constraints; priority dependence demonstrated; efficient faithful representations with precomputed moment matrices; auxiliary objects; tangent-constrained line-arc profile fitting for extrusions and revolutions.
- Key equations: g(a) = sum_s alpha_s sum_p f(p, a_s)^2 on c(a) = 0 (sec. 1); f = h1(p)^T h2(a) with A = sum h1 h1^T (1.1); circle/sphere faithful efficient form with lines and planes as regular members (1.3).
- Limitations: priorities must be given; cones and tori lack an efficient faithful form; examples small.
- Relevance: P1 (short, open summary of the CAGD 2002 method in the local collection).

**[Werghi2002]** Werghi, N.; Fisher, R.; Ashbrook, A.; Robertson, C. Shape reconstruction incorporating multiple nonlinear geometric constraints. *Constraints* 7(2):117-149, 2002.
- DOI: 10.1023/a:1015105531094 (confirmed). OA preprint: https://homepages.inf.ed.ac.uk/rbf/PAPERS/nwconstpaper00.pdf
- Access: PARTIAL (secs. 1-5).
- Contribution: constraint taxonomy (intrinsic shape vs extrinsic relations: coincidence, inclusion, orientation, separation); penalty-based sequential unconstrained minimisation with LM.
- Key equations: F(p) = p^T H p with algebraic H (5-6); E = F + sum lambda_k C_k^2 (9); lambda_k(0) = F(p0)/C_k(p0) (10); algorithm in Fig. 7.
- Limitations: algebraic data term (bias); constraints user-specified; ill-conditioning for large lambda (handled with Broyden updates).
- Relevance: P2. The earlier journal paper [Werghi1999, *CAD* 31(6):363-399, DOI 10.1016/s0010-4485(99)00038-x] is METADATA only.

**[Fisher2004]** Fisher, R. B. Applying knowledge to reverse engineering problems. *Computer-Aided Design* 36(6):501-510, 2004.
- DOI: 10.1016/s0010-4485(03)00158-1 (confirmed). OA: Edinburgh report EDI-INF-RR-0209, https://www.inf.ed.ac.uk/publications/online/0209.pdf
- Access: FULL (report version).
- Contribution: summary of the Edinburgh knowledge-based approach: constrained fitting, knowledge-based feature extraction in noisy data, inference of occluded surfaces, Euclidean fitting, evolutionary search.
- Results: cylinder of true radius 60 mm: unconstrained fit 33-46 mm (elliptic), constrained 59.54 mm; Euclidean fit about 20x slower than Taubin, about 3000 points/s on a 500 MHz PC (secs. 2, 5).
- Limitations: relationships are hypothesised by a human (cooperative paradigm).
- Relevance: P2.

**[Kovacs2015]** Kovács, I.; Várady, T.; Salvi, P. Applying geometric constraints for perfecting CAD models in reverse engineering. *Graphical Models* 82:44-57, 2015.
- DOI: 10.1016/j.gmod.2015.06.002 (confirmed).
- Access: METADATA. No abstract reachable (ScienceDirect 403; aggregator pages blocked). Secondary (search-engine summary of an aggregator listing, unverified): automatic detection and enforcement of engineering constraints for models built from pre-segmented meshes, handled semi-automatically.
- Relevance: P1 (Critical acquisition request; the most recent integrated system from the Budapest group).

**[Karniel2005]** Karniel, A.; Belsky, Y.; Reich, Y. Decomposing the problem of constrained surface fitting in reverse engineering. *Computer-Aided Design* 37(4):399-417, 2005.
- DOI: 10.1016/j.cad.2004.06.015 (confirmed).
- Access: METADATA.
- Relevance: P2 (scalability of constrained fitting).

**[LiuPottmannWang2006]** Liu, Y.; Pottmann, H.; Wang, W. Constrained 3D shape reconstruction using a combination of surface fitting and registration. *Computer-Aided Design* 38(6):572-583, 2006.
- DOI: 10.1016/j.cad.2006.01.014 (confirmed).
- Access: ABSTRACT (Semantic Scholar).
- Contribution (abstract): squared-distance-minimisation framework that registers the data and adapts a constrained surface (fixed type, orthogonality and parallelism relations, kinematic surfaces) simultaneously, in a quasi-Newton scheme.
- Relevance: P2.

**[Monszpart2015]** Monszpart, A.; Mellado, N.; Brostow, G. J.; Mitra, N. J. RAPter: Rebuilding man-made scenes with regular arrangements of planes. *ACM TOG* 34(4), 2015.
- DOI: 10.1145/2766995 (confirmed). OA: HAL hal-01498225 (blocked for the tool).
- Access: ABSTRACT. Selection formulation balancing data fit against simplicity of the plane arrangement; prevents dominant orientations from absorbing less dominant ones.
- Relevance: P3 (planes and scans; concept of joint selection).

**[Oesau2016]** Oesau, S.; Lafarge, F.; Alliez, P. Planar shape detection and regularization in tandem. *Computer Graphics Forum* 35(1):203-215, 2016.
- DOI: 10.1111/cgf.12720 (confirmed). OA: HAL hal-01168394 (blocked for the tool).
- Access: ABSTRACT. Interleaved region growing and reinforcement of coplanar, parallel and orthogonal relations; evaluated on fidelity, coverage, regularity and time against efficient RANSAC.
- Relevance: P3. The CGAL implementation is GPL (from memory, unverified) and CGAL is excluded from the stack anyway.

### 3.5 Additional verified references (METADATA only; cited for context)

| Key | Citation | DOI (Crossref-confirmed) |
|---|---|---|
| Pratt1987 | Pratt, V. Direct least-squares fitting of algebraic surfaces. *SIGGRAPH Comput. Graph.* 21(4):145-152, 1987. Content only via [AlSharadqahChernov2009] (secondary). | 10.1145/37402.37420 |
| BenkoVarady2004 | Benkő, P.; Várady, T. Segmentation methods for smooth point regions of conventional engineering objects. *CAD* 36(6):511-523, 2004. | 10.1016/s0010-4485(03)00159-3 |
| PottmannRandrup1998 | Pottmann, H.; Randrup, T. Rotational and helical surface approximation for reverse engineering. *Computing* 60(4):307-322, 1998. | 10.1007/bf02684378 |
| Randrup1998 | Randrup, T. Approximation of surfaces by cylinders. *CAD* 30(10):807-812, 1998. | 10.1016/s0010-4485(98)00038-4 |
| Varady2007 | Várady, T.; Facello, M. A.; Terék, Z. Automatic extraction of surface structures in digital shape reconstruction. *CAD* 39(5):379-388, 2007. | 10.1016/j.cad.2007.02.011 |
| Tran2015 | Tran, T.-T.; Cao, V.-T.; Laurendeau, D. Extraction of cylinders and estimation of their parameters from point clouds. *Computers & Graphics* 46:345-357, 2015. | 10.1016/j.cag.2014.09.027 |
| Torr2002 | Torr, P. H. S. Bayesian model estimation and selection for epipolar geometry and generic manifold fitting. *IJCV* 50(1):35-61, 2002. | 10.1023/a:1020224303087 |
| Kanatani1998 | Kanatani, K. Geometric information criterion for model selection. *IJCV* 26(3):171-189, 1998. | 10.1023/a:1007948927139 |
| KanataniRangarajan2011 | Kanatani, K.; Rangarajan, P. Hyper least squares fitting of circles and ellipses. *CSDA* 55(6):2197-2208, 2011. | 10.1016/j.csda.2010.12.012 |
| BeslJain1988 | Besl, P. J.; Jain, R. C. Segmentation through variable-order surface fitting. *IEEE TPAMI* 10(2):167-192, 1988. | 10.1109/34.3881 |
| FischlerBolles1981 | Fischler, M. A.; Bolles, R. C. Random sample consensus. *CACM* 24(6):381-395, 1981. | 10.1145/358669.358692 |
| Lebeda2012 | Lebeda, K.; Matas, J.; Chum, O. Fixing the locally optimized RANSAC. *BMVC 2012*. | 10.5244/c.26.95 |
| BarathMatas2018 | Barath, D.; Matas, J. Graph-Cut RANSAC. *CVPR 2018*, 6733-6741. | 10.1109/cvpr.2018.00704 |
| Huber1964 | Huber, P. J. Robust estimation of a location parameter. *Ann. Math. Statist.* 35(1):73-101, 1964. | 10.1214/aoms/1177703732 |
| Rousseeuw1984 | Rousseeuw, P. J. Least median of squares regression. *JASA* 79(388):871-880, 1984. | 10.1080/01621459.1984.10477105 |
| ShakarjiSrinivasan2013 | Shakarji, C. M.; Srinivasan, V. Theory and algorithms for weighted total least-squares fitting of lines, planes, and parallel planes to support tolerancing standards. *JCISE* 13(3), 2013. | 10.1115/1.4024854 |
| ForbesMinh2012 | Forbes, A. B.; Minh, H. D. Generation of numerical artefacts for geometric form and tolerance assessment. *IJMQE* 3(3):145-150, 2012. | 10.1051/ijmqe/2012022 |
| Allaire2007 | Allaire, S. et al. Type-constrained robust fitting of quadrics ... *ICCV 2007*. | 10.1109/iccv.2007.4409163 |
| Yan2012 | Yan, D.-M.; Wang, W.; Liu, Y.; Yang, Z. Variational mesh segmentation via quadric surface fitting. *CAD* 44(11):1072-1082, 2012. | 10.1016/j.cad.2012.04.005 |
| Kos2000 | Kós, G.; Martin, R. R.; Várady, T. Methods to recover constant radius rolling ball blends in reverse engineering. *CAGD* 17(2):127-160, 2000. | 10.1016/s0167-8396(99)00043-6 |

---

## 4. Candidate algorithms for ReShape (my recommendation)

All components below can be built with NumPy/SciPy (`linalg.svd`, `linalg.eig`/`eigh`, `optimize.least_squares` with robust losses, `optimize.minimize` with `NonlinearConstraint`, `spatial.cKDTree`) and OpenCascade constructors (`gp_*`, `Geom_*Surface`, `Geom_SurfaceOfRevolution`, `Geom_SurfaceOfLinearExtrusion`, `Geom2dAPI_*` for profiles). All names are verified present in the capability report. Note: trimesh proximity queries fail without `rtree`, so use `cKDTree`.

### 4.1 Recommended initial implementation

1. **Samples per segmented region.** Use mesh vertices with area (Voronoi or one-third-of-incident-triangles) weights, and face normals with their areas. Do not integrate over triangle interiors for type-specific fits on CAD tessellations, because interior points carry chordal sag (sec. 2.1 note). Centre and scale the data to unit size before every eigenproblem [AndrewsSequin2014, sec. 6; GelfandGuibas2004, sec. 3.1].

2. **Recognition by kinematic analysis of the normals.**
   - Compute the line-element matrix M = sum w_i (n_i, x_i x n_i, x_i . n_i)(...)^T [Hofer2005], or at least the 6x6 slippage / line matrix [GelfandGuibas2004; Pottmann2004].
   - Normalise with the Taubin constraint (mean ||v(p_i)||^2 = 1) [AndrewsSequin2013] rather than the unit-vector constraint.
   - Read the type hypotheses and the initial axis, apex or direction from the null-space dimension and from the spiral-centre test (cone vertex vs cylinder at infinity).
   - Use the null space also as a stability measure: a large ratio between small eigenvalues means an ill-posed fit.

3. **Type-specific direct fits for initial values.**
   - Plane: SVD [Shakarji1998].
   - Sphere: Hyper or Taubin algebraic fit [AlSharadqahChernov2009].
   - Cylinder: project onto the plane perpendicular to the kinematic axis, then Hyper circle fit.
   - Cone: apex from the scaling field or from least-squares tangent-plane intersection [AndrewsSequin2014, sec. 4.3; Raffo2022], then half-angle from a 2D line fit in the meridian plane.
   - Torus: axis from the rotational field, then a circle fit of the meridian section (Lukács-style initialisation, local collection).

4. **Geometric refinement.** Levenberg-Marquardt / TRF ODF with the Shakarji distance functions and analytic Jacobians (`least_squares(method='lm' or 'trf')`). For near-degenerate cases use the Lukács/Marshall faithful curvature parameterisation (k to 0 is regular) instead of radius or half-angle parameters. Restart once from the converged solution, as in NIST ATS. Use a bounded-influence loss (`soft_l1` or `huber`) with its scale set to the export chordal tolerance to suppress boundary leakage.

5. **Model selection.** Fit all hypotheses allowed by the kinematic step in the nested order plane, sphere, cylinder, cone, torus. Choose with G-AIC (As-Is) or G-MDL (Design Intent), sigma taken from the known tessellation or export tolerance when available, otherwise from the most general well-conditioned fit [Kanatani2004]. Add explicit degeneracy rules: cone with half-angle below a threshold or apex distance greater than c x patch size, demote to cylinder; cylinder or sphere radius greater than c x patch size with planar residual within tolerance, demote to plane; torus with minor radius close to major radius or very large radius, demote to sphere or cylinder.

6. **Surfaces of revolution and extrusion.** When the kinematic step gives k = 1 (rotation or translation only), project into the meridian or sweep plane. Fit a constrained line-arc profile with tangency constraints at smooth joints [BenkoVarady2002, sec. 2.2], falling back to a 2D B-spline (`Geom2dAPI_PointsToBSpline`). Build `Geom_SurfaceOfRevolution` or `Geom_SurfaceOfLinearExtrusion`.

7. **Validation harness (metrology style).** Synthetic surfaces with known parameters, tessellated at controlled chordal tolerances (including narrow arcs, small cone angles, partial tori). Check the gradient of J at the optimum [Shakarji1998, App. B]. Compare parameters with ground truth. Optionally cross-check fitted faces with OCC `ShapeAnalysis_CanonicalRecognition` after converting to NURBS (its internal algorithm was not reviewed here).

8. **Constraints.**
   - Design-Intent mode: Langbein-style detection by clustering directions, axes, radii and distances with automatically found consistent tolerances; priority-ordered greedy selection with a solvability check [Langbein2004SMI]. Add one statistical acceptance test (my proposal): accept a constraint only if the increase in residual it causes is below the tolerance-based bound. Solve jointly with SLSQP / trust-constr (`minimize` with `NonlinearConstraint`), or with the Benkő-Várady tangent-space Newton step for large systems.
   - As-Is mode: enforce only intrinsic surface type; detect and report relations, do not enforce them.

### 4.2 Alternatives
- Hough voting in canonical pose [Raffo2022; Romanengo2023] for noisy scans or uncertain segmentation (GPL MATLAB reference; would be a re-implementation).
- RANSAC with MSAC scoring and LO refinement [TorrZisserman2000; Chum2003] when segmentation is unreliable; efficient RANSAC (local collection, Schnabel 2007) for unsegmented point sets.
- Eberly's projected-triangle-area axis search for cylinders on meshes [Eberly2024, sec. 7.8] as a cheap second opinion on the axis.
- Penalty method with increasing weights [Werghi2002] as a simpler constrained solver; it has known ill-conditioning.

### 4.3 Future improvements
- HEIV / iterative AML instead of a one-shot Taubin fit [AndrewsSequin2013]; Hyper LS for quadric sections [KanataniRangarajan2011].
- Parameter covariance from the ODF Jacobian, extended with Forbes's structured-uncertainty treatment [Forbes2006], to set constraint-acceptance and type-selection thresholds per face.
- Joint registration-plus-constrained fitting [LiuPottmannWang2006] for multi-part assemblies.
- Generalised linear fields (v = A p + c) [AndrewsSequin2013] for ellipsoidal or scaled features, rarely needed in mechanical CAD.
- Learned or Hough-based detectors only if benchmarks on ReShape data show a clear gain; nothing reviewed here shows a clear gain on clean CAD tessellations.

---

## 5. Acquisition requests

| # | Title / authors / year / venue | DOI | Links | Why it matters / problem | Priority |
|---|---|---|---|---|---|
| 1 | Applying geometric constraints for perfecting CAD models in reverse engineering. Kovács, I.; Várady, T.; Salvi, P. 2015. *Graphical Models* 82:44-57 | 10.1016/j.gmod.2015.06.002 | https://doi.org/10.1016/j.gmod.2015.06.002 (no OA found) | Most recent integrated constraint detection and enforcement system for mesh-based RE; auto-detection thresholds; the core of question E | Critical |
| 2 | Choosing consistent constraints for beautification of reverse engineered geometric models. Langbein, F. C.; Marshall, A. D.; Martin, R. R. 2004. *CAD* 36(3):261-278 | 10.1016/s0010-4485(03)00108-8 | OA author version: https://orca.cardiff.ac.uk/id/eprint/1849/1/choosing_constraints.pdf (blocked to tools; a browser download should work) | Priority function and solvability test details for automatic constraint selection | Critical |
| 3 | Robust segmentation of primitives from range data in the presence of geometric degeneracy. Marshall, D.; Lukács, G.; Martin, R. 2001. *IEEE TPAMI* 23(3):304-314 | 10.1109/34.910883 | IEEE Xplore; Cardiff ORCA record 1825 | Faithful, degeneracy-robust fitting of spheres, cylinders, cones, tori (journal version of the local Lukács 1998 paper) | Critical |
| 4 | Orthogonal distance fitting of implicit curves and surfaces. Ahn, S. J.; Rauh, W.; Cho, H. S.; Warnecke, H.-J. 2002. *IEEE TPAMI* 24(5):620-638; and Ahn, *Least Squares Orthogonal Distance Fitting of Curves and Surfaces in Space*, LNCS 3151, Springer 2004 | 10.1109/34.1000237; 10.1007/978-3-540-28627-1 | IEEE Xplore; SpringerLink | General ODF algorithms and parameter grouping; convergence and implementation details for the ODF stage | High |
| 5 | Segmentation methods for smooth point regions of conventional engineering objects. Benkő, P.; Várady, T. 2004. *CAD* 36(6):511-523 | 10.1016/s0010-4485(03)00159-3 | ScienceDirect | Local indicators and statistical similarity tests; hypothesis ordering for smooth regions (question C) | High |
| 6 | A survey of methods for recovering quadrics in triangle meshes. Petitjean, S. 2002. *ACM Computing Surveys* 34(2):211-262 | 10.1145/508352.508354 | ACM DL; HAL inria-00100762 | Mesh-specific normal and curvature estimation and quadric recovery survey | High |
| 7 | Rotational and helical surface approximation for reverse engineering. Pottmann, H.; Randrup, T. 1998. *Computing* 60(4):307-322 | 10.1007/bf02684378 | SpringerLink | Original linear-complex method and profile computation for revolution surfaces | High |
| 8 | Decomposing the problem of constrained surface fitting in reverse engineering. Karniel, A.; Belsky, Y.; Reich, Y. 2005. *CAD* 37(4):399-417 | 10.1016/j.cad.2004.06.015 | ScienceDirect | Scalability of constrained fitting for large models | High |
| 9 | Object reconstruction by incorporating geometric constraints in reverse engineering. Werghi, N.; Fisher, R.; Robertson, C.; Ashbrook, A. 1999. *CAD* 31(6):363-399 | 10.1016/s0010-4485(99)00038-x | ScienceDirect | Journal version with quadric constraints and experiments | Medium |
| 10 | Uncertainty evaluation associated with fitting geometric surfaces to coordinate data. Forbes, A. B. 2006. *Metrologia* 43(4):S282-S290; and Forbes, NPL Report DITC 140/89 (1989) | 10.1088/0026-1394/43/4/s16 | IOP | Parameter uncertainty for thresholds; reference parameterisations of geometric elements | Medium |
| 11 | Planar shape detection and regularization in tandem (Oesau, Lafarge, Alliez 2016, *CGF* 35(1)); RAPter (Monszpart et al. 2015, *ACM TOG* 34(4)) | 10.1111/cgf.12720; 10.1145/2766995 | HAL hal-01168394; hal-01498225 (OA, blocked to tools) | Quantitative evidence on regularisation vs fidelity trade-off | Medium |
| 12 | Bayesian model estimation and selection for epipolar geometry and generic manifold fitting. Torr, P. H. S. 2002. *IJCV* 50(1):35-61; and Kanatani 1998 *IJCV* 26(3):171-189 | 10.1023/a:1020224303087; 10.1023/a:1007948927139 | SpringerLink | GRIC and G-AIC derivations for type selection | Medium |
| 13 | Automatic extraction of surface structures in digital shape reconstruction. Várady, T.; Facello, M. A.; Terék, Z. 2007. *CAD* 39(5):379-388 | 10.1016/j.cad.2007.02.011 | ScienceDirect | Structure (primary surfaces, blends) extraction in a commercial-grade pipeline | Medium |
| 14 | Extraction of cylinders and estimation of their parameters from point clouds. Tran, T.-T.; Cao, V.-T.; Laurendeau, D. 2015. *Computers & Graphics* 46:345-357 | 10.1016/j.cag.2014.09.027 | ScienceDirect | Cylinder-specific recognition and parameter estimation | Low |
| 15 | Langbein, F. C. *Beautification of Reverse Engineered Geometric Models*. PhD thesis, Cardiff University, 2003 | not confirmed | URL cited in [Langbein2004SMI] returns 404 | Full details of regularity detection and selection | Low |
| 16 | ISO 10360-6:2001, Estimation of errors in computing Gaussian associated features | n/a (standard) | ISO | Reference data sets and acceptance criteria for fitting software (details from memory, unverified) | Low |

---

## 6. Open questions and contradictions

1. **Geometric vs best algebraic fit.** [AlSharadqahChernov2009] report that the Hyper algebraic circle fit had lower MSE than the geometric (ODF) fit. [Fisher2004] and metrology practice [Shakarji1998] treat Euclidean fitting as the gold standard. The circle result is second order in the noise and has not been extended to cylinders, cones or tori in 3D. For noise-free tessellations both should agree; the question matters only for scans and deformed meshes.
2. **Vertices vs integrated error on meshes.** [AndrewsSequin2014] recommend integrating over triangles to avoid degenerate general-quadric fits on sparse meshes. For CAD tessellations whose vertices are exact, integration introduces chordal bias (my analysis). No paper reviewed resolves this for type-specific fitting.
3. **Type selection without a complexity penalty.** [Raffo2022] and the SHREC 2022 Hough method pick the lowest normalised error, while [Kanatani2004] shows the need for penalised criteria and the very different behaviour of G-AIC and G-MDL. No study evaluates information criteria for CAD primitive selection on tessellated or FEA meshes, where residuals are systematic.
4. **Normalisation of kinematic fits.** [GelfandGuibas2004] centre and scale patches to unit radius and use unit-norm eigenvectors; [AndrewsSequin2013] show that unit-constraint fits remain basis-dependent and fail on boxes and cones at some scales. Hofer et al. also use a unit constraint, with data scaled to about unit size. The practical impact on clean CAD meshes is not quantified.
5. **Heuristic thresholds everywhere.** g = 100-300 [GelfandGuibas2004]; lambda_3/lambda_2 > lambda_2/lambda_1 [Hofer2005]; t_cyl = 1e-6 [AndrewsSequin2014]; 2 % and 5 % of bounding-box sizes [Raffo2022]; 1-3 % [Romanengo2023]. None is derived from a noise or tolerance model; all depend on data scale or sampling.
6. **Cone vs cylinder and torus degeneracies** are repeatedly reported as the hardest cases [Shakarji1998 sec. 4; Romanengo2022SHREC]. Three distinct remedies exist (faithful curvature parameterisation, spiral-centre test, scaling-parameter threshold), and they have never been compared on the same data.
7. **Constraint priority and consistency.** [BenkoVarady2002] show that the final geometry depends on constraint order; [Langbein2004SMI] report that minor regularities are often wrong and that tolerance ambiguity is fundamental. No reviewed method gives a principled, global (non-greedy) selection with a statistical acceptance test.
8. **No evidence on deformed geometry.** I found no publication measuring how constraint enforcement or type idealisation distorts genuinely deformed or worn parts, or providing an As-Is vs Design-Intent protocol. Langbein et al. list wear among the inaccuracies that beautification removes, which is the opposite of what As-Is reconstruction needs.
9. **Pratt vs Taubin.** [Taubin1991] considered Pratt's simple fit comparable in robustness and planned a comparison; [AlSharadqahChernov2009] later showed the Taubin circle fit has half the essential bias of Pratt's.
10. **Widely used library fits are biased.** Eberly's cylinder fit uses a Kåsa-type algebraic error [Eberly2024, eq. 76] and a full-frustum cone initialiser. The geomfitty library used by SHREC participants has no cone fit. Library choice should therefore be validated on partial-arc test cases before adoption.
