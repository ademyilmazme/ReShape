# 02 — Mathematical foundations

This document collects the mathematics that the recommended methods rest on, in one
consistent notation, with a pointer to the source of every formula. It is a
reference for implementers. The surrounding discussion (which method to use, and
why) is in the stage documents 03–09 and in
[10_algorithm_comparison.md](10_algorithm_comparison.md).

**How to read the citations.**

- `[Lukacs1998, Eq. 13]` means equation 13 as numbered in the paper. Page numbers
  and verbatim context are in the review of that paper in [papers/](papers/). The
  review also defines every symbol in the paper's own notation.
- **Reviewer derivation**: a result derived by the reviewer of a paper, not printed
  in the paper. These are marked, and each was checked numerically.
- **ReShape derivation**: derived for this project. Numerical evidence is in
  [support/](support/).
- Unmarked formulas are standard results that are quoted only to fix notation.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $\mathbf p_i\in\mathbb R^3$, $i=1..m$ | data points (for ReShape: mesh vertices, see Section 9) |
| $\mathbf n_i$ | unit normal estimate at $\mathbf p_i$ |
| $w_i\ge 0$ | per-point weight (for example the vertex's share of triangle area) |
| $\mathbf s$ | parameter vector of one surface |
| $d(\mathbf s,\mathbf p)$ | true signed Euclidean distance of $\mathbf p$ from surface $\mathbf s$ |
| $f(\mathbf s,\mathbf x)=0$ | implicit equation of the surface family |
| $\tilde d(\mathbf s,\mathbf p)$ | approximation of $d$ used for fitting |
| $\langle\cdot,\cdot\rangle$, $\times$, $\lvert\cdot\rvert$ | inner product, cross product, Euclidean norm |
| $k$ | curvature ($1/\text{radius}$) |
| $\mathbf a$ | unit axis direction |

## 2. Algebraic, geometric and faithful distances

### 2.1 Three ways to measure misfit

For a surface family given implicitly by $f(\mathbf s,\mathbf x)=0$, a least-squares fit
minimises $\sum_i w_i\,r_i^2$ for some residual $r_i$. Three choices appear in the
literature:

| Residual | Definition | Property |
|---|---|---|
| algebraic | $r_i=f(\mathbf s,\mathbf p_i)$ | zero on the surface, but its value off the surface depends on the arbitrary scaling of $f$ and on position; biased fits, especially on partial patches [Lukacs1998, Sec. 3 and 5, citing Rosin for ellipses] |
| geometric (orthogonal) | $r_i=d(\mathbf s,\mathbf p_i)$ | the quantity engineers care about; nonlinear, and for some parametrisations singular in limiting cases |
| faithful | $r_i=\tilde d(\mathbf s,\mathbf p_i)$ with $\tilde d=0$ where $d=0$ and $\partial\tilde d/\partial\mathbf s=\partial d/\partial\mathbf s$ there | same minimiser as the geometric fit to first order near a good fit, cheaper and better conditioned [Lukacs1998, Sec. 4] |

For right circular cylinders and cones there is no linear (algebraic) method,
because the conditions that make a general quadric a right cylinder or cone are not
quadratic in its coefficients; general quadric fits usually return a different
surface type [Lukacs1998, Sec. 5].

### 2.2 The faithful construction

Lukács, Martin and Marshall write the true distance in the form

$$
d(\mathbf s,\mathbf p)=\sqrt{g}-h \qquad\text{[Lukacs1998, Eq. 5]}
$$

and replace it by

$$
\tilde d=\frac{g-h^2}{2h}=d+\frac{d^2}{2h} \qquad\text{[Lukacs1998, Eq. 6]},
$$

minimising $\sum_i\tilde d^{\,2}(\mathbf s,\mathbf p_i)$ [Eq. 7]. The alternative of
minimising $\sum(g-h^2)^2$ fits the squared distance, which overweights distant
points and flattens the objective near the solution [Sec. 4].

Size of the approximation error (reviewer derivation R1, P07 review): for sphere,
cylinder and torus $h=1/k$, so

$$
\tilde d=d\left(1+\tfrac{k\,d}{2}\right).
$$

The relative error is half the ratio of residual to radius. It is negligible for the
residuals of a correct fit on clean data (vertex residuals near $10^{-8}$ of the
size, Section 9), but not when the residual is a noticeable fraction of a small
radius (a 0.5 mm deviation on a 2 mm fillet distorts the residual by 12.5 %). **Final
deviation reports must therefore use the exact distance $d$, not $\tilde d$.**

### 2.3 Origin-relative, curvature-based parametrisation

Every surface is described relative to a chosen origin (in practice a *base point*
on the data) by the surface point $\varrho\mathbf n$ nearest to it, or whose normal
line passes through it, the unit normal $\mathbf n$ at that point, its curvature(s),
and the axis direction. Unit vectors are written in polar angles,

$$
\mathbf n=(\cos\varphi\sin\vartheta,\ \sin\varphi\sin\vartheta,\ \cos\vartheta)
\qquad\text{[Lukacs1998, Eq. 14]},
$$

which removes all equality constraints. Because curvature $k$ replaces the radius,
the limit of a flat surface is $k\to 0$, an interior point of the parameter space,
not a point at infinity. This is what makes the fits usable for *model selection*:
fitting a cylinder to a flat region returns $k\approx0$ instead of a diverging axis
position.

With $\widehat{\mathbf p}=\mathbf p-\varrho\mathbf n$ [Eq. 12]:

| Surface | Parameters | Faithful residual | Source |
|---|---|---|---|
| plane | $\varrho,\varphi,\vartheta$ | $\tilde d=\varrho-\langle\mathbf p,\mathbf n\rangle$ (exact) | limit $k\to0$ of the next two rows [Lukacs1998, p. 10] |
| sphere | $\varrho,\varphi,\vartheta,k$ | $\tilde d=\tfrac k2\lvert\widehat{\mathbf p}\rvert^2-\langle\widehat{\mathbf p},\mathbf n\rangle$ | [Lukacs1998, Eq. 13] |
| cylinder | $\varrho,\varphi,\vartheta,\alpha,k$ | $\tilde d=\tfrac k2\lvert\widehat{\mathbf p}\times\mathbf a\rvert^2-\langle\widehat{\mathbf p},\mathbf n\rangle$, with $\mathbf a=\mathbf n^\vartheta\cos\alpha+\overline{\mathbf n^\varphi}\sin\alpha$ | [Lukacs1998, Eqs. 18–20] |
| cone | $\varrho,\varphi,\vartheta,k,\sigma,\tau$ | $\tilde d=\dfrac{\tfrac k2\left(\lvert\mathbf n\times\mathbf a\rvert^2\lvert\widehat{\mathbf p}\rvert^2-\langle\widehat{\mathbf p},\mathbf a\rangle^2\right)-\langle\widehat{\mathbf p},\mathbf n\rangle\lvert\mathbf n\times\mathbf a\rvert^2}{k\langle\widehat{\mathbf p},\mathbf a\rangle\langle\mathbf n,\mathbf a\rangle+\lvert\mathbf n\times\mathbf a\rvert^2}$ | [Lukacs1998, Eq. 27] |
| torus | $\varrho,\varphi,\vartheta,k,s,\sigma,\tau$ and sheet $\epsilon=\pm1$ | $\tilde d=\tilde d_0-\delta_\epsilon$ with $\tilde d_0$ the sphere residual and $\delta_\epsilon=\left(\tfrac ks-1\right)\left[\epsilon\operatorname{sign}\!\left(\tfrac{k^2}{s}-k\right)\lvert(\widehat{\mathbf p}-\mathbf n/s)\times\mathbf a\rvert\,\lvert\mathbf n\times\mathbf a\rvert+\langle(\widehat{\mathbf p}-\mathbf n/s)\times\mathbf a,\mathbf n\times\mathbf a\rangle\right]$ | [Lukacs1998, Eqs. 28–29] |

In the cone, $k$ is the curvature whose centre lies on the axis; in the torus that
role is played by $s$, and $k$ is the minor-circle curvature [Lukacs1998, pp. 10, 12].

**Independent check.** `support/check_fitting_formulas.py` implements every row of
this table and verifies, on random parameters, that the residual vanishes on the
surface, that its parameter gradient equals that of the exact distance there, and
that $\tilde d=d+d^2/(2h)$ off the surface (all agreements $\le 7\times10^{-8}$,
report in [support/check_fitting_formulas_report.md](support/check_fitting_formulas_report.md)).
The reviewer of P07 transcribed the equations independently from the PDF and found no
disagreement with the script.

### 2.4 Limits, degeneracies and pitfalls

Limits verified by the check script:

| Limit | Result | Numerical gap |
|---|---|---|
| sphere, cylinder: $k\to0$ | plane residual $\varrho-\langle\mathbf p,\mathbf n\rangle$ | $6\times10^{-12}$ at $k=10^{-12}$ |
| cone with $\langle\mathbf n,\mathbf a\rangle=0$ | cylinder residual | $7\times10^{-16}$ |
| torus with $k=s$ | sphere residual | 0 |
| torus with $k\to0$ | exact cone distance [Lukacs1998, Eq. 24], **only on the matching sheet**: $\epsilon=-1$ for $k\to0^+$, $\epsilon=+1$ for $k\to0^-$ | $1.6\times10^{-8}$ on the matching sheet, 3.6 on the other |
| torus with $s\to0$ (major radius $\to\infty$) | cylinder [Lukacs1998, p. 13], **singular in floating point** | identity error $1.7\times10^{-6}$ at $s=10^{-5}$, $1.5\times10^{-2}$ at $s=10^{-7}$, 180 at $s=10^{-9}$ (unit-scale data) |

Implementation consequences:

1. **Torus sheet selector.** The selector must change with the sign of $k$. A
   continuous choice is $\epsilon=\operatorname{sign}(k(k-s))$, re-evaluated at every
   iteration [Lukacs1998, Sec. 6; reviewer analysis in the P07 review]. With
   $\epsilon$ fixed, the residual is discontinuous across $k=0$.
2. **Torus near a cylinder.** Test the cylinder hypothesis before the torus, and
   reject the torus when $\lvert s\rvert$ is below a scale-dependent bound (an open
   item, see [14_open_research_questions.md](14_open_research_questions.md)). A bent
   cylinder in a deformed part is the typical case.
3. **Cone denominator.** The denominator of Eq. 27 equals
   $k\langle\mathbf n,\mathbf a\rangle\langle\mathbf p-\mathbf c,\mathbf a\rangle$
   (reviewer derivation R5, P07 review) and vanishes on the plane through the apex
   perpendicular to the axis. Data on both nappes, or near the apex, must be
   excluded or the cone rejected.
4. **Polar-angle singularities.** Eq. 14 and the axis parametrisations are singular
   at the poles ($\vartheta\in\{0,\pi\}$). Rotate the working frame so that the
   initial $\mathbf n$ and $\mathbf a$ lie near the equator before iterating
   (reviewer observation in the P07 review; not discussed by the paper).
5. **Scaling.** The parameter vector mixes a length, angles and curvatures. Translate
   to the base point and scale the data to unit size before calling
   Levenberg–Marquardt.

### 2.5 Closed forms that the nonlinear fits can start from

- **Pratt's sphere fit equals the faithful sphere fit.** Minimising
  $\sum_i\left(A\lvert\mathbf p_i\rvert^2+D x_i+E y_i+F z_i+G\right)^2$ subject to
  $D^2+E^2+F^2-4AG=1$ [Pratt 1987, as Lukacs1998 Eqs. 8–9] is a generalised
  eigenvalue problem. Expanding Eq. 11 shows that the faithful sphere residual *is*
  Pratt's residual with $A=k/2$, $(D,E,F)=-(1+k\varrho)\mathbf n$,
  $G=\varrho+\tfrac k2\varrho^2$, and these coefficients satisfy Pratt's constraint
  identically (reviewer derivation R2, P07 review, verified to $9\times10^{-16}$).
  Pratt's closed-form solution is therefore the global minimiser of the faithful
  sphere objective. The paper itself calls the two only "basically equivalent", and
  its claim that Pratt's terms diverge as $k\to0$ does not hold under the
  $B^2+C^2-4AD=1$ normalisation (it does under $A=1$).
- **Separable curvature.** The sphere and cylinder residuals are affine in $k$,
  $\tilde d_i=k\,u_i-v_i$. With the other parameters fixed,
  $k^\ast=\sum_iu_iv_i/\sum_iu_i^2$ (reviewer derivation R3, P07 review; the paper
  states the separability without the formula [Lukacs1998, p. 9]). This gives the
  initial curvature and enables variable projection.
- **Initial values from normals** [Lukacs1998, Sec. 6]: choose a base point with a
  reliable normal as origin ($\varrho=0$, $\mathbf n$ from the estimate), the axis
  from one of the direction estimators of Section 3, and the curvature from the
  separable formula.

## 3. Direction and axis estimation from normals

These estimators give the axis of an extrusion, a cylinder, a cone or a surface of
revolution directly from the normals of a region. They are the initialisers of the
nonlinear fits and the main recognition tests for swept surfaces.

### 3.1 Translational (extrusion) direction

The normals of a translational surface are all perpendicular to the sweep
direction. The direction minimises

$$
\sum_i\langle\mathbf n_i,\mathbf d\rangle^2,\qquad\lvert\mathbf d\rvert=1
\qquad\text{[Benko2001, (E2) in the P03 review]},
$$

so $\mathbf d$ is the eigenvector of the smallest eigenvalue of
$N=\sum_iw_i\mathbf n_i\mathbf n_i^T$. Reviewer interpretation (P03 review): the
smallest eigenvalue, relative to the others, measures how translational the region
is; the paper does not state the acceptance test. Eigenvalue pattern of $N$ for the
basic types (ReShape interpretation, standard Gauss-map reasoning):

| Region | Normals on the Gauss sphere | Eigenvalues of $N$ (normalised) |
|---|---|---|
| plane | one point | $(0,0,1)$ |
| extrusion, cylinder | great circle | $(0,\lambda_2,\lambda_3)$ with $\lambda_2>0$ |
| cone | small circle | three non-zero |
| sphere, freeform | spread over an area | three non-zero |

### 3.2 Rotational axis by line geometry

Every normal line of a surface of revolution meets the axis (possibly at infinity).
Writing the normal line through $\mathbf p_i$ with direction $\mathbf d_i$ in Plücker
coordinates $(\mathbf d_i,\bar{\mathbf d}_i)$ with momentum
$\bar{\mathbf d}_i=\mathbf d_i\times\mathbf p_i$, the axis $(\mathbf a,\bar{\mathbf a})$
minimises

$$
\sum_i\left[\langle\bar{\mathbf d}_i,\mathbf a\rangle+\langle\mathbf d_i,\bar{\mathbf a}\rangle\right]^2
\quad\text{s.t.}\quad\lvert\mathbf a\rvert=1,\ \langle\mathbf a,\bar{\mathbf a}\rangle=0
\qquad\text{[Benko2001, (E3) in the P03 review; after Pottmann and Randrup]}.
$$

The residual is the product of the distance between the lines and the sine of their
angle. This is the measure that neither penalises normal lines parallel to the axis
nor overweights lines near it [Benko2001, Sec. 3.2]. Solution: drop the Plücker
condition, solve the resulting generalised eigenvalue problem, then iterate with the
full constraint; three or four iterations generally suffice [Benko2001, Sec. 3.2].

### 3.3 Cylinder axis from the normal-variation tensor

On a triangle mesh, normals change only across edges. Attene et al. integrate the
change over the internal edges of a cluster:

$$
Cov_c=\sum_i\lvert e_i\rvert\,\beta(e_i)\,\bar e_i\bar e_i^{\,T}
\qquad\text{[Attene2006, (E7) in the P06 review]},
$$

with $\bar e_i$ the unit edge direction and $\beta(e_i)$ the signed dihedral angle
(positive convex, negative concave). The axis is the eigenvector of the *largest*
eigenvalue, the direction of minimal normal variation. The authors report that this
is more robust to noise in small clusters than fitting a plane to the Gaussian image
[Attene2006, Sec. 5.3]. Reviewer observation (P06 review): because $\beta$ is signed,
the "largest eigenvalue" rule picks the wrong direction for concave cylinders
(holes). ReShape suggestion, to be tested: use the eigenvalue of largest magnitude,
or $\lvert\beta\rvert$ in place of $\beta$.

### 3.4 Cone apex and axis

The apex $\mathbf c$ lies in every tangent plane, so it minimises
$\sum_i\langle\mathbf n_i,\mathbf c-\mathbf p_i\rangle^2$, a $3\times3$ linear system.
Cone normals lie on a small circle of the Gauss sphere, $\langle\mathbf a,\mathbf n\rangle=c$,
so a plane fit to the normals gives the axis $\mathbf a$ and $\lvert c\rvert=\sin\psi$
for half angle $\psi$. The paper describes this procedure in words [Benko2001, Sec. 3];
the formulas are reviewer interpretation (P03 review). Bénière et al. use the same
Gaussian-image plane for cylinders and cones [Beniere2013, P01 review].

## 4. Planar profiles: lines and arcs under tangency

Extrusion and revolution profiles are chains of lines and circular arcs. In Pratt's
form

$$
A(x^2+y^2)+Bx+Cy+D=0,\qquad B^2+C^2-4AD=1
\qquad\text{[Benko2001, (E4)]},
$$

the left side approximates the signed distance, a line is the regular case $A=0$,
the centre is $(-B/2A,-C/2A)$ and the radius $1/(2\lvert A\rvert)$. Tangency of two
circles and of a line ($l$) and a circle ($c$):

$$
(A_1B_2-A_2B_1)^2+(A_1C_2-A_2C_1)^2-(A_2\pm A_1)^2=0,
\qquad
B_lB_c+C_lC_c-2D_lA_c\pm1=0
\qquad\text{[Benko2001, (E5), (E6)]}.
$$

The reviewer of P03 checked both against the circle geometry (centre distance equal
to the sum or difference of radii; centre-to-line distance equal to the radius). The
sign encodes internal versus external tangency and the
side of the line; the paper does not say how it is chosen. All elements of a closed
profile must be fitted *simultaneously* under all tangency constraints: fitting each
element tangent to the previous one accumulates error and can contradict itself on a
closed profile [Benko2001, Sec. 4.2].

## 5. Constrained simultaneous fitting

### 5.1 Problem

Collect the parameters of all primary objects (fitted to data) and auxiliary objects
(construction objects such as a common vertex or a symmetry plane) in $\mathbf x$.
Minimise

$$
f(\mathbf x)=\sum_i\alpha_i\sum_jd(p_{ij},s_i)^2\quad\text{subject to}\quad\mathbf c(\mathbf x)=\mathbf 0
\qquad\text{[Benko2002, Sec. 3.1]},
$$

where the constraint list $\mathbf c$ may be redundant or inconsistent and is ordered
by priority. Weights $\alpha_i$: 1, the reciprocal of the point count, the area per
point, or application specific [Benko2002, p. 8].

### 5.2 Sequential elimination (Benkő et al.)

At the current estimate $\mathbf x_0$, linearise the constraints and approximate $f$
quadratically:

$$
\mathbf c(\mathbf x_0+\mathbf d)\approx\mathbf c(\mathbf x_0)+\mathbf c'(\mathbf x_0)\mathbf d,
\qquad
f(\mathbf x_0+\mathbf d)\approx f(\mathbf x_0)+f'(\mathbf x_0)\mathbf d+\tfrac12\mathbf d^Tf''(\mathbf x_0)\mathbf d
\qquad\text{[Benko2002, Eqs. 1–2]}.
$$

With $\tilde{\mathbf d}=(\mathbf d,1)$ and $C=[\mathbf c'\,|\,\mathbf c]$ the step
solves $\min\tilde{\mathbf d}^TA\tilde{\mathbf d}$ subject to $C\tilde{\mathbf d}=0$
[Eqs. 3–4]. The constraint rows are eliminated one at a time **in priority order**,
each time solving for the variable with the largest coefficient, which builds
$\tilde{\mathbf d}=M\mathbf d^\ast$ with $CM=0$ [Eq. 5]. During elimination:

| Reduced row | Meaning | Action |
|---|---|---|
| all entries zero within tolerance | implied by earlier constraints | skip silently |
| only the constant term non-zero | contradicts earlier constraints | drop, report to the user, and remove all other equations of the same geometric constraint (with rewinding) |

[Benko2002, Sec. 3.3]. The reduced, unconstrained quadratic is then solved for the
free variables. Lagrange multipliers are the textbook alternative but handle
dependent constraints poorly [Benko2002, Sec. 3.2].

### 5.3 Separable residuals

If each residual can be written $d(p,\mathbf x)=S(\mathbf x)^TP(p)$
[Benko2002, Eq. 6], then

$$
e(\mathbf x)=S(\mathbf x)^T\Big(\sum_pP(p)P(p)^T\Big)S(\mathbf x),
$$

and the data matrix $\sum_pPP^T$ is accumulated once before iterating, so the cost
of each iteration is independent of the number of points [Benko2002, Sec. 3.5].
For ReShape's dense meshes this is the main efficiency argument for this
formulation. The reviewer of P09 flags possibly misprinted $S$ vectors for cone and
torus and two table entries (P09 review, Sec. 13); these must be rederived before
use.

### 5.4 Relation-graph regularisation (GlobFit)

Li et al. solve, per stage,

$$
\min_{\{\chi_i\}}\sum_iE_d(P_i,\chi_i)\quad\text{s.t.}\quad g_c=0\ \ \forall c\in C^\ast,\qquad\mathbf n_j^T\mathbf n_j=1
\qquad\text{[Li2011, Eq. 1]},
$$

with $E_d=\sum_{\mathbf p\in P_i}w_{\mathbf p}d^2(\mathbf p,\chi_i)$, using an
interior-point solver, and grow the constraint set stage by stage: orientation, then
placement (coaxial, coplanar), then equality (radii, lengths). Parallel relations are
enforced by merging graph nodes rather than by constraints [Li2011, Sec. 3.1–3.3].
The paper reports that this regularisation removed a real 0.1 mm difference from a
scanned part [Li2011, P08 review], which is the central risk for As-Is
reconstruction (see [09](09_deformed_geometry_reconstruction.md)).

## 6. Random sampling for primitive detection

If a shape has $n$ of $N$ points and a minimal set has $k$ points, one draw finds it
with probability $P(n)\approx(n/N)^k$, and the number of draws for detection
probability $p_t$ is

$$
T\approx\frac{-\ln(1-p_t)}{P(n)}
\qquad\text{[Schnabel2007, Eqs. 1–4]}.
$$

Sampling the remaining $k-1$ points inside a random octree cell containing the first
point raises this to

$$
P_{local}(n)=\frac{n}{N\,d\,2^{k-1}}
\qquad\text{[Schnabel2007, Eq. 6]},
$$

with $d$ the octree depth, under the assumption that each shape point has a cell in
which half the points belong to the shape. The dependence on $n/N$ drops from power
$k$ to power 1. The reviewer of P05 reproduced the paper's worked example from these
formulas (151,522,830 versus 64,930 candidates, implying $k=3$ and $d=11$, which the
paper does not state). Candidates are scored by the size of the largest connected
component of points within $\varepsilon$ and within normal deviation $\alpha$
[Schnabel2007, Sec. 4.4]. For ReShape the octree is unnecessary: mesh connectivity
provides the locality (see [04](04_segmentation_and_recognition.md)).

## 7. Least-squares B-spline surfaces

### 7.1 Tensor-product B-spline surface

$$
\mathbf s(u,v)=\sum_{r=0}^{n}\sum_{q=0}^{m}\mathbf d_{r,q}\,N_{r,k}(u)\,N_{q,l}(v)
\qquad\text{[Eck1996, Sec. 3.4]}
$$

with control points $\mathbf d_{r,q}$ and B-spline basis functions $N$ of orders
$k,l$ over knot vectors $U,V$.

### 7.2 Fitting objective

$$
E(\mathbf d)=\underbrace{\sum_i d^2(\mathbf p_i,S)}_{E_{dist}}+\lambda\,
\underbrace{\sum_f\iint\left(\lvert\mathbf s_{uu}\rvert^2+2\lvert\mathbf s_{uv}\rvert^2+\lvert\mathbf s_{vv}\rvert^2\right)du\,dv}_{E_{fair}}
\qquad\text{[Eck1996, Eq. 1 and p. 4]}.
$$

With the parameters $(u_i,v_i)$ of the points fixed, $E$ is quadratic in the control
points, so each step is a sparse linear least-squares problem. The fit alternates
this solve with *parameter correction* (re-projecting each point onto the current
surface), typically four times. Eck and Hoppe use a small constant $\lambda$ (0.1 or
0.05 for data scaled into a unit cube) because their parametrisation is already
good; Dietz's alternative starts with a large $\lambda$ and halves it after each
correction [Eck1996, Sec. 3.4].

### 7.3 Continuity

With identical knot vectors and order, $G^0$ across a shared boundary follows from
shared boundary control points; $G^1$ is a nonlinear condition. Penalty terms give
only approximate $G^1$; Eck and Hoppe instead use Peters' construction, in which the
patches are affine combinations of a control mesh and are $G^1$ by construction, so
the fit stays linear [Eck1996, Sec. 3.4]. The construction details (and the ambiguities
in the printed appendix formulas) are in the P10 review.

### 7.4 Tolerance-driven refinement

Refine the patch layout locally where $\max_id(\mathbf p_i,S)\ge\varepsilon$ and refit,
until the tolerance is met [Eck1996, Sec. 3.5]. The error is controlled at the data
points only, not between them [Eck1996, Sec. 5].

## 8. Hierarchical clustering cost

Attene et al. merge the pair of adjacent clusters whose union is best fitted by any
primitive in the set, with cost

$$
L^2=\sum_ia(v_i)\left(\lVert(v_i-c)\times n\rVert_2-r\right)^2
\qquad\text{[Attene2006, (E8) for the cylinder]},
$$

and analogous area-weighted vertex sums for plane and sphere. The minimum over the
primitive types is both the merge cost and the cluster type [Attene2006, Sec. 4].
The area-weighted sum of squared vertex distances approximates the integral $L^2$
error [Attene2006, Sec. 4].

## 9. Error model of mesh input (ReShape derivation)

This section is derived for ReShape and supported by the experiments in
[support/](support/). It determines which samples are fitted and how tolerances
are set; [12_benchmark_and_validation_strategy.md](12_benchmark_and_validation_strategy.md)
uses it for validation.

### 9.1 Sources of deviation

| Source | Size | Affects |
|---|---|---|
| chord (sag) error of facets | $s\approx c^2/(8\rho)\approx\rho\,\alpha^2/8$ for chord $c$, curvature radius $\rho$, facet angle $\alpha$ | facet interiors |
| float32 rounding in binary STL | $\le 2^{-24}\lvert x\rvert$ per coordinate | vertices |
| reader vertex welding | trimesh 5.2.5 rounds to `tol.merge` $=10^{-8}$ before merging [probe] | vertices |
| scanner noise | instrument dependent | scans only |
| physical deformation | the signal to keep under the As-Is intent | FEA exports |

The sagitta of a chord of length $c$ on a circle of radius $\rho$ is
$\rho(1-\cos(c/2\rho))\approx c^2/(8\rho)$, and two facets spanning one chord each
meet at an angle $\alpha\approx c/\rho$. Example: $\rho=10$ mm and $\alpha=0.5$ rad
give a sag of about 0.31 mm.

### 9.2 Vertices are exact samples

A CAD kernel's tessellator evaluates vertices on the exact surface; only the facet
interiors are chords. Cylinder fits to the same OpenCascade tessellations, with
float32-rounded coordinates ([support/fit_sampling_report.md](support/fit_sampling_report.md)):

| Samples | Relative radius error (coarse, 0.5 mm / 0.5 rad) | (fine, 0.01 mm / 0.1 rad) |
|---|---|---|
| vertices | $-8.5\times10^{-9}$ (full), $-2.9\times10^{-8}$ (90° fillet) | $-1.4\times10^{-9}$, $-9.5\times10^{-9}$ |
| triangle centroids | $-6.5\times10^{-3}$, $-5.6\times10^{-3}$ | $-2.8\times10^{-4}$, $-2.7\times10^{-4}$ |
| area-uniform samples | $-4.9\times10^{-3}$, $-4.2\times10^{-3}$ | $-2.1\times10^{-4}$, $-2.6\times10^{-4}$ |

Consequence: **for meshes exported by a CAD kernel or written at FE nodes, fit to the
vertices** and use facet interiors only for the consistency check of Section 9.3.
Area-weighted vertex residuals (as in Attene2006 and Benko2002) keep the weighting
fair when vertex density varies. Whether commercial exporters (NX, CATIA, the ABC
pipeline) also place vertices exactly on the surface is an assumption to test on the
ABC STEP/mesh pairs.

### 9.3 Facet consistency

A triangle $T$ with longest edge $c$ assigned to a fitted surface with curvature
radius $\rho$ along that edge must satisfy

$$
\max_{\mathbf p\in T}d(\mathbf p,S)\le\frac{c^2}{8\rho}+\tau_v,
$$

where $\tau_v$ is the vertex tolerance. A violation means the triangle belongs
elsewhere or the surface type is wrong.

### 9.4 Dihedral angles are bounded by the tessellation, not by geometry alone

Facet-to-facet angles inside smooth curved faces are bounded by the exporter's
angular deflection. At the coarse settings typical of CAD export they exceed shallow
design angles ([support/tessellation_dihedral_report.md](support/tessellation_dihedral_report.md)):

| Tessellation (linear, angular) | max angle inside curved faces or across tangent edges | min angle at sharp edges | one threshold separates them? |
|---|---|---|---|
| 0.5 mm, 0.5 rad | 13.85° | 10.00° | no |
| 0.1 mm, 0.5 rad | 13.51° | 10.00° | no |
| 0.05 mm, 0.2 rad | 5.71° | 10.00° | yes |
| 0.01 mm, 0.1 rad | 2.86° | 10.00° | yes |

The same study shows that finer CAD tessellation produces *more* elongated triangles
(median longest-edge-to-height ratio 16 at the coarsest and 77 at the finest setting,
maximum 584), because circles are refined while straight edges are not.

### 9.5 Deformation preservation by analytic faces (corrected in Phase 1B)

*Phase 1 called this section "how much deformation an analytic face absorbs". The word
"absorbs" was wrong for modes that a fitted surface represents, and the threshold rule
derived from it was inconsistent. The corrections are listed in
[17 §3](17_supplementary_review_and_scientific_audit.md).*

**Quantities.** A nominal surface $S_0$ with unit normal $\mathbf n_0$ is deformed by a
displacement field $\mathbf u(\mathbf x_0)$ into $S_{\text{def}}=\{\mathbf x_0+\mathbf u\}$.
A surface $S_{\text{rec}}$ is reconstructed from the deformed vertices. Five quantities must
be kept apart:

| Quantity | Definition | Reference |
|---|---|---|
| physical deformation | $\mathbf u$; normal part $u_n=\mathbf u\cdot\mathbf n_0$, tangential part $\mathbf u_t=\mathbf u-u_n\mathbf n_0$ | nominal geometry |
| fit residual | distances from the fitting vertices to $S_{\text{rec}}$ | deformed vertices |
| reconstruction error $e$ | distances from $S_{\text{def}}$ (dense samples) to $S_{\text{rec}}$ | deformed geometry |
| represented deformation $d$ | offset of $S_{\text{rec}}$ from $S_0$ along $\mathbf n_0$ | nominal geometry |
| lost deformation $\ell$ | $\ell=u_n-d$ | — |

To first order in $\lvert\mathbf u\rvert/R$, $\ell(\mathbf x_0)$ equals the signed
reconstruction error at $\mathbf x_0+\mathbf u$ (ReShape derivation; confirmed numerically
below). Hence $\max\lvert\ell\rvert\le\max e$ **for every deformation mode**: a small
reconstruction error guarantees that the normal deformation is preserved, and a zero
fit residual on exact data means the deformation is carried by the fitted parameters,
not erased. The tangential part $\mathbf u_t$ does not change the surface and cannot be
seen by any surface fit. It is recovered only through face boundaries (edges, trims)
or through node correspondence (S3).

**Experiment** ([support/deformation_preservation_report.md](support/deformation_preservation_report.md);
cylinder $R_0=10$ mm, $L=60$ mm, amplitude $A=0.1$ mm, exact vertices). Three
reconstruction strategies are compared: *free* (radius, axis direction and position
fitted), *nominal-R* (radius fixed at $R_0$, axis fitted) and *nominal* (all parameters
fixed). Preservation is $P=1-\max\lvert\ell\rvert/\max\lvert u_n\rvert$.

| Mode | $\max\lvert u_n\rvert$ | $\max\lvert\mathbf u_t\rvert$ | free: $\max e$ | free $P$ | nominal-R $P$ | nominal $P$ |
|---|---|---|---|---|---|---|
| rigid translation normal to the axis | 0.112 | 0.112 | $2\times10^{-15}$ | 1.000 | 1.000 | 0 |
| rigid translation along the axis | 0 | 0.100 | $2\times10^{-15}$ | n/a | n/a | n/a |
| rigid rotation about a transverse axis | 0.100 | 0.100 | $5\times10^{-15}$ | 1.000 | 1.000 | 0 |
| uniform radial expansion | 0.100 | 0 | $4\times10^{-15}$ | 1.000 | 0 | 0 |
| axial elongation, Poisson 0.3 (ends move $\pm A$) | 0.010 | 0.100 | $4\times10^{-15}$ | 1.000 | 0 | 0 |
| ovalisation $A\cos2\theta$ | 0.100 | 0 | 0.100 | 0 | 0 | 0 |
| parabolic bending $A(2z/L)^2$ | 0.100 | 0.100 | 0.066 | 0.344 | 0.344 | 0 |
| local bump, Gaussian, width 5 mm | 0.100 | 0 | 0.089 | 0.113 | 0.072 | 0 |
| combined (rigid + expansion + $0.3A$ ovalisation + $0.5A$ bending + $0.5A$ bump) | 0.320 | 0.214 | 0.057 | 0.822 | 0.502 | 0 |

The ratio $\max e/\max\lvert u_n\rvert$ of the free fit is independent of $A$ between 0.01
and 1 mm (ovalisation 1.000, bending 0.656–0.658, bump 0.887, combined 0.178), so the
results are in the linear regime.

**Consequences.**

1. A free analytic fit preserves exactly the deformation components in its parameter
   space: rigid motion and changes of its size parameters (uniform expansion, Poisson
   contraction). It loses the components outside the surface family (ovalisation, the
   shape of bending, local bumps); the loss equals the reconstruction error.
2. Constraining a parameter to a nominal or standard value removes the deformation
   carried by that parameter (uniform expansion under *nominal-R*), with or without a
   residual. Snapping is a deliberate idealisation (Design Intent), never a side effect
   under the As-Is intent.
3. Axial elongation leaves the lateral cylinder unchanged except for the Poisson radius;
   the elongation itself ($\mathbf u_t$) appears only in the positions of the end faces
   and edges.
4. An aggregate preservation ratio can hide losses (combined: $P=0.82$ while 0.057 mm of
   non-representable shape is lost). Loss must be judged in absolute terms against the
   required accuracy.

**Acceptance rule (replaces the Phase 1 rule).** Under the As-Is intent an analytic face is
accepted only if its maximum reconstruction error against the deformed geometry is at
most $\tau_{\text{rec}}$ **and** no parameter is constrained to a nominal value. Because
$\max\lvert\ell\rvert\le\max e$, this bounds the lost deformation for every mode without
mode-specific factors. $\tau_{\text{rec}}$ is a **requirement**, not a constant ReShape
can derive: it is the accuracy with which the deformed geometry must be reproduced for
the use case (for example the re-analysis requirement, Q32). If the user states the
smallest deformation $A_{\min}$ to preserve and its required relative accuracy $\eta$, then
$\tau_{\text{rec}}\le\eta A_{\min}$. It must stay above the data noise floor (§9.6;
FE chord sag, [09 §6](09_deformed_geometry_reconstruction.md)). The mode-dependent
residual fractions $\rho_m$ (0 for rigid motion and size changes, about 0.66 for parabolic
bending, 1 for ovalisation, about 0.89 for the bump tested) explain *which* deformations
force a freeform face; they do not set the tolerance. Which values of $\tau_{\text{rec}}$
and $\eta$ suit which use case is a Phase 2 question (Q27, Q32).

### 9.6 Vertex tolerance

$$
\tau_v=k_q\,2^{-24}\max_i\lVert\mathbf x_i\rVert_\infty+\tau_{\text{input}},
$$

with a safety factor $k_q\approx4$, $\tau_{\text{input}}=0$ for kernel exports, about
$3\sigma$ for scans, and the user's As-Is tolerance (bounded by Section 9.5) for
deformed FEA exports. The quantisation term depends on the coordinate magnitude, not
on the part size; a part far from the origin is quantised more coarsely. Measured:
$1.9\times10^{-6}$ mm on a 60 mm part at the origin.
