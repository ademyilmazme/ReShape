# P07 — Faithful Least-Squares Fitting of Spheres, Cylinders, Cones and Tori for Reliable Segmentation

| Field | Value |
|---|---|
| Citation key | Lukacs1998 |
| Authors | Gabor Lukács, Ralph Martin, Dave Marshall (title block, p. 2). The ORCA cover sheet (p. 1) gives the full names Ralph Robert Martin and Andrew David Marshall. |
| Title | Faithful Least-Squares Fitting of Spheres, Cylinders, Cones and Tori for Reliable Segmentation |
| Venue | Computer Vision – ECCV '98, Vol. I, H. Burkhardt, B. Neumann (Eds.), Lecture Notes in Computer Science 1406, pp. 671–686, Springer-Verlag Berlin Heidelberg (footer, p. 2) |
| Year | 1998 |
| DOI | 10.1007/BFb0055697 (printed on the ORCA cover sheet, p. 1; not printed in the paper body) |
| Local file | `references/Papers/07 — Faithful Least-Squares Fitting of Spheres, Cylinders, Cones and Tori.pdf` (local only, not in Git) |
| Version read | Cardiff ORCA open-access copy (eprint 48135). The cover sheet calls it the author's version; the body carries the Springer LNCS footer and page numbers 671–686. |
| Page mapping | PDF p. 1 = ORCA cover sheet (not part of the paper). PDF p. N (N ≥ 2) = LNCS p. 669 + N, i.e. PDF p. 2 = p. 671, PDF p. 17 = p. 686. |
| Pages read | 1–17 of 17 (cover, body, Figs. 1–9, references [1]–[21]) |
| Review status | Fully reviewed |

**Reading note.** The Read tool refused the PDF as "password-protected", so all 17 pages were rendered to PNG at 200 dpi and read as images. The equation regions on PDF pp. 9, 11 and 12 (Eqs. 17–18, 23–27, 28–29) were re-rendered at 400 dpi. All pages and symbols were legible. The equations are numbered (1)–(29) by the paper, and the numbers below are the paper's. Unnumbered displays are labelled "(unnumbered, p. X)". All locators "p." are PDF page indices.

**Symbol warnings (notation clashes in the paper itself).**
- $s$ is used for (i) the number of degrees of freedom, $\mathbf{s}\in G\subseteq\mathbb{R}^s$ (Sec. 3, p. 4), and (ii) the second principal curvature of the torus (Sec. 5.4, p. 12). The bold $\mathbf{s}$ is always the parameter vector.
- $h$ is the subtracted term of Eq. 5 (p. 6). In Fig. 5 (p. 13) the label $h$ marks the torus *major radius*.
- $k$ is always a curvature (the reciprocal of a radius), not an index.

---

## 1. Problem addressed

The paper comes from reverse engineering B-rep solid models of simple mechanical parts from laser-scanned depth maps (Abstract and Sec. 1, p. 2). The task splits into **segmentation** (grouping the points by surface) and **fitting** (the best surface of a given type for each group). The new contribution is the fitting (Sec. 1, p. 2). The authors want least-squares fits of **spheres, right circular cylinders, right circular cones and tori** that:

1. approximate the *true Euclidean* point-to-surface distance and not an algebraic residual (Secs. 3–4, pp. 4–7);
2. remain numerically well behaved as the surface tends to a simpler type. As the principal curvatures decrease, or become equal, the result should tend continuously to the plane, cylinder, cone or sphere that best describes the data. Other methods can diverge because some parameters go to infinity (Abstract, p. 2; Sec. 7, p. 16);
3. need no explicit constraints on the parameters, so that the fit is an unconstrained nonlinear least-squares problem (Sec. 3, p. 5).

The authors note that, apart from planes, the least-squares fitting of even simple surface types had received little study (Abstract, p. 2). The fitting is the inner engine of a segmentation (Sec. 2), which needs fits that are reliable over many small, nearly degenerate patches. Earlier nonlinear methods use centre or axis position parameters, which become ill-conditioned in limiting cases and are unacceptable for automatic segmentation (Sec. 5, p. 7, citing [4]).

## 2. Proposed methodology

1. **Segmentation framework (Sec. 2, pp. 3–4).** The fitting is used inside the *recover-and-select* paradigm of Leonardis et al. [11,13,12,14]. Seeds are placed, models of every primitive type are fitted, and the models are grown and then selected by a cost-benefit measure (details in Sec. 5 below).
2. **Faithful distance (Sec. 4, pp. 5–7).** The exact Euclidean distance $d$ is written in the form $\sqrt{g}-h$ (Eq. 5). It is replaced by $\tilde d=(g-h^2)/(2h)$ (Eq. 6), which needs no square root. $\tilde d$ has the same zero set as $d$ and the same first derivatives with respect to the parameters on that zero set. The authors call this property *faithful*.
3. **Curvature-based parametrisation (Sec. 5, pp. 8–13).** Every surface is described by the following, instead of a centre or axis position:
   - the point $\varrho\mathbf{n}$ of the surface that is "nearest" to the origin. For the sphere and cylinder it is the closest point. For the cone and torus it is the surface point whose normal line passes through the origin;
   - the unit normal $\mathbf{n}$ there, written in polar angles $(\varphi,\vartheta)$;
   - one or two principal curvatures $k$ (and $s$ for the torus) at that point;
   - the axis direction $\mathbf{a}$ in angles: $\alpha$ for the cylinder, $(\sigma,\tau)$ for the cone and torus.

   With these parameters all unit-length and orthogonality constraints disappear (Sec. 3, p. 5; Sec. 5.1, p. 8). The equations stay bounded as a curvature tends to 0.
4. **Solution (Sec. 6, p. 13).** The sum $\sum\tilde d^2$ is minimised with the Levenberg–Marquardt method [6]. The initial values come from estimated surface normals, an estimated rotation axis ([16] or Pottmann [17]) and a *base point* that is moved to the origin. Explicit partial derivatives are **not** in this paper; they are deferred to the technical report [16] (Sec. 1, p. 2).

## 3. Mathematical foundation

### 3.1 Notation (as used in the paper)

| Symbol | Meaning | Where |
|---|---|---|
| $\mathbf{p}_i\in\mathbb{R}^3$, $i=1,\dots,m$ | data points | Sec. 3, p. 4 |
| $\mathbf{s}\in G\subseteq\mathbb{R}^s$ | surface parameter vector, $G$ open | Sec. 3, p. 4 |
| $d(\mathbf{s},\mathbf{p})$ | *true* (Euclidean) distance of $\mathbf{p}$ from the surface $\mathbf{s}$ | Sec. 3, p. 4 |
| $\tilde d(\mathbf{s},\mathbf{p})$ | faithful approximation of $d$ | Eq. 6, p. 6 |
| $\langle\cdot,\cdot\rangle$, $\times$, $\lvert\cdot\rvert$ | inner product, cross product, Euclidean norm | throughout |
| $\varrho$ | distance parameter: the reference surface point is $\varrho\mathbf{n}$ | Secs. 5.1–5.4 |
| $\mathbf{n}$ | unit normal at $\varrho\mathbf{n}$, $\mathbf{n}=\mathbf{n}(\varphi,\vartheta)$ (Eq. 14) | p. 8 |
| $k$ | principal curvature at $\varrho\mathbf{n}$ (sphere: $1/k$ = radius; cylinder: $1/k$ = radius; cone: the non-zero principal curvature; torus: the curvature belonging to the minor radius, $1/k$ = minor radius) | pp. 8, 8, 10, 12 |
| $s$ (torus) | second principal curvature of the torus at $\varrho\mathbf{n}$; its centre of curvature lies on the torus axis | p. 12 |
| $\mathbf{a}$ | unit axis direction | pp. 9, 10, 12 |
| $\widehat{\mathbf{p}}=\mathbf{p}-\varrho\mathbf{n}$ | point expressed relative to the origin moved to $\varrho\mathbf{n}$ | Eq. 12, p. 8 |
| $\psi$, $\omega$, $\mathbf{c}$ | cone half angle, angle between axis and $\mathbf{p}-\mathbf{c}$, cone apex | p. 10 |
| $\epsilon\in\{+1,-1\}$ | torus sheet: $+1$ apple, $-1$ lemon | p. 13 |

### 3.2 General least-squares framework (Sec. 3, pp. 4–5)

A surface through all the points would solve

$$
d(\mathbf{s},\mathbf{p}_i)=0,\qquad i=1,\dots,m. \tag{1}
$$

Since $m\gg s$ the system is overdetermined, so it is solved in the least-squares sense by minimising

$$
\sum_{i=1}^{m} d(\mathbf{s},\mathbf{p}_i)^2 . \tag{2}
$$

Extra nonlinear constraints may be present:

$$
H(\mathbf{s})=\mathbf{0}\in\mathbb{R}^t,\qquad t<s. \tag{3}
$$

An example is a general quadric that is required to be a cylinder (p. 5). Adding Eq. 3 with Lagrange multipliers gives a nonlinear generalised eigenvalue problem, which the authors call hard to solve. **The authors' choice:** use Eq. 3 to eliminate $t$ unknowns and solve an *unconstrained* problem in a lower-dimensional space (p. 5).

Surface families are usually defined implicitly:

$$
f(\mathbf{s},\mathbf{x})=0,\qquad \mathbf{x}\in\mathbb{R}^3. \tag{4}
$$

For fixed $\mathbf{s}$, $f$ and $d$ have the same roots but can behave very differently off the surface, so minimising $\sum f^2$ in place of Eq. 2 can give quite different results (p. 5). The paper lists when that is acceptable (p. 5):
- $f$ linear in the parameters and $H$ quadratic: linear generalised eigenvalue methods work (e.g. [8]);
- $f$ nonlinear and $H$ quadratic: Taubin's generalised eigenvector fit [21] can be tried.

The choice of $f$ still affects the result. Rosin [20] shows, for ellipses, that a careless $f$ gives severely biased estimates. The paper offers instead highly nonlinear $f$ functions that behave much like $d$ near the surface and have **no additional constraints** on $\mathbf{s}$ (p. 5).

### 3.3 Faithful distance (Sec. 4, pp. 5–7)

**Singularities (pp. 5–6).** In the solution range, singularities of $d(\mathbf{s},\mathbf{p}_i)$ should be avoided. They occur where a denominator vanishes or where $d$ is not differentiable, and they are frequent with Euclidean metrics because the distance from a fixed point is itself singular. Most are only *computational*: removable discontinuities where a limiting value exists. Even so, computing $d$ or its derivatives there can be unstable, for example through subtraction of nearly equal quantities. The paper names two remedies (p. 6):
1. a parametrisation whose critical values do not lie on the border of $G$;
2. a slight change of $d$ that removes the singularities.

**Definition of faithful (p. 6).** A modified distance is *faithful* to the true Euclidean distance if:
- (i) it is zero exactly where the true distance is zero; and
- (ii) at those points, its derivatives with respect to the parameters equal those of the true distance.

**Construction (p. 6).** Suppose the distance has the form

$$
d(\mathbf{s},\mathbf{p}_i)=\sqrt{g}-h, \tag{5}
$$

where $g$ and $h$ may depend on $\mathbf{s}$ and $\mathbf{p}_i$. The obvious square-root-free choice is to minimise $\sum(g-h^2)^2$, since $d=0$ when $g=h^2$. The paper rejects it: it fits the *square* of the distance, gives too much weight to distant points and flattens the goal function near the solution (p. 6). Instead it uses

$$
\tilde d=\frac{g-h^2}{2h}=d+\frac{d^2}{2h} \tag{6}
$$

and minimises

$$
\sum \tilde d^2(\mathbf{s},\mathbf{p}_i)=\sum\frac{\bigl(g(\mathbf{s},\mathbf{p}_i)-h^2(\mathbf{s},\mathbf{p}_i)\bigr)^2}{4h^2(\mathbf{s},\mathbf{p}_i)}. \tag{7}
$$

The paper states that Eq. 7 is faithful to the Euclidean distance under very general assumptions. The proof is in [16] and is not reproduced here (p. 6). In summary: the method starts from an exact $d$ and replaces it by a simpler expression with the same zero set and the same derivatives on the zero set (p. 6).

**Comparison with Taubin [21] (pp. 6–7).** Taubin starts from an implicit $f$ and uses $f/\lvert\nabla f\rvert$, which approximates $d$ much better than $f$. The authors add that this works because its derivatives with respect to the spatial parameters equal those of the distance, though Taubin does not say so. In practice Taubin's approach needs $f$ linear in the parameters, together with a quadratic constraint. The authors call their own approach better behaved with respect to singularities.

### 3.4 Why algebraic distance fails for cylinders and cones; the sphere special case (Sec. 5, p. 7)

- Linear least-squares fitting of second-order curves and surfaces exists ([18], [19], [9], [8]). There are **no linear methods for right cylinders and cones**, because the conditions for a quadric to be a right cylinder or cone are not quadratic. General linear quadric fits usually return neither right cylinders nor cones, and the result can be very different from the optimal surface of that type. Algebraic techniques that use the value of the quadratic form as the *distance* approximate the geometric distance *unfaithfully* (p. 7).
- **Spheres are the exception.** Under a suitable normalisation the algebraic residual reflects the geometric distance. Pratt's method [18] minimises

$$
\sum_i\bigl(A(x_i^2+y_i^2+z_i^2)+Dx_i+Ey_i+Fz_i+G\bigr)^2 \tag{8}
$$

subject to

$$
D^2+E^2+F^2-4AG=1, \tag{9}
$$

The paper calls this "basically equivalent" to its Eq. 7 (p. 7). The simple constraint $A=1$ can give quite unfaithful results [18]. The nonlinear sphere method is still presented as an illustration, and because it has advantages (p. 7).
- The nonlinear methods fit the reverse-engineering workflow because segmentation already supplies initial parameters. Starting from these, a more accurate fit is obtained at some extra computing time (p. 7).

### 3.5 Sphere (Sec. 5.1, p. 8)

**Parametrisation.** The *closest* point of the sphere to the origin (not the centre) is $\varrho\mathbf{n}$ with $\lvert\mathbf{n}\rvert=1$, and the radius is $1/k$. The centre is therefore $(\varrho+\frac1k)\mathbf{n}$. The true distance of an arbitrary point $\mathbf{p}$ is

$$
d(\mathbf{s},\mathbf{p})=\left|\mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n}\right|-\frac1k=\sqrt{\left\langle \mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n},\ \mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n}\right\rangle}-\frac1k . \tag{10}
$$

This has the form of Eq. 5, and Approximation 6 gives

$$
\tilde d(\mathbf{s},\mathbf{p})=\frac k2\left(\lvert\mathbf{p}\rvert^2-2\varrho\langle\mathbf{p},\mathbf{n}\rangle+\varrho^2\right)+\varrho-\langle\mathbf{p},\mathbf{n}\rangle . \tag{11}
$$

With

$$
\widehat{\mathbf{p}}=\mathbf{p}-\varrho\mathbf{n} \tag{12}
$$

(the point expressed relative to an origin at $\varrho\mathbf{n}$) this becomes

$$
\tilde d(\mathbf{s},\mathbf{p})=\frac k2\lvert\widehat{\mathbf{p}}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle . \tag{13}
$$

The normal is written in polar coordinates:

$$
\mathbf{n}=(\cos\varphi\sin\vartheta,\ \sin\varphi\sin\vartheta,\ \cos\vartheta), \tag{14}
$$

where $\vartheta$ is the angle between $\mathbf{n}$ and the $z$ axis, and $\varphi$ is the angle between the projection of $\mathbf{n}$ onto the plane $z=0$ and the $x$ axis. Its partial derivatives (superscripts denote derivatives) are orthogonal to each other and to $\mathbf{n}$, and are used later:

$$
\mathbf{n}^{\varphi}=(-\sin\varphi\sin\vartheta,\ \cos\varphi\sin\vartheta,\ 0) \tag{15}
$$

$$
\mathbf{n}^{\vartheta}=(\cos\varphi\cos\vartheta,\ \sin\varphi\cos\vartheta,\ -\sin\vartheta). \tag{16}
$$

**Parameters:** $\mathbf{s}=(\varrho,\varphi,\vartheta,k)$, with no constraints (p. 8).

**Behaviour as curvature tends to 0 (p. 8).** Eq. 11 is nonlinear, unlike Eq. 8, but it stays well behaved as the curvature decreases. For $k\to0$ all its terms stay bounded and Eq. 11 reduces to the expression used for least-squares plane fitting. Setting $k=0$ in Eq. 11 gives $\tilde d=\varrho-\langle\mathbf{p},\mathbf{n}\rangle$; the paper prints this expression only for the cylinder (p. 10). The paper states that, in contrast, some terms of Eq. 8 and of the constraint Eq. 9 tend to infinity. This claim is questioned in Reviewer derivation R2 below.

### 3.6 Right circular cylinder (Sec. 5.2, pp. 8–10)

**Parametrisation (Fig. 3, p. 9).** The closest point of the cylinder to the origin is $\varrho\mathbf{n}$ with $\lvert\mathbf{n}\rvert=1$. The axis direction is $\mathbf{a}$ with $\lvert\mathbf{a}\rvert=1$, the radius is $1/k$, and $\langle\mathbf{n},\mathbf{a}\rangle=0$. The axis therefore passes through $(\varrho+\frac1k)\mathbf{n}$. The distance is the distance from the axis minus the radius:

$$
d(\mathbf{s},\mathbf{p})=\left|\left(\mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n}\right)\times\mathbf{a}\right|-\frac1k
=\sqrt{\left|\mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n}\right|^2-\left\langle\mathbf{p}-\left(\varrho+\frac1k\right)\mathbf{n},\mathbf{a}\right\rangle^2}-\frac1k . \tag{17}
$$

Approximation 6 gives

$$
\tilde d(\mathbf{s},\mathbf{p})=\frac k2\left(\lvert\mathbf{p}\rvert^2-2\varrho\langle\mathbf{p},\mathbf{n}\rangle-\langle\mathbf{p},\mathbf{a}\rangle^2+\varrho^2\right)+\varrho-\langle\mathbf{p},\mathbf{n}\rangle=\frac k2\lvert\widehat{\mathbf{p}}\times\mathbf{a}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle , \tag{18}
$$

with $\widehat{\mathbf{p}}=\mathbf{p}-\varrho\mathbf{n}$ as in Eq. 12. The objective is $\sum_i\tilde d^2(\mathbf{s},\mathbf{p}_i)$ (unnumbered, p. 9).

**Observations made by the paper (pp. 9–10):**
- The right-hand side of Eq. 18 is **linear in $k$** when the other parameters are fixed. This makes the problem a *separable* nonlinear least-squares problem [6], which can be easier to solve than the fully nonlinear case. No initial $k$ is needed: given the other parameters, $k$ follows from a linear least-squares problem.
- Eq. 18 behaves well as $k$ gets smaller. $\varrho$ is kept within sensible limits by the scanner geometry. Eq. 17, in contrast, subtracts two large quantities when $k$ is small.
- As $k\to0$, $\tilde d=\varrho-\langle\mathbf{p},\mathbf{n}\rangle$, and the problem reduces to linear least-squares plane fitting.

**Constraint removal (p. 10).** The constraints

$$
\lvert\mathbf{n}\rvert=\lvert\mathbf{a}\rvert=1,\qquad \langle\mathbf{n},\mathbf{a}\rangle=0
$$

(unnumbered, p. 10) are again met with polar coordinates. $\mathbf{n}$ is given by Eq. 14, and its derivatives by Eqs. 15 and 16. With

$$
\overline{\mathbf{n}^{\varphi}}=(-\sin\varphi,\ \cos\varphi,\ 0)=\frac{\mathbf{n}^{\varphi}}{\sin\vartheta}, \tag{19}
$$

the vectors $\mathbf{n}^{\vartheta}$, $\overline{\mathbf{n}^{\varphi}}$ and $\mathbf{n}$ form an orthonormal basis. The axis is parametrised as

$$
\mathbf{a}=\mathbf{n}^{\vartheta}\cos\alpha+\overline{\mathbf{n}^{\varphi}}\sin\alpha , \tag{20}
$$

where $\alpha$ is the angle between $\mathbf{a}$ and $\mathbf{n}^{\vartheta}$. **Parameters:** $\varrho,\varphi,\vartheta,\alpha,k$. The paper defines them through Eqs. 14, 16, 19 and 20 but prints no explicit tuple for the cylinder (p. 10).

### 3.7 Right circular cone (Sec. 5.3, pp. 10–12)

**Parametrisation (p. 10; Fig. 4, p. 11).** $\varrho\mathbf{n}$ (with $\lvert\mathbf{n}\rvert=1$) is the cone point whose normal line passes through the origin, so $\mathbf{n}$ is a normal of the cone. $k$ is the non-zero principal curvature at $\varrho\mathbf{n}$, and $\mathbf{a}$ is the unit axis direction. $\mathbf{n}(\varphi,\vartheta)$ is given by Eq. 14. Because $\mathbf{n}$ and $\mathbf{a}$ are not perpendicular here, $\mathbf{a}$ gets two free polar angles:

$$
\mathbf{a}=(\cos\sigma\sin\tau,\ \sin\sigma\sin\tau,\ \cos\tau), \tag{21}
$$

where $\tau$ is the angle between $\mathbf{a}$ and the $z$ axis, and $\sigma$ the angle between the projection of $\mathbf{a}$ onto $z=0$ and the $x$ axis. **Parameters:** $(\varrho,\varphi,\vartheta,k,\sigma,\tau)$, six in total (p. 10).

**True distance (pp. 10–11).** Let $\psi$ be the half angle, $\mathbf{c}$ the apex, and $\omega$ the angle between the axis and $\mathbf{p}-\mathbf{c}$. The point $\mathbf{p}$ need not lie in the plane of $\mathbf{n}$ and $\mathbf{a}$. Then

$$
d(\mathbf{s},\mathbf{p})=\lvert\mathbf{p}-\mathbf{c}\rvert\sin(\omega-\psi)=\lvert\mathbf{p}-\mathbf{c}\rvert\sin\omega\cos\psi-\lvert\mathbf{p}-\mathbf{c}\rvert\cos\omega\sin\psi
$$

(unnumbered, p. 10). Assuming without loss of generality that $\psi$ and $\omega$ are acute, and using $\lvert\mathbf{a}\rvert=1$:

$$
d(\mathbf{s},\mathbf{p})=\lvert(\mathbf{p}-\mathbf{c})\times\mathbf{a}\rvert\cos\psi-\lvert\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\rvert\sin\psi . \tag{22}
$$

The angle between $\mathbf{n}$ and $\mathbf{a}$ is complementary to $\psi$ (p. 11), so

$$
\cos\psi=\lvert\mathbf{n}\times\mathbf{a}\rvert,\qquad \sin\psi=\lvert\langle\mathbf{n},\mathbf{a}\rangle\rvert , \tag{23}
$$

and Eq. 22 becomes

$$
d(\mathbf{s},\mathbf{p})=\lvert(\mathbf{p}-\mathbf{c})\times\mathbf{a}\rvert\,\lvert\mathbf{n}\times\mathbf{a}\rvert-\lvert\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle\rvert
=\lvert\mathbf{n}\times\mathbf{a}\rvert\sqrt{\lvert\mathbf{p}-\mathbf{c}\rvert^2-\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle^2}-\lvert\langle\mathbf{n},\mathbf{a}\rangle\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\rvert . \tag{24}
$$

**Faithful approximation (p. 11).** Eq. 24 has the form of Eq. 5. Approximation 6 gives

$$
\tilde d(\mathbf{s},\mathbf{p})=\frac{\lvert\mathbf{p}-\mathbf{c}\rvert^2\cos^2\psi-\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle^2}{2\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\sin\psi}=\frac{\lvert\mathbf{p}-\mathbf{c}\rvert^2\lvert\mathbf{n}\times\mathbf{a}\rvert^2-\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle^2}{2\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle} . \tag{25}
$$

Note: in the second form of Eq. 25 the absolute value of Eq. 23 has been dropped, as printed. See R5 for what this implies.

**Apex in terms of the parameters (p. 11).** Write $\mathbf{c}=(\varrho+\frac1k)\mathbf{n}+\gamma\mathbf{a}$ (unnumbered). The apex lies in the tangent plane at $\varrho\mathbf{n}$, so $\langle\mathbf{c},\mathbf{n}\rangle=\varrho$ and $\gamma=-1/(k\langle\mathbf{n},\mathbf{a}\rangle)$. Hence

$$
\mathbf{c}=\left(\varrho+\frac1k\right)\mathbf{n}-\frac{\mathbf{a}}{k\langle\mathbf{n},\mathbf{a}\rangle} . \tag{26}
$$

Substituting into Eq. 25 (with $\widehat{\mathbf{p}}=\mathbf{p}-\varrho\mathbf{n}$) gives (unnumbered, p. 11):

$$
\tilde d=\frac{\lvert\mathbf{n}\times\mathbf{a}\rvert^2\left(\lvert\widehat{\mathbf{p}}-\mathbf{n}/k\rvert^2-\langle\widehat{\mathbf{p}}-\mathbf{n}/k,\mathbf{a}\rangle^2\right)-\left(\langle\widehat{\mathbf{p}}-\mathbf{n}/k,\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle+1/k\right)^2}{2\left(\langle\widehat{\mathbf{p}}-\mathbf{n}/k,\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle+1/k\right)} .
$$

By Pythagoras the coefficient of $1/k^2$ in the numerator is zero (p. 12). Multiplying numerator and denominator by $k$, in the paper's wording, gives

$$
\tilde d(\mathbf{s},\mathbf{p})=\frac{\frac k2\left(\lvert\mathbf{n}\times\mathbf{a}\rvert^2\lvert\widehat{\mathbf{p}}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{a}\rangle^2\right)-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle\lvert\mathbf{n}\times\mathbf{a}\rvert^2}{k\langle\widehat{\mathbf{p}},\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle+\lvert\mathbf{n}\times\mathbf{a}\rvert^2} . \tag{27}
$$

Reviewer note on the step to Eq. 27: going from the unnumbered expression to Eq. 27 amounts to multiplying by $k/2$, since the factor 2 in the denominator also disappears. Eq. 27 is correct as printed (verified in R5 and Sec. 3.11).

The paper states **no limiting behaviour** for the cone in Sec. 5.3. The cone-to-cylinder and cone-to-plane limits are derived in R5 below.

### 3.8 Torus (Sec. 5.4, pp. 12–13)

**Geometry and terminology (p. 12).** A torus is swept by a circular disc rotated about an axis in the plane of the circle. The disc radius is the *minor radius*. The distance from the disc centre to the axis is the *major radius*. If the major radius is *smaller* than the minor radius, the surface self-intersects:
- the smaller arcs sweep a *lemon-torus* (the inner part);
- the larger arcs sweep an *apple-torus* (the outer part).

A non-self-intersecting torus is also called *apple-shaped*.

**Degenerate cases (p. 12):**
- the torus degenerates to a **sphere** as the major radius vanishes;
- it degenerates to a **cone** as the minor radius tends to infinity;
- the paper's equations reduce appropriately to the sphere and cone fits in these cases;
- if the major radius tends to infinity the torus becomes a **cylinder**. The paper says: "This case will be singular, but mathematically will be close to the cylinder fit." (p. 12).

**Parametrisation (p. 12; Fig. 5, p. 13).**
- $\varrho\mathbf{n}$ ($\lvert\mathbf{n}\rvert=1$) is the torus point whose normal line passes through the origin.
- $k$ is the principal curvature for the minor radius at $\varrho\mathbf{n}$, so the disc radius is $1/k$.
- $s$ is the other principal curvature. Its centre of curvature lies on the axis.
- $\mathbf{a}$ is the unit axis direction: $\mathbf{n}$ by Eq. 14, $\mathbf{a}=(\cos\sigma\sin\tau,\sin\sigma\sin\tau,\cos\tau)$ as in Eq. 21.

**Parameters:** $(\varrho,\varphi,\vartheta,k,s,\sigma,\tau)$, seven, unconstrained (p. 12).

Fig. 5 also shows the following:
- point $\mathbf{m}$ on the axis at distance $1/s$ from the surface along the normal;
- foot point $\mathbf{b}$ on the axis;
- two generating circles at distance $h$ (the major radius) from $\mathbf{b}$;
- labels $\mathbf{q}$ and $\mathbf{r}$ near the right circle's centre;
- a point $\mathbf{c}$ further down the axis.

The text does not refer to $\mathbf{q}$, $\mathbf{r}$, $\mathbf{b}$, $\mathbf{c}$ or $h$.

**Faithful distance (p. 12; proof in [16]).** The paper states that the following nonlinear distance function for tori is faithful up to the first derivative:

$$
\tilde d(\mathbf{s},\mathbf{p})=\tilde d_0(\varrho,\varphi,\vartheta,k,\mathbf{p})-\delta_\epsilon(\varrho,\varphi,\vartheta,k,s,\sigma,\tau,\mathbf{p}), \tag{28}
$$

where $\tilde d_0$ is the sphere function of Eq. 11 (unnumbered, p. 12):

$$
\tilde d_0=\frac k2\left(\lvert\mathbf{p}\rvert^2-2\varrho\langle\mathbf{p},\mathbf{n}\rangle+\varrho^2\right)+\varrho-\langle\mathbf{p},\mathbf{n}\rangle=\frac k2\lvert\widehat{\mathbf{p}}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle ,
$$

and

$$
\delta_\epsilon=\left(\frac ks-1\right)\left[\epsilon\cdot\operatorname{sign}\!\left(\frac{k^2}{s}-k\right)\left|(\widehat{\mathbf{p}}-\mathbf{n}/s)\times\mathbf{a}\right|\,\lvert\mathbf{n}\times\mathbf{a}\rvert+\left\langle(\widehat{\mathbf{p}}-\mathbf{n}/s)\times\mathbf{a},\ \mathbf{n}\times\mathbf{a}\right\rangle\right] \tag{29}
$$

with $\epsilon=+1$ for an apple-torus surface and $\epsilon=-1$ for a lemon-torus surface (p. 13). *Typographical note:* Eq. 29 is printed with a stray comma just before the closing bracket. It has no mathematical meaning and is omitted above. The paper gives **no** true-distance expression $d$ for the torus, and no derivation of Eq. 29. A derivation is given in R6.

**Limits stated by the paper (p. 13):**
- $k=s$: Eq. 29 reduces to the sphere distance of Eq. 13, since $\delta_\epsilon=0$.
- $k\to0$ with $s$ bounded from below: for $\epsilon=-1$ or for $\epsilon=+1$ one obtains the cone distance of **Eq. 24**, the true cone distance, not Eq. 27.
- $s\to0$: Eq. 28 degenerates to the cylinder distance of Eq. 18, with axis direction $\mathbf{n}\times\mathbf{a}$.

The details are referred to [16].

### 3.9 Summary of parametrisations

| Surface | Parameters (count) | Faithful residual | Constraints removed by | Limit behaviour stated by the paper |
|---|---|---|---|---|
| Sphere | $\varrho,\varphi,\vartheta,k$ (4) | Eq. 13 | Eq. 14 | $k\to0$: plane (p. 8) |
| Cylinder | $\varrho,\varphi,\vartheta,\alpha,k$ (5) | Eq. 18 | Eqs. 14, 16, 19, 20 | $k\to0$: plane (p. 10) |
| Cone | $\varrho,\varphi,\vartheta,k,\sigma,\tau$ (6) | Eq. 27 | Eqs. 14, 21 | none printed (see R5) |
| Torus | $\varrho,\varphi,\vartheta,k,s,\sigma,\tau$ (7) + discrete $\epsilon$ | Eqs. 28–29 | Eqs. 14, 21 | $k=s$: sphere; $k\to0$: cone; $s\to0$: cylinder (p. 13) |

### 3.10 Reviewer derivations (not in the paper)

*Everything in this subsection is the reviewer's work. The paper omits these derivations or refers them to [16]. Each claim marked "verified" was checked numerically by the reviewer in the project environment (NumPy 2.5.5), using scratch scripts outside the repository.*

**R1 — Size of the faithful error term.** For the sphere, cylinder and torus, $h=1/k$, so Eq. 6 gives $\tilde d=d+\tfrac{k}{2}d^2=d\,(1+\tfrac{kd}{2})$:
- the relative error of $\tilde d$ is $kd/2$, which is half the ratio of the residual to the radius;
- as $k\to0$, $\tilde d\to d$ **exactly**, which explains why the plane limits are exact;
- for the cone, $h=\lvert\langle\mathbf{n},\mathbf{a}\rangle\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\rvert$, which tends to 0 near the plane through the apex perpendicular to the axis. There $d^2/(2h)$ blows up (see R5).

Verified: the identity holds to about $10^{-14}$ for all four surfaces, and for both torus sheets.

**R2 — Pratt's sphere fit is exactly the paper's Eq. 11.** The paper claims only near-equivalence (p. 7). Expanding Eq. 11:

$$
\tilde d=\tfrac{k}{2}\lvert\mathbf{p}\rvert^2-(1+k\varrho)\langle\mathbf{p},\mathbf{n}\rangle+\varrho+\tfrac{k}{2}\varrho^2 ,
$$

which is Pratt's form (Eq. 8) with

$$
A=\tfrac k2,\qquad (D,E,F)=-(1+k\varrho)\,\mathbf{n},\qquad G=\varrho+\tfrac k2\varrho^2 .
$$

These coefficients satisfy Eq. 9 identically: $(1+k\varrho)^2-2k(\varrho+\tfrac k2\varrho^2)=1$. So $(\varrho,\varphi,\vartheta,k)$ is an unconstrained parametrisation of Pratt's constraint surface, and the two objective functions are identical. Verified (residual gap $9\times10^{-16}$).

Consequences:
- Pratt's closed-form generalised eigenvector solution gives the **global** minimiser of the paper's sphere objective. It can serve as an initial value, or as the final answer.
- As $k\to0$ these coefficients stay bounded: $A\to0$, $(D,E,F)\to-\mathbf{n}$, $G\to\varrho$. The reviewer therefore cannot confirm the paper's statement (p. 8) that terms of Eqs. 8–9 tend to infinity, at least under the Eq. 9 normalisation. The statement does hold under the $A=1$ normalisation.

**R3 — Closed-form $k$ for the separable cases.** Eq. 13 and Eq. 18 are affine in $k$, of the form $\tilde d_i=k\,u_i-v_i$. With the other parameters fixed, the least-squares optimum is

$$
k^\ast=\frac{\sum_i u_i v_i}{\sum_i u_i^2} .
$$

- Sphere: $u_i=\tfrac12\lvert\widehat{\mathbf{p}}_i\rvert^2$, $v_i=\langle\widehat{\mathbf{p}}_i,\mathbf{n}\rangle$.
- Cylinder: $u_i=\tfrac12\lvert\widehat{\mathbf{p}}_i\times\mathbf{a}\rvert^2$, $v_i=\langle\widehat{\mathbf{p}}_i,\mathbf{n}\rangle$.

Verified for the sphere: $k$ is recovered to 12 digits on exact data. Within one sign region of $\operatorname{sign}(k^2/s-k)$, the torus residual Eqs. 28–29 is also affine in $k$, because $\widehat{\mathbf{p}}-\mathbf{n}/s$ does not depend on $k$. The cone residual Eq. 27 is not.

**R4 — Sphere Jacobian (aid for implementers).** From Eqs. 13–16, using $\langle\mathbf{n}^{\varphi},\mathbf{n}\rangle=\langle\mathbf{n}^{\vartheta},\mathbf{n}\rangle=0$:

$$
\frac{\partial\tilde d}{\partial\varrho}=1-k\langle\widehat{\mathbf{p}},\mathbf{n}\rangle,\quad
\frac{\partial\tilde d}{\partial\varphi}=-(1+k\varrho)\langle\widehat{\mathbf{p}},\mathbf{n}^{\varphi}\rangle,\quad
\frac{\partial\tilde d}{\partial\vartheta}=-(1+k\varrho)\langle\widehat{\mathbf{p}},\mathbf{n}^{\vartheta}\rangle,\quad
\frac{\partial\tilde d}{\partial k}=\tfrac12\lvert\widehat{\mathbf{p}}\rvert^2 .
$$

Verified against central differences (maximum gap $8\times10^{-10}$). The derivatives for the cylinder, cone and torus are in [16] and were not derived here.

**R5 — Cone: denominator, nappe and limits.**
- *Denominator.* The denominator of Eq. 27 equals $k\langle\mathbf{n},\mathbf{a}\rangle\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle$ (verified, gap $4\times10^{-16}$). It vanishes on the plane through the apex $\mathbf{c}$ perpendicular to the axis. $\tilde d$ is singular there and grows without bound as data approach that plane.
- *Nappe.* For $k>0$ the base point satisfies $\langle\mathbf{p}-\mathbf{c},\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle=\lvert\mathbf{n}\times\mathbf{a}\rvert^2/k>0$, so dropping the absolute value in Eq. 25 is consistent with the nappe that contains $\varrho\mathbf{n}$. Eq. 27 models that nappe only.
- *Limit $\langle\mathbf{n},\mathbf{a}\rangle\to0$ (half angle $\psi\to0$).* Then $\lvert\mathbf{n}\times\mathbf{a}\rvert\to1$ and Eq. 27 becomes $\tfrac k2(\lvert\widehat{\mathbf{p}}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{a}\rangle^2)-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle$, which is exactly the cylinder Eq. 18. Verified (gap $9\times10^{-16}$, from the support script). The apex in Eq. 26 goes to infinity, but Eq. 27 never uses it.
- *Limit $k\to0$.* Eq. 27 tends to $-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle$, the plane.
- *Limit $\lvert\langle\mathbf{n},\mathbf{a}\rangle\rvert\to1$ ($\psi\to90^\circ$, a flat cone).* $\lvert\mathbf{n}\times\mathbf{a}\rvert\to0$, the apex moves to the base point, and $h\to0$ on the surface itself. The conditions of Eq. 6 fail there, so the parametrisation degenerates.

**R6 — Torus: derivation and meaning of $\epsilon$.** Define:
- $\mathbf{m}=(\varrho+1/s)\mathbf{n}$, the axis point on the normal line (Fig. 5);
- $\mathbf{r}=(\varrho+1/k)\mathbf{n}$, the centre of the generating circle through $\varrho\mathbf{n}$;
- $\mathbf{u}=\mathbf{p}-\mathbf{m}=\widehat{\mathbf{p}}-\mathbf{n}/s$;
- the major radius $R=\lvert 1/k-1/s\rvert\,\lvert\mathbf{n}\times\mathbf{a}\rvert$ and the minor radius $1/k$.

Take $g=(\lvert\mathbf{u}\times\mathbf{a}\rvert\mp R)^2+z^2$, where $z$ is the axial offset of $\mathbf{p}$ from the circle centre, and $h=1/k$. Expanding $\tfrac k2(g-1/k^2)$ with the identity $\langle\mathbf{u},\mathbf{n}\rangle-\langle\mathbf{u},\mathbf{a}\rangle\langle\mathbf{n},\mathbf{a}\rangle=\langle\mathbf{u}\times\mathbf{a},\mathbf{n}\times\mathbf{a}\rangle$ gives Eqs. 28–29 exactly. The sign choice maps to $\epsilon$ as follows:
- $\epsilon=+1$: the generating circle in the **same** meridian half-plane as $\mathbf{p}$, which gives the apple sheet. It is the only relevant sheet for an ordinary ring torus.
- $\epsilon=-1$: the circle in the **opposite** half-plane, which gives the lemon sheet.

For both sheets, $\tilde d=d+\tfrac k2 d^2$. Verified (gaps $\le 5\times10^{-14}$) for $(k,s)=(0.8,0.15),(0.5,0.4),(-0.5,0.3),(0.5,-0.3)$ and both $\epsilon$. Consequences:

- *The paper's $\epsilon$ rule (p. 14) puts the base point on the modelled sheet.* $\varrho\mathbf{n}$ lies on the $\epsilon$-sheet exactly when $\epsilon\,\operatorname{sign}(k)\operatorname{sign}(k-s)=+1$. This is equivalent to the paper's rule: $\epsilon=+1$ if $\lvert k\rvert>\lvert s\rvert$ or $ks<0$, otherwise $-1$. Verified on 2000 random configurations. If $\epsilon$ is held fixed while an iteration takes $k$ across $s$ or across 0, the modelled surface is still a torus sheet, but it no longer passes through $\varrho\mathbf{n}$.
- *Smooth variant.* Fixing the combined sign to $\epsilon\cdot\operatorname{sign}(k^2/s-k):=\operatorname{sign}(s)$ reproduces Eq. 29 with the rule-chosen $\epsilon$ everywhere (verified). It also removes two problems of the printed form:
  - (a) a **kink** in $k$ at $k=s$ for fixed $\epsilon$, which is the sphere configuration. In one test the one-sided slopes were 14.23 and 0.078, against 0.078 on both sides for the variant;
  - (b) a **jump** at $k=0$, which is the cone configuration.

  In this variant $\tilde d$ is affine in $k$.
- *$k=0$ exactly.* With a numerical $\operatorname{sign}(0)=0$ (NumPy), Eq. 29 drops its first term and gives a wrong surface: a maximum deviation of 6.0 from the cone in the reviewer's test. The paper's suggested start at $k=0$ (p. 14) must therefore not be evaluated literally. Start at small $\lvert k\rvert$, or use the smooth variant.
- *$k\to0$ (cone).* The limit is the cone of Eq. 24 whose curvature at $\varrho\mathbf{n}$ is $s$, so the apex follows from Eq. 26 with $k$ replaced by $s$. The correct $\epsilon$ is $-\operatorname{sign}(k)$ for $s>0$, in agreement with the rule. The error is $O(k)$: $1.1\times10^{-5}$ at $\lvert k\rvert=10^{-6}$. The wrong $\epsilon$ gives errors of order 10.
- *$s\to0$ (cylinder).* With $\epsilon=+1$, for either sign of $s$ and fixed $k\ne0$, $\tilde d\to\tfrac k2\lvert\widehat{\mathbf{p}}\times\hat{\mathbf{w}}\rvert^2-\langle\widehat{\mathbf{p}},\mathbf{n}\rangle$ with $\hat{\mathbf{w}}=\mathbf{n}\times\mathbf{a}/\lvert\mathbf{n}\times\mathbf{a}\rvert$. This is Eq. 18 with the axis direction stated by the paper. The error is $O(s)$ ($1.8\times10^{-1}$ at $s=10^{-2}$, $1.8\times10^{-3}$ at $s=10^{-4}$), and $\epsilon=-1$ diverges. Numerically, Eq. 29 suffers catastrophic cancellation as $s\to0$, because two $O(1/s)$ terms cancel inside the bracket and are then multiplied by $k/s$. See the support-script numbers in Sec. 3.11.
- *Identifiability.* If $\mathbf{n}\parallel\mathbf{a}$, then $R=0$ for every $s$, so $s$ is not identifiable. This is consistent with the paper's advice to choose a base point whose normal makes a large angle with the axis (p. 14).

### 3.11 Cross-check against `docs/research/support/check_fitting_formulas.py` (reviewer verification)

The equations above were first transcribed from the 400 dpi renders, then compared term by term with the support script. The reviewer also re-implemented them independently and compared numerically on 500 random points: maximum differences were $\le 1.4\times10^{-14}$ for the sphere, cylinder, cone (faithful and true) and torus ($\epsilon=\pm1$). The support script itself was run unchanged and reported `ALL CHECKS PASSED`.

| Paper equation | Script location | Agreement |
|---|---|---|
| Eq. 14 / Eq. 21 (unit vector from angles) | `unit_from_angles` | identical |
| Eqs. 16, 19, 20 (cylinder axis) | `cylinder_axis` | identical |
| Eq. 10 / Eq. 13 (sphere) | `sphere_true` / `sphere_faithful` | identical |
| Eq. 17 / Eq. 18 (cylinder) | `cylinder_true` / `cylinder_faithful` | identical |
| Eq. 26 (apex), Eq. 24, Eq. 27 (cone) | `cone_frame`, `cone_true`, `cone_faithful` | identical. `sin_na` in the script is $\lvert\mathbf{n}\times\mathbf{a}\rvert=\cos\psi$ (Eq. 23); only the name differs |
| Eqs. 28–29 (torus) | `torus_faithful` | identical, including the $\operatorname{sign}(k^2/s-k)$ factor |
| Torus geometry (not printed in the paper) | `torus_geometry`, `torus_true` | consistent with Fig. 5 and R6. Major radius $\lvert 1/k-1/s\rvert\lvert\mathbf{n}\times\mathbf{a}\rvert$, minor radius $1/k$, centre = foot of $\mathbf{r}$ on the axis |

**No disagreement was found in any formula.** Remarks on scope and conventions (none is an error in the transcription):
1. **Cylinder parameter order.** The script uses $(\varrho,\varphi,\vartheta,k,\alpha)$. The paper prints no tuple for the cylinder, so this is a script convention.
2. **Torus sheets.** `torus_true` models only the $\epsilon=+1$ (apple, same-side) sheet, so the lemon branch is never tested by the script. The reviewer's check covers $\epsilon=-1$ (R6).
3. **$h$ for the torus.** The docstring states $h=1/k$ for the torus. The paper does not print $h$ for the torus; R6 confirms the value.
4. **Cone limit.** The script's "cone → cylinder at $\langle\mathbf{n},\mathbf{a}\rangle=0$" check is a true property (R5), but **the paper does not state it**. Also, `cone_frame` divides by $\langle\mathbf{n},\mathbf{a}\rangle$ to build the (unused) apex, which would give `inf` and a runtime warning if $\langle\mathbf{n},\mathbf{a}\rangle$ were exactly 0.
5. **Untested claims.** The script does not test the paper's torus limits $k\to0$ (cone) or $s\to0$ (cylinder with axis $\mathbf{n}\times\mathbf{a}$), nor Pratt's equivalence. The reviewer's checks of these are in R2 and R6.
6. **`np.sign(0)`.** `torus_faithful` uses `np.sign`. At $k=0$ exactly this gives a wrong residual (R6). At $k=s$ it is harmless because the prefactor $(k/s-1)$ vanishes.
7. **Near-cylinder torus.** The script's near-cylinder output shows the singular behaviour the paper warns about (p. 12): the identity gap grows as $s\to0$.

| $s$ | Identity gap |
|---|---|
| $10^{-3}$ | $1.2\times10^{-10}$ |
| $10^{-5}$ | $1.5\times10^{-6}$ |
| $10^{-7}$ | $1.6\times10^{-2}$ |
| $10^{-9}$ | $1.2\times10^{2}$ |

## 4. Inputs and outputs

**Inputs (for one fit):**
- a point set $\{\mathbf{p}_i\}_{i=1}^m\subset\mathbb{R}^3$, assumed to lie near one surface of the requested type. In the paper these are depth-map points grouped by the segmentation (Secs. 2, 3);
- surface-normal estimates at the points, needed for the initial axis and base point (Sec. 6, p. 13);
- for the torus, the sheet indicator $\epsilon$, or principal-curvature estimates at the *base point* to decide it (p. 14).

**Outputs:**
- the parameter vector: sphere $(\varrho,\varphi,\vartheta,k)$; cylinder $(\varrho,\varphi,\vartheta,\alpha,k)$; cone $(\varrho,\varphi,\vartheta,k,\sigma,\tau)$; torus $(\varrho,\varphi,\vartheta,k,s,\sigma,\tau)$ with $\epsilon$;
- these are expressed in a frame whose origin is the base point (Sec. 6, p. 13);
- implicitly, the residuals $\tilde d(\mathbf{s},\mathbf{p}_i)$.

Inside the segmentation, every model also carries the selection quantities Area, Error of Fit, Quality of Fit and Surface Type (p. 4).

## 5. Algorithm steps

Pseudocode in the reviewer's words. Each step cites the paper.

```
SEGMENTATION  (recover-and-select, Sec. 2, pp. 3-4)
  place seed regions at arbitrary locations of the depth map            (Fig. 1)
  for every seed and every primitive type: approximate a model;
      reject grossly mismatching models
  repeat
      grow all valid models for the same number of steps (overlaps allowed) (Fig. 2 left)
      among overlapping models select the optimal one(s) by a weighted sum of:
          Area            = number of image elements in the model
          Error of Fit    = maximum or average distance to the model
          Quality of Fit  = number of parameters of the model
          Surface Type    = class; at similar goodness of fit prefer the simpler
                            type, in the order plane < sphere < cylinder < cone < torus  [2,3]
      reject models with poor error of fit, even if they do not overlap
  until a final segmentation is reached                                  (Fig. 2 right)

FIT ONE REGION  (Secs. 5-6, pp. 7-14)
  1  unless sphere: estimate the rotational axis a from surface normals
       (method of [16]: from many four-tuples of normals; or least-squares axis of Pottmann [17])
  2  choose a surface point with a normal estimate = "base point"; put the origin there
       -> n (hence phi, theta) from that normal; rho := 0
       (the final surface need not pass through the base point, because rho may change)
       torus: choose the base point whose normal makes as large an angle as possible with a
  3  type-specific initial values
       sphere   : k from a linear least-squares problem, other parameters fixed
       cylinder : adjust n to be perpendicular to a; alpha := angle between a and n^theta;
                  1/k := distance of the base point from the axis, signed by the direction of n
       cone     : (sigma, tau) from a; 1/k := distance from the base point to the axis
                  measured ALONG the estimated normal line
       torus    : (sigma, tau) from a; 1/s := distance along the normal from the base point to the axis
                  option A: k := 0 (start from a cone), fit with eps = +1 and with eps = -1
                  option B (more robust): estimate the principal curvatures at the base point;
                     s is one of them, so k follows (Gaussian curvature suffices);
                     eps := +1 if |k| > |s| or k*s < 0, else -1
                  the point set must not contain both apple and lemon points; otherwise split it
                  first by curvature using the same criterion
  4  minimise sum_i dtilde(s, p_i)^2 (Eq. 7 with Eq. 13 / 18 / 27 / 28-29) over the
     unconstrained parameters with Levenberg-Marquardt [6]
```

Reviewer cautions for step 3, torus option A: do not evaluate Eq. 29 at exactly $k=0$ with $\operatorname{sign}(0)=0$ (R6). The paper gives no details for the following, which are therefore open:
- how the normal is adjusted for the cylinder; the reviewer reads it as projection onto the plane perpendicular to $\mathbf{a}$ followed by renormalisation;
- how a distance along the normal to the axis is measured when, in noisy data, the normal line and the axis are skew.

## 6. Computational complexity

The paper reports **no** complexity analysis, run times, iteration counts or hardware. Its only cost remark is that the nonlinear methods buy their extra accuracy with some additional computing time, compared with linear algebraic fits (Sec. 5, p. 7).

*Reviewer interpretation.* One residual evaluation costs $O(m)$. One Levenberg–Marquardt iteration costs $O(mp^2)$, with $p\le7$ parameters. For the sphere, Pratt's equivalent formulation (R2) is a $5\times5$ generalised eigenproblem after an $O(m)$ moment accumulation.

## 7. Accuracy and robustness (as reported)

**Quantitative (Sec. 7, p. 15).** On simulated 3D data accurate to **five significant digits**, the recovered models fitted the data to at least **four significant digits** in all cases. The segmentations were consistent with the underlying primitives. No other numbers are given.

**Statements on numerical stability and degenerate cases, collected from the paper:**
- Computational singularities of $d$ (vanishing denominators, non-differentiability, cancellation of similar quantities) make $d$ and its derivatives unstable. Remedy: a parametrisation that keeps critical values off the border of $G$, plus the faithful modification (Sec. 4, pp. 5–6).
- $\sum(g-h^2)^2$ over-weights distant points and flattens the objective near the solution. $\sum\tilde d^2$ avoids this (p. 6).
- The authors' approach is better behaved than Taubin's with respect to singularities (p. 7).
- Nonlinear methods with centre or axis position parameters become ill-conditioned in limiting situations [4]; the present methods were designed to overcome this (p. 7).
- Sphere: Eq. 11 stays bounded as $k\to0$ and becomes plane fitting. The paper says Eqs. 8–9 do not stay bounded (p. 8; questioned in R2).
- Cylinder: Eq. 18 behaves well as $k\to0$, while Eq. 17 subtracts two large quantities. $\varrho$ is bounded by the scanner geometry (p. 10).
- Torus: the major-radius-to-infinity case (cylinder) is singular but mathematically close to the cylinder fit (p. 12). The limits $k=s$, $k\to0$ and $s\to0$ reduce to the sphere, cone and cylinder (p. 13).
- Torus initialisation: choosing the base point with the normal at a large angle to the axis improves conditioning. The $\epsilon$ decision is clear for a well-placed base point (p. 14).
- Conclusion: the methods avoid all singularities except for the torus, where the problem can be overcome by choosing the origin appropriately (Sec. 7, p. 16). Which torus singularity is meant is not specified.
- Robustness in the sense of the title: as the principal curvatures decrease or become equal, the results tend to the best-fitting surfaces of simpler type (Abstract, p. 2; Sec. 7, p. 16).

No study of noise, outliers or convergence is reported.

## 8. Experimental methodology and results

| Test | Data | What is shown | Reported result |
|---|---|---|---|
| Peg (simulated) | depth map of a cylinder with a spherical end (Fig. 1, p. 3) | seed placement (Fig. 1 right), intermediate grown/selected regions and final segmentation (Fig. 2, p. 4) | final segmentation into the cylinder and sphere regions (Fig. 2 right) |
| Simulated part | depth map with one cone, one cylinder and two spheres (Fig. 6, p. 14) | seeds (Fig. 6 right), intermediate regions and final segmentation (Fig. 7, p. 14) | segmentation consistent with the primitives |
| All simulated data | accurate to five significant digits (p. 15) | — | models fit the data to at least four significant digits, in all cases (p. 15) |
| Heriot-Watt test part (real) | depth map captured with a 3D Scanners *Replica* device (p. 15) | seeds (Fig. 8, p. 15), intermediate regions and final segmentation (Fig. 9, p. 15) | qualitative only: less clean than on simulated data, but adequate for the later model-building steps (p. 15) |

In the figures (reviewer's visual reading), the seeds appear as small square blocks on a regular grid. Their size is not stated.

**Not reported** in this paper:
- noise levels, point counts and depth-map resolution;
- seed or patch sizes and selection-criterion weights;
- iteration counts, stopping criteria, run times and hardware;
- per-parameter errors;
- comparisons with other fitting methods, including Pratt, Taubin, algebraic quadrics and geometric fits with centre or axis parameters;
- any experiment containing a **torus**.

The surface types of the Heriot-Watt part are not listed. The authors state that space limitations preclude a full presentation (p. 16).

## 9. Limitations

### 9.1 Stated by the authors
- The experimental presentation is incomplete because of space limitations (p. 16).
- The torus is singular as the major radius tends to infinity (the cylinder case) (p. 12). Torus singularities have to be avoided by choosing the origin (p. 16).
- Good initial estimates are required by any iterative method such as Levenberg–Marquardt (Sec. 6, p. 13).
- The torus fit assumes the point set does not mix apple and lemon sheets. Otherwise the points must first be separated using curvature estimates (p. 14).
- Segmentation of real scanner data is less clean than of simulated data (p. 15).
- $\varrho$ is assumed bounded by the scanner configuration (p. 10).
- Nonlinear fitting costs more computing time than linear algebraic fitting (p. 7).
- Derivatives, the faithfulness proof and the axis-estimation method are only in [16] (pp. 2, 6, 12, 13).

### 9.2 Observed by the reviewer (interpretation)
- **Faithful is not geometric.** The minimiser of $\sum\tilde d^2$ differs from the orthogonal-distance minimiser at second order in residual/radius (R1). For noisy data on small radii the bias can matter, which is a concern for fillets.
- **Polar singularities.** At $\vartheta\in\{0,\pi\}$, $\mathbf{n}^{\varphi}=0$ (Eq. 15) and $\varphi$ is undefined. The same holds for $\tau\in\{0,\pi\}$ in Eq. 21. The Jacobian loses rank there. The paper does not discuss this. Because the frame is free once the origin is at the base point, it can be rotated so that $\mathbf{n}$ and $\mathbf{a}$ start near the equator.
- **Rank deficiency at degenerate types.**
  - For $k\to0$, the cylinder angle $\alpha$ and the cone axis $(\sigma,\tau)$ drop out of the residual.
  - For the torus, $s$ drops out when $\mathbf{n}\parallel\mathbf{a}$.
  - In the cone, $k$ and $\langle\mathbf{n},\mathbf{a}\rangle$ trade off near the cylinder limit.

  An implementation must detect these cases and switch to the simpler type. The selection step of Sec. 2 does this only implicitly.
- **Cone near the apex.** The cone residual is singular on the plane through the apex perpendicular to the axis, and degrades for data close to the apex (R5). It models only one nappe.
- **Torus.** The torus formula needs careful handling of $\operatorname{sign}(\cdot)$ at $k=0$, has a kink at $k=s$ for fixed $\epsilon$, and suffers cancellation for $s\to0$ (R6, Sec. 3.11).
- **No robust estimation.** The paper uses plain least squares, with no outlier weighting, and gives no weighting for nonuniform sampling.
- **No quantitative validation.** The only figure of merit is four significant digits of fit on near-exact synthetic data. There is no torus demonstration at all.

## 10. Relevance to ReShape (reviewer interpretation)

**Design-intent mode (idealised geometry).**
- Eqs. 13, 18, 27 and 28–29 are ready-made residuals for fitting analytic primitives to clusters of mesh vertices. They need no constraints and no square roots, apart from the norm in Eq. 29, and use few parameters.
- Their main value for ReShape is **graceful degeneration**. The paper states:
  - sphere $k\to0$ and cylinder $k\to0$ give the plane;
  - torus $k=s$ gives the sphere, $k\to0$ the cone and $s\to0$ the cylinder.

  The reviewer adds that the cone with $\langle\mathbf{n},\mathbf{a}\rangle\to0$ gives the cylinder (R5). A fit can therefore be *snapped* to a simpler type by testing fitted curvatures against tolerances ($k\approx0$, $k\approx s$, $\langle\mathbf{n},\mathbf{a}\rangle\approx0$), instead of refitting from scratch.
- This matches the Besl–Jain ordering used for selection (p. 4) and the design-intent principle of preferring the simpler type.
- The axis-based parametrisation also allows constrained refits later. Examples: fixing $(\sigma,\tau)$ to a global axis direction, or forcing coaxiality, by sharing parameters between surfaces. The paper does not propose this.
- The torus is the natural model for constant-radius fillets between a cylinder and a plane. Lemon and apple sheets arise for small major radii.

**As-is mode (FEA-deformed geometry).**
- Deformed surfaces are only approximately analytic. The faithful fit gives a nearest analytic surface plus a residual field.
- For deviation reporting, the **true** distances should be evaluated after fitting: Eqs. 10, 17 and 24, and the torus distance in R6. $\tilde d$ overestimates or underestimates by $kd^2/2$ (R1).
- Illustrative numbers from R1 (reviewer arithmetic, not from the paper): a deviation of 0.5 mm on a radius of 50 mm gives a 0.5 % distortion of the residual, but on a 2 mm fillet it gives 12.5 %.
- The residual statistics (Error of Fit, p. 4) are the natural test for whether a region is still analytic enough, or should become freeform.
- The decoupling of the base point from the surface ($\varrho$ free) suits deformed parts, where the initial normal estimates are only approximate.

**Mesh input specifics.** STL meshes provide vertex and face normals directly, so the base-point normal and normal-based axis estimation ([16], [17]) are cheap. Two points are not addressed by the paper, which works on depth-map pixels:
- sampling-density weighting, for example by vertex area;
- outliers.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

**NumPy / SciPy (core of the implementation).**
- The four residuals vectorise directly over $(m,3)$ arrays (the support script already does this).
- `scipy.optimize.least_squares` (available per the stack report) provides Levenberg–Marquardt via `method='lm'`, which matches the paper's choice. `method='trf'` with robust losses such as `huber` is also available for outlier-tolerant fits.
- Jacobians: the sphere Jacobian is in R4. The others must be derived by hand or taken from [16], or approximated with finite differences, because SymPy is not installed (stack report, Part 1c).
- The separable $k$ for the sphere and cylinder (R3) allows variable projection.
- Pratt's sphere (R2) gives a closed-form global start. It needs a generalised eigenproblem with an indefinite constraint matrix; `scipy.linalg` routines are available, and the formulation is to be verified.

**trimesh.**
- Vertex and face normals for base-point selection and axis estimation.
- `trimesh.points.plane_fit` and `trimesh.nsphere.fit_nsphere` worked in the stack probe. Which normalisation `fit_nsphere` uses is to be verified.
- `vertex_defects` worked, which is relevant for Gaussian-curvature-based torus initialisation (option B in Sec. 5).
- `discrete_mean_curvature_measure` failed in the probe because `rtree` is missing.

**OpenCascade (pythonocc-core).** The stack report lists `gp_Sphere`, `gp_Cylinder`, `gp_Cone`, `gp_Torus`, `gp_Ax3`, `Geom_SphericalSurface`, `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom_ToroidalSurface`, `GeomAPI_ProjectPointOnSurf` and `BRepBuilderAPI_MakeFace` as available. The mapping from the paper's parameters (reviewer derivation) is:

| Surface | Mapping |
|---|---|
| Sphere | centre $(\varrho+1/k)\mathbf{n}$, radius $1/\lvert k\rvert$ |
| Cylinder | axis through $(\varrho+1/k)\mathbf{n}$ with direction $\mathbf{a}$, radius $1/\lvert k\rvert$ |
| Cone | apex $\mathbf{c}$ (Eq. 26), axis $\mathbf{a}$, semi-angle $\psi$ with $\sin\psi=\lvert\langle\mathbf{n},\mathbf{a}\rangle\rvert$ (Eq. 23). How these map onto the `gp_Cone` constructor (reference radius, location, sign of the angle) is a candidate OCCT API usage, to be verified. |
| Torus | centre = foot of $(\varrho+1/k)\mathbf{n}$ on the axis through $(\varrho+1/s)\mathbf{n}$, axis $\mathbf{a}$, major radius $\lvert1/k-1/s\rvert\lvert\mathbf{n}\times\mathbf{a}\rvert$, minor radius $1/\lvert k\rvert$. Whether OCCT accepts major < minor radius (self-intersecting apple and lemon tori), and how faces on such tori behave, is to be verified. |

`GeomAPI_ProjectPointOnSurf` can independently verify the true distances; the stack report measured about 183 µs per point, against tens of ns for closed-form NumPy distances.

**Custom development needed:**
- the axis estimator from normals (the method of [16] is not described in this paper; [17] has to be read);
- base-point selection and frame reorientation (to avoid the polar singularities in 9.2);
- torus $\epsilon$ handling: the rule of p. 14, or the smooth combined-sign variant of R6;
- detection of degenerate types and snapping to simpler types;
- true-distance evaluation for reporting;
- a segmentation (region growing and model selection) adapted to triangle meshes;
- all Jacobians except the sphere's.

## 12. Key cited references worth following

References as printed in the paper (pp. 16–17):

- [16] G. Lukács, A. D. Marshall, and R. R. Martin, *Geometric least-squares fitting of spheres, cylinders, cones and tori*, RECCAD, Deliverable Document 2 and 3, COPERNICUS project, No 1068 (Budapest) (R. R. Martin and T. Várady, eds.), Geometric Modelling Laboratory Studies/1997/5, Computer and Automation Research Institute, Budapest, July 1997. — Contains the faithfulness proof, all partial derivatives, the torus limit proofs and the four-tuple-of-normals axis estimator, all omitted here. It is essential for implementation.
- [17] H. Pottmann and T. Randrup, *Rotational and helical surface approximation for reverse engineering*, Tech. Report 43, Institut für Geometrie, Technische Universität Wien, A-1040 Wien, Wiedner Hauptstraße 8–10, Austria, June 1997, Submitted to Computing. — The least-squares rotational-axis estimator proposed for initial values.
- [18] V. Pratt, *Direct least-squares fitting of algebraic surfaces*, COMPUTER GRAPHICS Proceedings, vol. 21, Annual Conference Series, no. 4, ACM, Addison Wesley, July 1987, Proceedings of the SIGGRAPH 87 Conference, 145–152, Anaheim, California, 27-31 July 1987. — Source of Eqs. 8–9, which turn out to be exactly equivalent to the paper's sphere objective (R2). A closed-form sphere initialiser.
- [21] G. Taubin, *Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations with applications to edge and range image segmentation*, IEEE Transactions on Pattern Analysis and Machine Intelligence **13** (11), 1115–1138, 1991. — The gradient-normalised algebraic distance that the faithful approach is compared with.
- [6] Å. Björk, *Numerical methods for least squares problems*, SIAM. Society for Industrial and Applied Mathematics, Philadelphia, 1996. — Reference for Levenberg–Marquardt and separable nonlinear least squares. The author's name is commonly spelled Björck; the spelling above is as printed.
- [14] A. Leonardis, A. Gupta, and R. Bajcsy. *Segmentation of range images as the search for geometric parametric models.* International Journal of Computer Vision, **14**, 253–277, 1995. — The recover-and-select segmentation in which the fits are embedded.
- [3] P. J. Besl and R. K. Jain, *Segmentation Through Variable-Order Surface Fitting*, IEEE Transactions on Pattern Analysis and Machine Intelligence, **10** (2), 167–192, 1988. — Origin of the surface-type ordering used in model selection.
- [4] R. M. Bolle and D. B. Cooper, *On optimally combining pieces of information, with application to estimating 3-D complex-object position from range data*, IEEE Transactions on Pattern Analysis and Machine Intelligence **8**, 5, 619–638, 1986. — Example of centre/axis parametrisations that become ill-conditioned in limiting cases.
- [20] P. L. Rosin, *Analysing error of fit functions for ellipses*, Pattern Recognition Letters **17**, 1461–1470, 1996. — Bias caused by a careless choice of error-of-fit function.
- [9] W. Gander, G.H. Golub, and R. Strebel, *Least-squares fitting of circles and ellipses*, BIT **34**, 558–578, 1994. — Classic comparison of algebraic and geometric fits, useful as a 2D analogue.

## 13. Open questions and items needing verification

1. **Obtain [16].** Without it, the faithfulness proof, the Jacobians for the cylinder, cone and torus, the torus limit proofs and the axis-from-four-normals method are unavailable.
2. **Unspecified *Error of Fit* (p. 4).** It is not stated whether it uses $d$ or $\tilde d$, or the maximum or the average. The weights of the cost-benefit sum, the growth step size, the seed size and the rejection thresholds are also not given.
3. **Unspecified Levenberg–Marquardt settings.** Damping strategy, stopping criteria and convergence behaviour are not reported.
4. **Skew axis and normal line.** How the distance from the base point to the axis along the normal (cone $1/k$, torus $1/s$, pp. 13–14) is defined when the normal line and the estimated axis are skew.
5. **Which torus singularity** the paper means when it says the torus problem can be overcome by choosing the origin (p. 16). Candidates (reviewer):
   - the norm $\lvert(\widehat{\mathbf{p}}-\mathbf{n}/s)\times\mathbf{a}\rvert$, which is non-differentiable on the axis;
   - $\mathbf{n}\parallel\mathbf{a}$;
   - $s\to0$.
6. **Evaluating $k=0$ in practice.** How the authors evaluated $\operatorname{sign}(k^2/s-k)$ at the suggested starting value $k=0$ (p. 14). See R6.
7. **The claim about Eqs. 8–9 (p. 8).** The paper says terms of Pratt's objective and constraint tend to infinity as $k\to0$. The reviewer's derivation (R2) finds them bounded under Eq. 9. Possibly the paper means the $A=1$ normalisation or the centre and radius parameters; this needs confirmation.
8. **Surface types of the Heriot-Watt part** (Figs. 8–9). Not stated; in particular, whether any torus was fitted on real data.
9. **Accuracy on real data.** No numbers are given.
10. **Meaning of the Fig. 5 labels** $\mathbf{q}$, $\mathbf{r}$, $\mathbf{b}$, $\mathbf{c}$. They are not referenced in the text. The reviewer's reading ($\mathbf{r}$ = generating-circle centre, $\mathbf{b}$ = its foot on the axis) is used in R6 and in the support script.
11. **OCCT parameter conventions**, to be verified: `gp_Cone` (semi-angle sign, reference radius) and the `gp_Torus` / `Geom_ToroidalSurface` acceptance of major radius < minor radius.
12. **Minor typographical slips in the printed text.** A missing "than" in the abstract sentence about surfaces other than planes (p. 2); "by" for "be" (p. 5); a doubled "or", and "then" for "than" (p. 12); the stray comma in Eq. 29 (p. 12). None affects the mathematics.
