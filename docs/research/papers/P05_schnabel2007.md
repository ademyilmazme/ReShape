# P05 — Efficient RANSAC for Point-Cloud Shape Detection

| Field | Value |
|---|---|
| Citation key | Schnabel2007 |
| Authors | Ruwen Schnabel, Roland Wahl, Reinhard Klein (Universität Bonn, Computer Graphics Group) |
| Title | Efficient RANSAC for Point-Cloud Shape Detection |
| Venue | Computer Graphics Forum 26(2), pp. 214–226 (published record, Crossref-confirmed). The local PDF does **not** print this: its header reads "Volume 0 (1981), Number 0 pp. 1–12", which is a journal-template placeholder. |
| Year | 2007 (published record; the PDF footer reads "© The Eurographics Association and Blackwell Publishing 2007") |
| DOI | Not printed in this PDF. Published record (Crossref): 10.1111/j.1467-8659.2007.01016.x |
| Local file | `references/Papers/05 — Efficient RANSAC for Point-Cloud Shape Detection.pdf` (local only, not in Git) |
| Version read | Preprint / author version in the CGF template with a placeholder volume header (not the publisher's paginated version) |
| Page mapping | Not possible. The printed placeholder pages 1–12 coincide with the PDF page index; the published article spans pp. 214–226 (13 pages), so the layout differs. All locators below are PDF pages. |
| Pages read | 1–12 of 12 |
| Review status | Fully reviewed |

Reading note: the Read tool refused the PDF as "password-protected"; all pages were rendered to PNG (150 dpi) and every equation and table was re-rendered at 300 dpi before transcription. All pages were legible.

## 1. Problem addressed

The paper detects instances of five basic shapes (planes, spheres, cylinders, cones, tori) in an unorganized point cloud with per-point normals. It splits the cloud into a set of shape proxies, each with its own disjoint point set, plus a set of remaining points (Abstract, p. 1; Sec. 3, p. 4). The stated goals are robustness to heavy noise and many outliers, and enough speed for point clouds with millions of samples. The abstract claims these are decomposed in under a minute (Abstract, p. 1). Plain RANSAC is robust, general and simple, but it is slow without optimization (Sec. 2.1, p. 3). The paper's contribution is to make it efficient (Sec. 1, pp. 1–2).

The authors say explicitly that they do not implement a full reverse-engineering pipeline (Sec. 2, p. 3). The method does not need a triangulation, unlike [BMV01] (Sec. 2, p. 3). It does not try to find a proxy for every part of the surface (Sec. 6, p. 10).

## 2. Proposed methodology

The method is a greedy, iterative RANSAC with these components:

1. **Candidate generation from minimal sets with normals** (Sec. 4.1, pp. 4–5). Using normals reduces the number of points needed per shape. The method always draws one more sample than the theoretical minimum, so that the extra sample can verify the candidate immediately [MC02]. For each minimal set it creates candidates of *all* shape types and puts them in one candidate set $\mathcal{C}$. This means no ordering among shape types is needed (Sec. 3, p. 4).
2. **Localized sampling with an octree** (Sec. 4.3.1, pp. 5–6). The first point is drawn uniformly. The remaining points of the minimal set are drawn from one octree cell that contains the first point. The cell's level is chosen from an adaptive distribution (level weighting, Sec. 4.3.1.1, p. 6).
3. **Probabilistic acceptance and stopping** (Sec. 4.3.2, p. 6; Algorithm 1, p. 4). Candidates are added in small batches. The best candidate is extracted once the probability of having overlooked an equally large shape is low enough. The run stops when even a shape of the minimum size $\tau$ would have been found with high probability.
4. **Score function** (Sec. 4.4, pp. 6–7). A point counts toward a shape if it lies inside an $\varepsilon$-band around the shape and its normal deviates by less than $\alpha$. Only points in the largest connected component count, and that component is found in a bitmap over the shape's parameter domain (Sec. 4.4.1, p. 7).
5. **Lazy score evaluation** (Sec. 4.5, p. 7). The cloud is split into disjoint random subsets. Each candidate is scored on the first subset only, and the full score is extrapolated as a confidence interval from the hypergeometric distribution. More subsets are evaluated only while the intervals of competing candidates overlap. Each subset has its own octree (Sec. 4.5.2, p. 7).
6. **Refitting** (Sec. 4.6, p. 8). The extracted shape is refitted by least squares on its compatible points within $3\varepsilon$ [Sha98].

## 3. Mathematical foundation

### 3.1 Notation (Sec. 3, p. 4)

- $\mathcal{P}=\{p_1,\dots,p_N\}$: input points with normals $\{n_1,\dots,n_N\}$.
- $\Psi=\{\psi_1,\dots,\psi_n\}$: detected shapes. $\mathcal{P}_{\psi_1},\dots,\mathcal{P}_{\psi_n}\subset\mathcal{P}$: their disjoint point sets.
- $\mathcal{R}=\mathcal{P}\setminus\{\mathcal{P}_{\psi_1},\dots,\mathcal{P}_{\psi_n}\}$: remaining points.
- $\mathcal{C}$: current candidate set. $m$: best candidate. $|m|$: its size in points.
- $\tau$: user-defined minimal shape size. $p_t$: probability threshold.
- $\varepsilon$: maximum point-to-shape distance of a compatible point. $\alpha$: maximum normal deviation.

### 3.2 Detection probability and number of candidates (Sec. 4.2.1, p. 5)

Let the cloud have size $N$ and let a shape $\psi$ contain $n$ points. Let $k$ be the size of a minimal set. If any $k$ points of the shape give an appropriate candidate, then the probability of detecting $\psi$ in one draw is:

**Eq. (1)**

$$
P(n)=\binom{n}{k}\Big/\binom{N}{k}\approx\left(\frac{n}{N}\right)^{k}
$$

The probability of at least one success after $s$ candidates is:

**Eq. (2)**

$$
P(n,s)=1-\bigl(1-P(n)\bigr)^{s}
$$

The number of candidates $T$ needed to detect shapes of size $n$ with probability at least $p_t$ is:

**Eq. (3)**

$$
T\ \ge\ \frac{\ln(1-p_t)}{\ln\bigl(1-P(n)\bigr)}
$$

For small $P(n)$, using $\ln(1-P(n))=-P(n)+O(P(n)^2)$:

**Eq. (4)**

$$
T\approx\frac{-\ln(1-p_t)}{P(n)}
$$

If $C$ is the cost of evaluating the score function, then the asymptotic cost of RANSAC is $O(TC)=O\!\left(\tfrac{1}{P(n)}\,C\right)$ (Sec. 4.2.1, p. 5).

### 3.3 Localized sampling probability (Sec. 4.3.1, pp. 5–6)

The first sample $p_1$ is drawn from all points. Then an octree cell $C$ containing $p_1$ is chosen at random from any level. The other $k-1$ samples are drawn only from $C$. The resulting probability is:

**Eq. (5)**

$$
P_{local}(n)=P(p_1\in\psi)\,P(p_2\dots p_k\in\psi\mid p_2\dots p_k\in C)
$$

The first factor equals $n/N$. The analysis assumes that, for every $p_i\in\psi$, some cell $C$ exists in which $\psi$ is supported by half of the points (allowing up to 50% local noise and outliers). The probability of choosing such a good cell is conservatively estimated as $1/d$, where $d$ is the octree depth. Within a good cell, the conditional probability is printed as:

$$
\frac{\binom{|C|/2}{k-1}}{\binom{|C|}{k-1}}\approx\left(\tfrac12\right)^{k-1}
$$

Substituting gives:

**Eq. (6)**

$$
P_{local}(n)=\frac{n}{N\,d\,2^{k-1}}
$$

So the dependence on $n/N$ falls from power $k$ (Eq. 1) to power 1. The authors state that sampling does not reduce the stability of shape estimation, because large shapes can be estimated from large cells (p. 6).

**Worked example (p. 6, Fig. 2 on p. 5).** A cylinder of 1066 points. In the body text, 341,547 points of the original 2 million remain at that point. The Fig. 2 caption says 341,587 points and a relative size of 1/3000. Uniform sampling would need 151,522,829 candidates for a 99% detection probability; localized sampling needs 64,929. The paper describes this as three orders of magnitude, "the difference between hours and seconds".

*Reviewer check (own arithmetic, not stated in the paper):* Eq. (4) with $N=341{,}587$, $n=1066$, $k=3$, $p_t=0.99$ gives 151,522,830. Eq. (6) in Eq. (4) with $d=11$ gives 64,929.6. Both match the printed numbers. The example therefore implies $k=3$ and an octree depth of 11, although neither is stated. It also suggests that the caption's 341,587 is correct and that the body text's 341,547 is a typo.

### 3.4 Level weighting (Sec. 4.3.1.1, p. 6)

The level probability $P_l$ starts at $1/d$. For each level $l$, the sum $\sigma_l$ of the scores of candidates generated from cells on that level is tracked. After a given number of candidates (the number is not stated), the distribution is updated:

**Eq. (7)**

$$
\hat P_l = x\,\frac{\sigma_l}{w\,P_l}+(1-x)\,\frac{1}{d},\qquad w=\sum_{i=1}^{d}\frac{\sigma}{P_i}\ \ \text{(as printed)}
$$

The paper uses $x=0.9$, so at least 10% of samples stay uniformly spread over the levels. This lets the method notice when other levels become important as points are removed.

*Note:* the printed normalizer has $\sigma$ without a subscript. It presumably means $\sigma_i$, which would make $\sum_l\hat P_l=1$. That is the reviewer's reading, not a statement in the paper.

### 3.5 Score (Sec. 4.4, pp. 6–7)

The score is $\sigma_{\mathcal{P}}(\psi)=|\mathcal{P}_\psi|$, and $\mathcal{P}_\psi$ is computed in two steps:

$$
\hat{\mathcal{P}}_\psi=\{\,p\mid p\in\mathcal{P}\ \wedge\ d(\psi,p)<\varepsilon\ \wedge\ \arccos\bigl(|n(p)\cdot n(\psi,p)|\bigr)<\alpha\,\}
$$

$$
\mathcal{P}_\psi=\mathit{maxcomponent}(\psi,\hat{\mathcal{P}}_\psi)
$$

Here $d(\psi,p)$ is the Euclidean distance from $p$ to $\psi$, $n(p)$ is the normal at $p$, and $n(\psi,p)$ is the normal of $\psi$ at the projection of $p$ onto $\psi$. The function $\mathit{maxcomponent}$ returns the points whose projections onto $\psi$ form the largest connected component. The absolute value in the normal test means normal orientation does not matter.

**Connected components (Sec. 4.4.1, p. 7).** Components are found in a bitmap over the shape's parameter domain. A pixel is set if a point projects into it. The pixel size $\beta$ should ideally match the distance between neighbouring points (the sampling resolution). For irregular sampling, $\beta$ should be the minimal sampling resolution that holds everywhere. The parametrizations are:

- planes and cylinders: straightforward;
- spheres: one bitmap per hemisphere, using the low-distortion map of [SC97];
- cones: flat cones use angle and distance to the apex (a disk in the bitmap). Acute cones use distance to the apex and arc length (a triangular domain), because the first choice gives overly large bitmaps when points are far from the apex.

### 3.6 Lazy score evaluation with confidence intervals (Sec. 4.5.1, p. 7)

$\mathcal{P}$ is split into disjoint random subsets $\mathcal{P}=\{\mathcal{S}_1\dots\mathcal{S}_r\}$. A verified candidate is first scored only on $\mathcal{S}_1$, without extracting connected components. The full score is extrapolated as:

**Eq. (8)**

$$
\hat\sigma_{\mathcal{P}}(\psi)=-1-f\bigl(-2-|\mathcal{S}_1|,\,-2-|\mathcal{P}|,\,-1-\sigma_{\mathcal{S}_1}(\psi)\bigr)
$$

**Eq. (9)**

$$
f(N,x,n)=\frac{xn\pm\sqrt{\dfrac{xn(N-x)(N-n)}{N-1}}}{N}
$$

$f$ is the mean plus or minus the standard deviation of the hypergeometric distribution. $\hat\sigma_{\mathcal{P}}(\psi)$ is an interval $[a,b]$ of likely values of the true score, with expected value $E(\sigma_{\mathcal{P}}(\psi))=\frac{a+b}{2}$. The best candidate $\psi_m$ is the one with the highest expected value. If the interval of $\psi_m$ overlaps that of another candidate $\psi_i$, both are scored on one more subset and re-extrapolated with the accumulated counts (unnumbered, p. 7):

$$
\hat\sigma_{\mathcal{P}}(\psi)=-1-f\Bigl(-2-\sum_i|\mathcal{S}_i|,\,-2-|\mathcal{P}|,\,-1-\sum_i\sigma_{\mathcal{S}_i}(\psi)\Bigr)
$$

Subsets are added until the intervals no longer overlap. Each time a subset is added, the largest connected component is recomputed over all compatible points found so far. The bitmap resolution is then adjusted to $x\beta$, where $\frac{1}{x}=\frac{\sum_i|\mathcal{S}_i|}{|\mathcal{P}|}$ is the fraction of points tested so far (p. 7). Note that this $x$ is not the $x$ of Eq. (7).

*Reviewer interpretation (own algebra, checked numerically against Eqs. (8)–(9) for three sample cases; not in the paper):* substituting the negative arguments into Eq. (9), with $s=\sigma_{\mathcal{S}_1}(\psi)$, $S=|\mathcal{S}_1|$ and $P=|\mathcal{P}|$, gives the interval

$$
\hat\sigma_{\mathcal{P}}=\frac{(P+2)(s+1)}{S+2}-1\ \pm\ \frac{1}{S+2}\sqrt{\frac{(P+2)(s+1)(P-S)(S+1-s)}{S+3}}
$$

The centre is approximately $s\,P/S$, a scaled-up sample count. The negative-argument form is a compact way of writing an inverse (population-from-sample) hypergeometric estimate. The paper attributes it only to standard inferential statistics and gives no derivation.

### 3.7 Shape estimation from points with normals (Sec. 4.1, pp. 4–5)

Each point fixes one shape parameter, and its normal fixes two more (p. 4). The shapes have between three and seven parameters.

| Shape | Samples used | Construction (as described) | Verification |
|---|---|---|---|
| Plane | $\{p_1,p_2,p_3\}$ (normals not needed for the construction) | Plane through the three points | Deviation of the plane normal from each of $n_1,n_2,n_3$ must be below $\alpha$ |
| Sphere | 2 points with normals (a third used for verification) | Centre $c$ is the midpoint of the shortest segment between the lines $p_1+t\,n_1$ and $p_2+t\,n_2$. Radius $r=\frac{\lVert p_1-c\rVert+\lVert p_2-c\rVert}{2}$ | All three points within $\varepsilon$ of the sphere, normals within $\alpha$ |
| Cylinder | 2 points with normals (+1 for verification) | Axis direction $a=n_1\times n_2$. Project the lines $p_1+t\,n_1$ and $p_2+t\,n_2$ along the axis onto the plane $a\cdot x=0$; their intersection is the centre $c$. Radius = distance between $c$ and $p_1$ in that plane | Thresholds $\varepsilon,\alpha$ on the samples |
| Cone | 3 points with normals (two would suffice; the authors use three to keep the construction simple) | Apex $c$ is the intersection of the three tangent planes given by the point/normal pairs. Axis $a$ is the normal of the plane through $\{c+\frac{p_1-c}{\lVert p_1-c\rVert},\dots,c+\frac{p_3-c}{\lVert p_3-c\rVert}\}$. Opening angle $\omega=\frac{\sum_i\arccos((p_i-c)\cdot a)}{3}$ | Verified as above |
| Torus | 4 points with normals (one more than needed) | The axis is one of the (up to two) lines intersecting the four point-normal lines $p_i+\lambda n_i$ [MLM01]. A full torus is estimated for both choices, and the one with the smaller error on the four points is kept. Minor radius: points collected in a plane rotated around the axis, then a circle computed through three points in that plane. Major radius = distance from circle centre to axis | Not separately described |

Notes on the cone formula: as printed, $(p_i-c)$ is not normalized inside $\arccos$. The normalized vectors appear in the axis step, so normalization is presumably intended. $\omega$ as defined is the angle between the generator and the axis, i.e. the half-angle. Both are reviewer readings.

### 3.8 Refitting (Sec. 4.6, p. 8)

A selected shape is refitted by least squares, as standard in RANSAC methods. The refit optimizes the geometric error, following [Sha98]. Refitting and extraction use all compatible points within $3\varepsilon$ of the shape, which removes clutter [GBS03]. The paper gives no per-shape least-squares formulation.

## 4. Inputs and outputs

**Inputs**
- Unorganized points with normals. Normals are computed per point following [HDD*92] (Sec. 4.1, p. 4). In the noise experiment they come from a local least-squares plane, with a neighbourhood radius that grows with the noise ratio (Sec. 5.1, p. 9).
- A mesh can be used through its triangle barycenters (Fig. 3, p. 8; fandisk).

**Parameters**

| Symbol | Meaning | Values used | Locator |
|---|---|---|---|
| $\varepsilon$ | max point-to-shape distance (score); refit/extraction band $3\varepsilon$ | 0.001–0.01, given as a ratio of the maximum bounding-box width | Table 1, p. 8; Sec. 4.6 |
| $\alpha$ | max normal deviation | 10°–35° | Table 1, p. 8 |
| $\tau$ | minimal shape size (points), sets the stopping criterion | 50–4000 | Table 1, p. 8 |
| $p_t$ | probability threshold for extraction and termination | 99% | Sec. 4.3.2, p. 6 |
| $x$ | level-weighting mix | 0.9 | Eq. (7), p. 6 |
| $\beta$ | bitmap pixel size, about the sampling resolution | not given numerically | Sec. 4.4.1, p. 7 |
| $d$ | octree depth | not stated (the worked example implies 11, reviewer derivation) | Sec. 4.3.1 |
| $t$ | candidates added per iteration | not stated | Sec. 4.3.2 |
| $r$, $\lvert\mathcal{S}_i\rvert$ | number and size of random subsets | not stated | Sec. 4.5.1 |

**Outputs**: the shapes $\Psi$ (type and parameters), their disjoint point sets $\mathcal{P}_\psi$, and the remaining points $\mathcal{R}$ (Sec. 3, p. 4). The connected-component bitmaps also give a rough reconstruction of the object (Fig. 7d, p. 11).

## 5. Algorithm steps

The pseudocode below restates Algorithm 1 (p. 4) and Secs. 4.3–4.6 in the reviewer's words:

```
input: points P with normals; eps, alpha, tau, p_t
Psi <- {} ; C <- {}
build octree(s): one per random subset S_1..S_r          # Sec. 4.5.2
repeat
    # candidate generation (Sec. 4.3.1, 4.1)
    for t new draws:
        p1 <- uniform random point of P
        level l <- sample from level distribution P_l       # Eq. (7)
        cell  <- octree cell on level l containing p1
        draw remaining samples from cell
        for each shape type: build candidate from samples (Table in 3.7)
            verify candidate on the extra sample(s) with eps, alpha; discard if it fails
            score it on S_1 only -> confidence interval      # Eq. (8),(9)
        add verified candidates to C
    # best-candidate selection (Sec. 4.4, 4.5.1)
    m <- candidate with highest expected score
    while interval(m) overlaps interval(c) for some c in C:
        score m and c on the next subset; recompute largest connected component
        in bitmap (pixel size x*beta); update intervals
    # acceptance (Sec. 4.3.2)
    if P(|m|, |C|) > p_t:                                  # probability of having overlooked
        refit m by least squares on points within 3*eps    # Sec. 4.6
        P <- P \ P_m ; Psi <- Psi ∪ {m}
        C <- C \ C_m      # drop candidates generated from removed points
    update level weights P_l every so many candidates      # Eq. (7)
until P(tau, |C|) > p_t                                    # a shape of size tau would have been found
return Psi, remaining points R
```

Details from the paper:
- Acceptance compares $P(|\psi_m|,s)$, the probability of having found another shape of the same size as $\psi_m$, against $p_t=0.99$. If it is higher, the chance of an overlooked better candidate is low and $\psi_m$ is extracted (Sec. 4.3.2, p. 6). This lets an early lucky large candidate be extracted before a precomputed count is reached (p. 6).
- The stopping test is $P(\tau,s)>p_t$ (Sec. 4.3.2, p. 6).
- When a shape is accepted, candidates generated from its points are deleted (Sec. 3, p. 4).

## 6. Computational complexity

- RANSAC cost is $O(TC)=O(C/P(n))$ (Sec. 4.2.1, p. 5). Localized sampling raises $P(n)$ from about $(n/N)^k$ to $n/(N d 2^{k-1})$ (Eqs. 1, 6). Random subsets with confidence intervals and per-subset octrees reduce the score cost $C$: only points in cells within $\varepsilon$ of the shape are visited (Secs. 4.5.1–4.5.2, p. 7).
- The paper gives no closed-form complexity for the whole algorithm. The abstract claims good scaling with input size and with the number and size of shapes (Abstract, p. 1).
- Ablation (Fig. 4, p. 8; oil pump): total runtime was 272.5 s without subset evaluation, 199.1 s without localized sampling, and 12.3 s with both optimizations. Localized sampling helps mostly for small shapes found late. Subset evaluation helps mostly early, when both the cloud and the shapes are large. The gain from subsets grows with model size (p. 8).
- Hardware is not stated anywhere in the paper.

## 7. Accuracy and robustness (as reported)

**Sphere octant with noise and outliers (Sec. 5.1, p. 9; Table 2, p. 10).** Gaussian noise $\sigma$ and outlier percentage $o$ were varied. Outliers are uniform over the bounding box. No shape type was deactivated, but tori with major radius smaller than minor radius were disallowed, because such tori form a superset of spheres. Errors are in percent of the sphere diameter: $\mu_r$ and $\mu_c$ are mean radius and centre deviation, and $\sigma_r$ and $\sigma_c$ are their standard deviations.

| $\sigma$ | $o$ | before refit $\mu_r$ | $\mu_c$ | $\sigma_r$ | $\sigma_c$ | after refit $\mu_r$ | $\mu_c$ | $\sigma_r$ | $\sigma_c$ |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.02 | 0.02 | 0.02 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | 25 | 1.73 | 2.24 | 1.16 | 0.95 | 0.07 | 0.07 | 0.004 | 0.004 |
| 2 | 25 | 1.79 | 2.60 | 1.43 | 1.47 | 0.31 | 0.31 | 0.021 | 0.023 |
| 5 | 50 | 2.25 | 3.96 | 1.65 | 2.19 | 0.35 | 0.26 | 0.054 | 0.025 |
| 10 | 50 | 8.11 | 11.87 | 4.15 | 4.44 | 4.32 | 7.20 | 0.53 | 0.91 |
| 10 | 80 | 7.17 | 10.58 | 5.18 | 4.68 | 5.12 | 5.99 | 1.65 | 1.96 |

- Above 20% noise, detection becomes unstable and sometimes returns the wrong shape type. Up to 95% outliers are tolerated at 2% noise (p. 9). Fig. 5 (p. 9) shows a successful case with 10% noise and 80% outliers.
- Oil pump with Gaussian noise $\sigma$ = 1% of the bounding-box diagonal (Fig. 8b–c, p. 11): small or narrow shapes such as screw heads are no longer reliably segmented. Two reasons are given. They lack support, and their estimated normals become unreliable, because the larger neighbourhood needed to smooth the noise pulls in points of adjoining shapes. Large shapes are unaffected. Adding 10% uniform outliers on top (Fig. 8d) gives a result equivalent to no outliers (p. 9).
- Church (real scan with heavy noise): the planes of the two spire roofs are detected despite outliers and noise artifacts (Fig. 6, p. 9).
- Refitting reduces the mean radius error by a factor of about 6–25 for $\sigma\le5$, and by about 2 at $\sigma=10$ (reviewer computation from Table 2).

## 8. Experimental methodology and results

**Timing and statistics (Table 1, p. 8).** $\varepsilon$ is a ratio of the maximum bounding-box width. Results are averaged over 5 runs and rounded.

| Model | $\lvert\mathcal{P}\rvert$ | $\varepsilon$ | $\alpha$ (°) | $\tau$ | $\lvert\Psi\rvert$ | $\lvert\mathcal{R}\rvert$ | sec |
|---|---|---|---|---|---|---|---|
| fandisk | 12k | 0.01 | 10 | 50 | 24 | 38 | 0.57 |
| rocker arm | 40k | 0.003 | 20 | 50 | 73 | 1k | 6.5 |
| carter | 546k | 0.001 | 20 | 200 | 138 | 47k | 29.1 |
| rolling stage | 606k | 0.003 | 20 | 300 | 61 | 16k | 15.1 |
| oil pump | 542k | 0.0015 | 30 | 100 | 202 | 15k | 30.9 |
| master cyl. | 418k | 0.003 | 35 | 300 | 37 | 7k | 12.1 |
| house | 379k | 0.002 | 20 | 100 | 130 | 19k | 10.7 |
| church | 1,802k | 0.002 | 20 | 1000 | 160 | 690k | 40.7 |
| choir screen | 1,922k | 0.002 | 20 | 4,000 | 81 | 543k | 20.8 |
| choir screen | 1,922k | 0.002 | 20 | 500 | 372 | 236k | 61.5 |

The table header labels $\alpha$ without a unit. Degrees are implied by Sec. 4.1, which measures the normal deviation threshold in degrees (p. 4).

**Qualitative results.**
- Choir screen (Fig. 1, p. 2; p. 8): 372 shapes give a coarse approximation. The data are registered laser scans with noise and registration errors. Planes and pillars are well detected, and small casks held by two figures are found despite their small size.
- Fandisk (Fig. 3, p. 8): run on triangle barycenters. Triangles are coloured by the shape of their barycenter and vertices are projected onto the shapes. The boundaries are jagged because the triangulation does not contain the shape edges. The surface is fully decomposed with no remaining points, and the result is said to be practically identical to [WK05] (p. 8).
- Oil pump (Fig. 7, p. 11; about 500k points): existing basic shapes are well detected. Blending patches and small details are ignored (pp. 8–9). Colour code: planes red, cylinders green, spheres yellow, cones purple, tori grey.
- Fig. 9 (p. 11): rolling stage, house, master cylinder, rocker arm, church, carter.

**Comparison on range images (Sec. 5.2, pp. 9–10; Table 3, p. 10).** The test set is the SegComp benchmark [PBJB98], 40 test range images, run without adaptation. Values are the average percentage of correctly detected regions. The threshold is the required overlap ratio between ground-truth and machine regions.

| Overlap threshold | [BJ88] | [JB97] | this paper |
|---|---|---|---|
| 0.7 | 16.65% | 66.93% | 71.06% |
| 0.8 | 16.12% | 66.50% | 68.04% |
| 0.9 | 16.14% | 62.42% | 62.35% |

The paper claims similar or slightly higher rates than [JB97] and a clear improvement over [BJ88] (p. 10). At threshold 0.9 its own figure is in fact marginally below [JB97].

## 9. Limitations

### 9.1 Stated by the authors

- It does not find a shape proxy for every part of the surface. The authors argue this is not needed in many applications (Sec. 6, p. 10). Blending patches and small-scale details stay unassigned (pp. 8–9).
- It is not a full reverse-engineering pipeline (Sec. 2, p. 3).
- Under heavy noise, small or narrow shapes are lost because of low support and unreliable normals. Above 20% noise, detection becomes unstable and can return the wrong shape type (Sec. 5.1, p. 9).
- The good-cell assumption behind Eq. (6) is not guaranteed in general (Sec. 4.3.1, p. 6).
- Comparison with other methods is hard: few public implementations exist, and SegComp covers only part of what the method does (Sec. 5.2, p. 9).
- Future work: a MLESAC-type scoring function (Sec. 2.1, p. 4), more shape types, and a more sophisticated model-selection stage, possibly MDL-based (Sec. 6, p. 10).

### 9.2 Observed by the reviewer (interpretation)

- **Greedy, independent extraction.** Each shape is extracted alone, and no relations (parallelism, coaxiality, equal radii) are imposed. That is the gap GlobFit (P08) addresses on top of this method.
- **No model selection beyond score.** Candidates of all types compete only by inlier count. A torus or cone can therefore take over points of a plane, sphere or cylinder that are equally well explained. The authors had to forbid tori with major radius < minor radius in the sphere test (p. 9) to avoid exactly this.
- **Degenerate minimal sets are not discussed.** These include parallel normals for the sphere and cylinder ($n_1\times n_2=0$), near-parallel tangent planes for the cone apex, and near-cylindrical cones with the apex far away.
- **Global $\varepsilon$ and $\alpha$.** One band per run. Table 1 shows they are tuned per model.
- **No boundary or topology output.** Shapes are unbounded primitives with point sets and bitmaps. Trimming, intersection and B-Rep assembly are outside the scope.
- **Internal inconsistencies.** The remaining point count is printed as 341,547 in the text and 341,587 in the Fig. 2 caption; the printed candidate counts match 341,587. The oil pump is 12.3 s in Fig. 4 but 30.9 s in Table 1, although Fig. 4 says it used the Table 1 parameters; the Fig. 4 axis only reaches about 105 shapes, versus 202 in Table 1. The normalizer in Eq. (7) lacks a subscript.

## 10. Relevance to ReShape (reviewer interpretation)

- **Mesh input.** Fig. 3 shows that running on triangle barycenters with face normals works on a CAD-like mesh. For STL input this is the natural sampling: barycenters or vertices, with face or area-weighted vertex normals. The bitmap connectivity test could be replaced by mesh face adjacency, which ReShape already has.
- **Design-intent mode.** The method yields primitive types and parameters for planes, spheres, cylinders, cones and tori, the analytic surface types that map directly to B-Rep elementary surfaces. Its output is a good candidate generator for a later constraint/regularization stage (P08). Refitting within $3\varepsilon$ gives parameters accurate to a few hundredths of a percent of size at low noise (Table 2).
- **As-is (FEA-deformed) mode.** Deformed surfaces are no longer exactly analytic. A fixed $\varepsilon$-band will either fragment a deformed cylinder into several shapes or leave points in $\mathcal{R}$. This behaviour can itself be useful: the remaining set $\mathcal{R}$ and the per-shape residual distribution point to regions that need freeform (B-spline) fitting. Choosing $\varepsilon$ relative to the expected deformation is a key design decision.
- **Primitive coverage.** All five shape types correspond to OCCT elementary surfaces, which is not true of fillet or blend surfaces. Blends stay in $\mathcal{R}$ (pp. 8–9) and need another method.
- **Performance budget.** The probabilistic stopping rule and the lazy scoring are directly reusable ideas, even if the octree is replaced by a different spatial index.

## 11. Implementation feasibility with the ReShape stack (reviewer interpretation)

**NumPy / SciPy**
- Every minimal-set construction in Sec. 3.7 is closed-form linear algebra: cross products, line-line closest points, a 3×3 linear solve for the cone apex, plane normals. Only the torus axis (lines meeting four given lines, up to two solutions [MLM01]) needs a small custom solver.
- Vectorized point-to-shape distance and normal-deviation tests are cheap. The capability report measured a closed-form cylinder distance in NumPy at about 22 ns per point.
- `scipy.spatial.cKDTree` (available) can provide local neighbourhoods for localized sampling, as an alternative to an octree. A real octree with per-level cell sampling and level weighting (Eq. 7) is custom code.
- Connected components of the bitmap: `scipy.sparse.csgraph.connected_components` (available) on a pixel-adjacency graph. `scipy.ndimage.label` is standard SciPy but is not in the probe list, so it should be verified.
- Refit: `scipy.optimize.least_squares` (available) with geometric residuals per shape type.
- The hypergeometric intervals of Eqs. (8)–(9) are closed-form and need no library.

**trimesh**
- `trimesh.Trimesh`, face normals, barycenters and `trimesh.sample.sample_surface` (available) give the point and normal input. `trimesh.graph.face_adjacency` and `connected_components` (available) allow connectivity on the mesh instead of a bitmap.
- The probe found that `trimesh.proximity.closest_point` fails because `rtree` is missing, so it should not be relied on.

**OpenCascade (pythonocc-core 8.0.1.2)**
- Detected shapes map to `gp_Pln`, `gp_Sphere`, `gp_Cylinder`, `gp_Cone` and `gp_Torus`, and to `Geom_Plane`, `Geom_SphericalSurface`, `Geom_CylindricalSurface`, `Geom_ConicalSurface` and `Geom_ToroidalSurface`. All are available per the capability report.
- OCCT point projection (`GeomAPI_ProjectPointOnSurf`, about 183 µs per point in the probe) is far too slow for scoring millions of candidate-point pairs. Scoring must use closed-form NumPy distances. OCCT is only for the final B-Rep.

**Custom development**
- The RANSAC driver: candidate pool, probabilistic acceptance and stopping (Eqs. 2–6), lazy subset scoring with interval comparison, level weighting, and candidate invalidation when points are removed.
- The per-shape parameter-domain bitmaps, including the [SC97] hemisphere map and the two cone parametrizations, if bitmaps rather than mesh adjacency are used.
- Degeneracy guards that the paper does not specify.

## 12. Key cited references worth following

Entries are given exactly as printed in the reference list (pp. 10–12):

- [FB81] FISCHLER M. A., BOLLES R. C.: Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography. *Commun. ACM 24*, 6 (1981), 381–395. — The original RANSAC paradigm.
- [MLM01] MARSHALL D., LUKACS G., MARTIN R.: Robust segmentation of primitives from range data in the presence of geometric degeneracy. *IEEE Trans. Pattern Anal. Mach. Intell. 23*, 3 (2001), 304–314. — Source of the torus axis construction and of degeneracy-aware fitting functions.
- [Sha98] SHAKARJI C. M.: Least-squares fitting algorithms of the NIST algorithm testing system. *J. Res. Nat. Inst. Stand. Techn. 103*, 6 (1998), 633–641. — The geometric least-squares refit used in Sec. 4.6; key for parameter accuracy.
- [MTN*02] MYATT D., TORR P., NASUTO S., BISHOP J., CRADDOCK R.: Napsac: High noise, high dimensional robust estimation - it's in the bag. In *BMVC* (2002), p. Computer Vision Tools. — Origin of locality-based sampling.
- [MC02] MATAS J., CHUM O.: Randomized RANSAC with t(d, d) test. In *Proceedings of the British Machine Vision Conference 2002 (BMVC)* (2002). — Justifies early verification with one extra sample.
- [GBS03] GOTARDO P. F. U., BELLON O. R. P., SILVA L.: Range image segmentation by surface extraction using an improved robust estimator. *cvpr 02* (2003), 33. — Score function and the $3\varepsilon$ extraction band.
- [BMV01] BENKO P., MARTIN R. R., VÁRADY T.: Algorithms for reverse engineering boundary representation models. *Computer-Aided Design 33*, 11 (2001), 839–851. — B-Rep reconstruction pipeline from point clouds; directly relevant to ReShape's later stages.
- [WK05] WU J., KOBBELT L.: Structure recovery via hybrid variational surface approximation. In *Computer Graphics Forum* (2005), vol. 24, pp. 277–284. — Variational mesh-based alternative, said to give practically identical results on fandisk.
- [GG04] GELFAND N., GUIBAS L. J.: Shape segmentation using local slippage analysis. In *SGP '04: Proceedings of the 2004 Eurographics/ACM SIGGRAPH symposium on Geometry processing* (New York, NY, USA, 2004), ACM Press, pp. 214–223. — Slippable-shape segmentation (a superset of these shape types); bottom-up alternative.
- [SC97] SHIRLEY P., CHIU K.: A low distortion map between disk and square. *J. Graph. Tools 2*, 3 (1997), 45–52. — Hemisphere bitmap parametrization.
- [TZ00] TORR P., ZISSERMAN A.: MLESAC: A new robust estimator with application to estimating image geometry. *Computer Vision and Image Understanding 78* (2000), 138–156. — Scoring alternative named as future work.
- [PBJB98] POWELL M. W., BOWYER K. W., JIANG X., BUNKE H.: Comparing curved-surface range image segmenters. In *ICCV '98: Proceedings of the Sixth International Conference on Computer Vision* (Washington, DC, USA, 1998), IEEE Computer Society, p. 286. — The benchmark used in Table 3.

## 13. Open questions and items needing verification

1. Not stated: the octree depth $d$, the minimum cell size, the batch size $t$, the number and size of random subsets $r$ and $|\mathcal{S}_i|$, and how often the level weights are updated. The worked example implies $k=3$ and $d=11$ (reviewer derivation, Sec. 3.3).
2. Which probability is used in Algorithm 1's $P(|m|,|\mathcal{C}|)$: Eq. (1) or the localized Eq. (6) inside Eq. (2)? The torus needs four samples, while the example implies $k=3$. How is $k$ handled when all shape types share one minimal set?
3. Eq. (7): typo in the normalizer ($\sigma$ versus $\sigma_i$).
4. Eq. (8): the negative-argument hypergeometric form is not derived in the paper. The reviewer's expanded form (Sec. 3.6) reproduces Eq. (9) numerically, but its statistical justification should be confirmed from a statistics source before relying on the interval width.
5. Cone opening angle: normalization of $(p_i-c)$, and whether $\omega$ is the half-angle.
6. The per-shape least-squares refit (parametrization, initialization) is not given. [Sha98] must be consulted.
7. Inconsistencies: 341,547 vs 341,587 (p. 6 vs p. 5); oil pump 12.3 s (Fig. 4) vs 30.9 s (Table 1). No hardware is reported.
8. How normals were computed for the real scans in Table 1 is not described (only for the noise experiment).
9. Behaviour under the smooth, non-analytic deformation typical of FEA results is not studied. It needs testing in ReShape.
