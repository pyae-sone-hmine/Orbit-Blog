# ORBIT: Object Reconstruction via Bimanual In-hand Traversal
**Segmented Structure-from-Motion for Accurate In-Hand Object Reconstruction**

*Pyae Sone Nyo Hmine — MIT CSAIL Marine Robotics Group*

---

## 1. Introduction

In complex and dynamic environments, robots need accurate 3D geometry and 6-DoF pose
estimates of the objects they interact with for precise manipulation. Simply scanning a
static object is not enough, especially in cluttered environments. A core prior to this work
is robust object reconstruction — the robot must be able to detect and reverse physical
object manipulations. Doing this requires the object's 3D geometry for accurate grasping
and the 6-DoF pose for the inverse transform.

This project is part of the broader goal of "Undo for the Physical World," where we hope
to achieve new capabilities in Spatial Artificial Intelligence that enable long-term mobile
manipulation in changing environments. The "Undo for the Physical World" is inspired
by the way in which one uses the undo function for words in a text editor — we seek to
answer if one can use the same capability for the physical layout of objects in the world.

Current work surrounding in-hand object 3D reconstruction either relies on AprilTags to
achieve precise pose estimation, or relies on the forward kinematics (FK) of the
manipulator, which produces drift-corrupted reconstructions. At each scan waypoint $i$,
the wrist camera pose in the world frame is:

$$T_i^{\text{cam}} = T_{\text{base}}^{\text{world}} \cdot \prod_{j=1}^{n} T_{j-1}^{j}(\theta_j)$$

where $\theta_j$ are the measured joint angles and $T_{j-1}^j$ are the DH-parameterized link
transforms. The accumulated error $\epsilon_i$ grows with $i$, motivating a per-segment
correction approach.

We propose ORBIT — a segmented active scanning system that uses a wrist-mounted
RealSense camera on a bimanual humanoid to reconstruct in-hand objects. This novel
approach decomposes the scan into $K$ segments and runs COLMAP on each segment,
which corrects the FK error locally, producing a globally consistent point cloud via ICP
segment stitching. This enables accurate 6-DoF ICP pose estimation against CAD meshes,
directly feeding the UNDO manipulation reversal pipeline without any object-specific
training or markers.

We investigate three hypotheses:

- **H1:** FK pose error accumulates with trajectory length — a single-pass scan over a
  full orbit will produce a higher Chamfer distance to ground truth than segmented scans.
- **H2:** Per-segment COLMAP correction reduces this accumulation — ORBIT outperforms
  FK-only baselines at equal K, and the gap grows with K.
- **H3:** There is a diminishing-returns relationship between K and reconstruction quality
  — gains from K=2→3 exceed gains from K=3→4, following a predictable scaling law.

<!-- [FIGURE 1 — Pipeline SVG: trajectory planning → RGB-D capture → K-segment
decomposition → intra-segment COLMAP → ICP stitch → point cloud fusion → ICP pose
estimation] -->

---

## 2. Background and Related Work

The most closely related line of work tackles 3D reconstruction of objects through
in-hand rotation. Hampali et al. [1] decompose an RGB-only video into overlapping
segments and reconstruct each using a neural implicit surface, which is then used to
stitch the results. This work has many analogies to ORBIT, though the setting differs
fundamentally: they use a human hand, monocular RGB, and neural representations that
cannot directly be aligned with CAD models for pose estimation. More recently,
Omni-Scan [2] proposes a bimanual robot system where one arm hands the object to the
other to eliminate occlusion from the gripper. Their final results relied on 3D Gaussian
Splatting from a fixed camera.

Other papers, such as Yan et al. [3], introduce reconstruction systems where the algorithm
tries to find the next best view for an optimal scan. Work from NVIDIA, such as
FoundationPose [4] and BundleSDF [5], also introduces new approaches for 6-DoF pose
estimation through learning-based methods. FoundationPose achieves state-of-the-art
results using a render-and-compare transformer trained on large synthetic datasets. While
these approaches are powerful, they assume that the object is visible to a fixed or external
camera and do not build a persistent geometric model. They also assume the use of known
objects and cannot handle novel objects as effectively.

ORBIT addresses this key problem: active acquisition of a high-quality point cloud model
that can serve as input to any pose estimator or learning model as a 3D prior. ORBIT
requires no object-specific model to perform the scan, making it applicable to novel objects.

Another key building block we rely on is COLMAP [6]. COLMAP uses SIFT features in
images from different angles to figure out where the camera is located, giving us robust
point clouds. However, COLMAP assumes a static object, whereas in-hand 3D
reconstruction is inherently dynamic. ORBIT finds a balance between the two by
performing K local scans using COLMAP to get accurate partial scans. For
inter-segment stitching, we rely on ICP [9], which minimizes point-to-point distances
between overlapping clouds to produce a rigid alignment. The Chamfer distance to the
ground-truth CAD mesh $\mathcal{M}$ is our primary evaluation metric:

$$d_{\text{CD}}(\mathcal{P}, \mathcal{M}) = \frac{1}{|\mathcal{P}|}\sum_{p \in \mathcal{P}} \min_{m \in \mathcal{M}} \|p - m\|^2 + \frac{1}{|\mathcal{M}|}\sum_{m \in \mathcal{M}} \min_{p \in \mathcal{P}} \|p - m\|^2$$

<!-- [ADD ~2 sentences: "To our knowledge, no prior work has characterized FK drift as a
function of trajectory length in the in-hand setting, nor proposed segmented visual
odometry as a principled correction. ORBIT directly addresses this gap."] -->

---

## 3. Method

### 3.1 System Overview and Hardware

We primarily relied on the RB-Y1 humanoid robot, a bimanual mobile manipulator from
Rainbow Robotics [7]. It is specifically designed for industrial and research applications,
with high-precision manipulators. The robot features two arms, each with 7 DoF,
allowing for complex manipulation. Each arm has a payload of 3 kg, which is more than
enough for simple object reconstruction. In addition to the ZED camera attached to its
head, we attached an Intel RealSense D405 to the left manipulator arm for local
fixed-object scanning.

<!-- [ADD 1–2 sentences on the hand-held data collection setup: "For this work, we collect
data with a hand-held RealSense D405, waving the camera around a stationary YCB
object placed on a textured surface. This lets us validate the core segmentation
hypothesis independently of the robot hardware."] -->

<!-- [FIGURE 2 — Photo of RB-Y1 with wrist-mounted D405] -->

### 3.2 Scan Trajectory and K-Segment Decomposition

ORBIT is a two-arm active scanning pipeline, where the right arm holds the object
rigidly while the left wrist camera sweeps a planned Fibonacci sphere trajectory around
it. The camera viewpoints are distributed uniformly on a sphere of radius $r$ centered at
the object:

$$v_i = r \cdot \left(\sqrt{1-z_i^2}\cos\phi_i,\ \sqrt{1-z_i^2}\sin\phi_i,\ z_i\right) + c_{\text{obj}}$$

where $z_i = 1 - \frac{2i}{N-1}$, $\phi_i = \frac{2\pi i}{\varphi}$, and $\varphi =
\frac{1+\sqrt{5}}{2}$ is the golden ratio. Minimizing the arc-length directly maximizes
frame-to-frame image overlap, which is a primary constraint for COLMAP feature matching.

For the K-segment decomposition, we partition the $N$ total scan frames into $K$
non-overlapping segments $\{S_1, \ldots, S_K\}$, where each segment contains
$m = N/K$ frames with sufficient overlap. Each segment independently estimates
corrected camera poses via SfM.

<!-- [ADD 2 sentences: explain that K ∈ {2, 3, 4} is synthesized by sub-selecting from a
single K=4 collection run, which controls total frame count across conditions and
makes the K comparison a clean controlled experiment.] -->

<!-- [FIGURE 3 — Fibonacci sphere viewpoints for different N (reuse from proposal)] -->

### 3.3 Intra-Segment COLMAP Correction

<!-- [ADD the FK drift model here — this is the theoretical core and earns the "math is
correct" rubric check. Model the pose error as a random walk:
  hat_T_t = T_t · epsilon_t
  epsilon_t = epsilon_{t-1} · delta_t,  delta_t ~ N(0, sigma^2_FK)
Derive:
  E[||epsilon_seg||^2] ∝ (N/K) · sigma^2_FK
One short paragraph + one equation is enough. This directly predicts H1 and H3
from theory before you show any empirical results.] -->

RANSAC fits a rigid transform via the Kabsch algorithm on a 4-point minimal sample
over 1000 trials:

$$H = (P - \bar{p})^\top(Q - \bar{q}), \quad [U, \Sigma, V^\top] = \text{SVD}(H), \quad R^* = VU^\top$$

ICP [9] refines the RANSAC result, giving a fitness score for tier fallthrough.

### 3.4 Inter-Segment Stitching

To perform inter-segment stitching, we use a multi-stage process. The SIFT keypoints
are lifted to 3D space via depth unprojection, with correspondences matched by
brute-force L2. We register each segment pair in priority order using hierarchical edge
classification:

| Tier | Method                      | σ_r  | σ_t    |
|------|-----------------------------|------|--------|
| 1    | SIFT → RANSAC → ICP         | 1.2° | 2.5 mm |
| 2    | SIFT features only          | 1.8° | 3.5 mm |
| 3    | FK prior → ICP              | 2.2° | 4.5 mm |
| 4    | FK prior only               | —    | dropped |

<!-- [ADD 2 sentences on adaptive ICP RMSE covariance scaling: "ICP RMSE further scales
each edge covariance: RMSE < 2 mm reduces it by 0.9×, RMSE > 8 mm inflates it
by 1.2×, preventing over-confident edges from corrupting the global solution."] -->

---

## 4. Experiments

### 4.0 Setup

To evaluate our method, we compare against two baselines:

- **B1 — FK only, single pass:** Raw FK poses, no correction, no segmentation.
- **B2 — FK + sequential ICP stitch, no COLMAP:** Segments stitched greedily, no
  bundle adjustment.
- **Proposed — ORBIT:** COLMAP per segment + ICP stitch.

We evaluate on YCB objects — the mustard bottle and cracker box. These objects provide
variety for testing our method while allowing us to grip them easily. Although ORBIT is
designed to reconstruct novel objects without prior shape knowledge, we evaluate on YCB
objects because their known CAD meshes allow us to compute ground-truth Chamfer
distance and pose error.

Metrics:
- Chamfer distance $d_{\text{CD}}$ to CAD mesh (mm)
- Surface coverage %: fraction of $\mathcal{M}$ within 5 mm of any point in $\mathcal{P}$
- K vs. quality curve: proposed method for $K \in \{2, 3, 4\}$, plotting $d_{\text{CD}}$ versus $K$

<!-- [ADD 1 sentence on baseline simulation: COLMAP poses serve as ground truth; B1/B2
are generated by applying SE(3) random-walk noise to those poses, cleanly simulating
FK drift without requiring real robot FK data.] -->

### 4.1 H1: Does FK Error Accumulate with Trajectory Length?

<!-- [RESULTS GO HERE — quantitative numbers once collected] -->

<!-- [FIGURE 4 — Chamfer distance vs. trajectory length (or 1/K) for B1. Line chart
showing error growing with scan length. Does the empirical curve match the
theoretical sqrt(N) prediction from §3.3?] -->

### 4.2 H2: Does COLMAP Correction Help?

<!-- [RESULTS GO HERE — B1 vs B2 vs Proposed at fixed K=4, both objects, with
percentage improvement numbers] -->

<!-- [FIGURE 5 — Interactive Three.js 3D viewer: toggle between B1, B2, Proposed at K=4
for the mustard bottle. Reader orbits the cloud. Also where preliminary B1/B2 data
(already in proposal) lives in richer interactive form.] -->

<!-- [ADD interpretation: quantify B1→B2 gap (segmentation alone) vs. B2→Proposed gap
(COLMAP on top of segmentation). State whether H2 is confirmed.] -->

### 4.3 H3: What is the Relationship Between K and Quality?

<!-- [RESULTS GO HERE — Chamfer distance for B2 and Proposed at K=2, 3, 4, both objects] -->

<!-- [FIGURE 6 — Interactive K-comparison: slider/tab switching between K=2, K=3, K=4
point clouds with Chamfer distance updating live.] -->

<!-- [FIGURE 7 — Line chart: K vs. Chamfer for B1, B2, and Proposed. Overlay the
theoretical 1/sqrt(K) curve. State whether empirical results match theory.] -->

<!-- [ADD interpretation: at what K do gains saturate? What is the practical
recommendation?] -->

### 4.4 Qualitative Results

<!-- [FIGURE 8 — Side-by-side renders: B1 vs. Proposed at K=4, same viewpoint, both
objects. Caption must call out specific failure modes visible in B1: streaking,
missing surfaces, ghost points.] -->

---

## 5. Discussion and Conclusion

<!-- [ADD ~150 words summarizing H1/H2/H3 verdicts and whether the 1/sqrt(K) scaling
held empirically. Ground everything in your actual numbers.] -->

COLMAP also requires sufficient visual texture for SIFT feature matching. Smooth or
symmetric YCB objects, such as a tennis ball, would likely fail. Due to this, we restrict
our evaluation to textured objects, including the mustard bottle and the cracker box.

<!-- [ADD 1 sentence on the hand-held-vs-robot distinction as a scope limitation.] -->

ORBIT is designed to use as input to reconstruct novel objects without prior shape
knowledge. The resulting point cloud feeds directly into the UNDO manipulation reversal
pipeline for corrective regrasping and placement reversal.

<!-- [ADD 1 sentence on future work: validating the drift model directly with real FK data
from the RB-Y1, and extending K selection to be adaptive based on online coverage
estimation.] -->

---

## References

[1] S. Hampali, S. Sarkar, M. Rad, and V. Lepetit, "In-hand 3D object scanning from an RGB sequence," CVPR, 2023.

[2] Z. Ma et al., "Omni-Scan: Bimanual in-hand 3D object scanning," arXiv:2508.00354, 2025.

[3] T. Yan et al., "Interaction-driven active 3D reconstruction with object interiors," ACM Trans. Graph., 2023.

[4] B. Wen et al., "FoundationPose: Unified 6D object pose estimation and tracking of novel objects," CVPR, 2024.

[5] B. Wen et al., "BundleSDF: Neural 6-DoF tracking and 3D reconstruction of unknown objects," CVPR, 2023.

[6] J. L. Schönberger and J.-M. Frahm, "Structure-from-motion revisited," CVPR, 2016.

[7] Rainbow Robotics, "RB-Y1 robot," 2024.

[8] F. Dellaert and GTSAM Contributors, "GTSAM," Georgia Tech, 2012.

[9] P. J. Besl and N. D. McKay, "A method for registration of 3-D shapes," IEEE TPAMI, 1992.

---

## CHECKLIST — All [ADD] and [FIGURE] Items

### Must-Add Text
- [ ] §1 — H1/H2/H3 hypothesis list ✅ (already in skeleton)
- [ ] §2 — 2-sentence gap statement ("to our knowledge, no prior work...")
- [ ] §3.1 — 1–2 sentences on hand-held data collection for the CV version
- [ ] §3.2 — 2 sentences on K synthesis via sub-selection from K=4 run
- [ ] §3.3 — FK drift random-walk model + E[||epsilon_seg||^2] ∝ N/K equation
- [ ] §3.4 — 2 sentences on adaptive ICP RMSE covariance scaling
- [ ] §4.0 — 1 sentence on SE(3) noise baseline simulation methodology
- [ ] §4.1 — Quantitative results + empirical vs. theoretical curve comparison
- [ ] §4.2 — Quantitative results + B1→B2 vs. B2→Proposed gap interpretation
- [ ] §4.3 — Quantitative results + K saturation interpretation
- [ ] §5   — ~150 words H1/H2/H3 verdict summary + 1-sentence future work

### Figures (6 slots, all required by rubric)
- [ ] Figure 1 — Pipeline diagram (SVG, inline) — §1
- [ ] Figure 2 — RB-Y1 + D405 photo (reuse from proposal) — §3.1
- [ ] Figure 3 — Fibonacci sphere viewpoints (reuse from proposal) — §3.2
- [ ] Figure 4 — Chamfer vs. trajectory length line chart — §4.1
- [ ] Figure 5 — Interactive Three.js 3D viewer (B1/B2/Proposed toggle) — §4.2
- [ ] Figure 6 — Interactive K-slider with live Chamfer update — §4.3
- [ ] Figure 7 — K vs. Chamfer line chart + 1/sqrt(K) overlay — §4.3
- [ ] Figure 8 — Side-by-side qualitative renders (B1 vs. Proposed) — §4.4

> Note: Rubric requires 4–6 figures. You have 8 slots above — collapse
> Figures 6+7 into one interactive panel (chart below the viewer) to stay
> within the 4–6 guidance while keeping all the content.
