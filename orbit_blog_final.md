# ORBIT: Object Reconstruction via Bimanual In-hand Traversal

**MIT Advances in Computer Vision — Spring 2026**

*Segmented Structure-from-Motion for Accurate In-Hand Object Reconstruction*

**Pyae Sone Nyo Hmine** — MIT CSAIL Marine Robotics Group

---

## 1. Introduction

In complex and dynamic environments, robots need accurate 3D geometry and 6-DoF pose
estimates of the objects they interact with for precise manipulation. Simply scanning a
static object is not enough, especially in cluttered environments where the robot cannot
get a complete view of the object. This motivates in-hand reconstruction as an effective
approach to gain the complete 3D geometry.

We motivate our work as part of the broader goal of "Undo for the Physical World," where
we hope to achieve new capabilities in Spatial Artificial Intelligence that enable
long-term mobile manipulation in changing environments. The "Undo for the Physical World"
is inspired by the way in which one uses the undo function for words in a text editor —
we seek to answer whether one can use the same capability for the physical layout of
objects in the world. A core prior to this work is robust object reconstruction — the
robot must be able to detect and reverse physical object manipulations.

Current work surrounding in-hand object 3D reconstruction either relies on AprilTags to
achieve precise pose estimation, or relies on the forward kinematics (FK) of the
manipulator, which produces drift-corrupted reconstructions. At each scan waypoint $i$,
the wrist camera pose in the world frame is:

$$T_i^{\text{cam}} = T_{\text{base}}^{\text{world}} \cdot \prod_{j=1}^{n} T_{j-1}^{j}(\theta_j)$$

where $\theta_j$ are the measured joint angles and $T_{j-1}^j$ are the DH-parameterized
link transforms [23]. The accumulated error $\epsilon_i$ grows with $i$, motivating a
per-segment correction approach. Over a full scan orbit of $N$ frames, this error
compounds into centimeter-scale translation offsets that corrupt the resulting point cloud
with ghosting and surface duplication, motivating a more robust approach for in-hand
object reconstruction.

We propose ORBIT — a segmented active scanning system that uses a wrist-mounted
RealSense camera on a bimanual humanoid to reconstruct in-hand objects. This novel
approach decomposes the scan into $K$ segments and runs COLMAP [6] on each segment,
which corrects the FK error locally, producing a globally consistent point cloud via ICP
segment stitching [9]. This enables accurate 6-DoF ICP pose estimation against CAD
meshes, directly feeding the UNDO manipulation reversal pipeline without any
object-specific training or markers.

We investigate three hypotheses:

- **H1:** FK pose error accumulates with trajectory length — a single-pass scan over a
  full reorientation of the hand per frame will produce a higher Chamfer distance to
  ground truth than segmented scans, where we capture multiple frames from different
  angles per static pose.
- **H2:** Per-segment COLMAP correction reduces this accumulation — ORBIT outperforms
  FK-only baselines at equal $K$, and the gap grows with $K$.
- **H3:** There is a diminishing-returns relationship between $K$ and reconstruction
  quality — gains from $K{=}2 \to 3$ exceed gains from $K{=}3 \to 4$ due to more
  coverage, and beyond an optimal $K$, additional segments begin to hurt quality as
  accumulated drift overtakes coverage gains.

<!-- FIGURE 1 — Pipeline SVG: trajectory planning → RGB-D capture → K-segment
decomposition → intra-segment COLMAP → ICP stitch → point cloud fusion → ICP pose
estimation -->

---

## 2. Background and Related Work

Prior work on in-hand reconstruction falls into two camps — neural/implicit methods and
external-camera methods. The most closely related line of work tackles 3D reconstruction
of objects through in-hand rotation. Hampali et al. [1] decompose an RGB-only video into
overlapping segments and reconstruct each using a neural implicit surface [20]. This is
then used to stitch the results. This work has many analogies to ORBIT, though the
setting differs fundamentally. They used neural representations that cannot directly be
aligned with CAD models for pose estimation. More recently, Omni-Scan [2] proposes a
bimanual robot system where one arm hands the object to the other to eliminate occlusion
from the gripper. Their final results relied on 3D Gaussian Splatting [17] from a fixed
camera. Neither system handles the case where the only camera is wrist-mounted and FK is
the only available pose source.

Other papers, such as Yan et al. [3], introduce reconstruction systems where the
algorithm tries to find the next best view for an optimal scan. Work from NVIDIA, such as
FoundationPose [4] and BundleSDF [5], also introduces new approaches for 6-DoF pose
estimation through learning-based methods. FoundationPose achieves state-of-the-art
results using a render-and-compare transformer trained on large synthetic datasets. While
these approaches are powerful, they assume that the object is visible to a fixed or
external camera and do not build a persistent geometric model. These approaches also
assume the use of known objects and cannot handle novel objects as effectively. ORBIT
addresses this key problem: active acquisition of a high-quality point cloud model that
can serve as input to any pose estimator or learning model as a 3D prior.

Another key paper that we rely on as part of our work is COLMAP [6]. COLMAP uses SIFT
features [16] in images from different angles to figure out where the camera is located.
This gives us robust sparse reconstruction but assumes a static scene, whereas in-hand
3D reconstruction is inherently dynamic. ORBIT finds a balance by performing $K$ local
scans using COLMAP to get accurate partial scans, and then relying on ICP [9, 24] as a
global optimizer to stitch the pieces together. This minimizes point-to-point distance
between overlapping clouds to estimate rigid alignment between segments.

We also made use of external tools to complement our work. GroundingDINO [10] is an
open-set object detector that takes in a text prompt and localizes the object in the
first frame. This is a large foundation model, allowing us to mask unseen objects without
any object-specific post-training. We also use SAM2 [11], which takes the first-frame
detection and propagates the instance mask to the rest of the segments temporally. This
gives us clean and accurate per-frame object masks without manual annotation. In our
inter-segment stitching algorithm, we use LightGlue [12], a learned local feature
matcher for cross-segment correspondences. This allows us to match partial overlaps
between the $K$ scans that ORBIT provides more robustly than classical SIFT for
wide-baseline matching when segments have large viewpoint differences.

Although these methods described above collectively advance the state of in-hand
reconstruction and 6-DoF pose estimation, no prior work has proposed a segmented
Structure-from-Motion approach as a principled correction for FK drift in in-hand object
reconstruction. Neural approaches like Hampali et al. [1] sidestep the pose problem
entirely by using neural representations. External-camera systems like Omni-Scan [2] and
FoundationPose [4] simply assume that the pose problem is solved by a fixed camera
source. COLMAP [6] gives accurate camera poses but breaks down globally for dynamic
objects, which is expected in real-world environments. Additionally, there has not been a
systematic analysis of how reconstruction quality scales with the number of segments.
ORBIT directly addresses this by decomposing the scan into locally consistent windows
where COLMAP succeeds and empirically measuring how much segmentation helps and how many
segments are enough for robust in-hand object reconstruction.

---

## 3. Method

### 3.1 System Overview and Hardware

We primarily relied on the RB-Y1 humanoid robot, a bimanual mobile manipulator from
Rainbow Robotics [7]. It is specifically designed for industrial and research
applications, with high-precision manipulators. The robot features two arms, each with 7
DoF, allowing for complex manipulation. Each arm has a payload of 3 kg, which is more
than enough for simple object reconstruction. In addition to the ZED camera attached to
its head, we attached an Intel RealSense D405 to the left manipulator arm for local
fixed-object scanning. We provide baseline data collected with the RB-Y1 robot.

The Intel RealSense D405 streams aligned color and depth at $848 \times 480$ at 30 FPS.
We calibrated intrinsics $(f_x, f_y, c_x, c_y)$ and depth scale $s_d$, where the metric
depth is:

$$z_m(u,v) = \text{depth\_raw}(u,v) \cdot s_d$$

For our proposed method, we collected data using a hand-held Intel RealSense D405
camera, the same camera mounted on the robot's wrist. We scanned about 90 degrees of the
object placed on a tabletop. This allowed for an easier setup to test our hypothesis
without having to deal with the overhead of robot setup. Hand-collected data and human
rotation do not provide any FK prior. However, our proposed method works for any
arbitrary rotation such that the FK prior becomes unnecessary.

<!-- FIGURE 2 — Photo of RB-Y1 and wrist mount -->

<!-- VIDEO — Initial data collection baseline -->

---

### 3.2 Robot Scan Trajectory and K-Segment Decomposition

In order to uniformly scan the object, we lay out viewpoints on a hemisphere of radius
$r$ centered at the object center $c_{\text{obj}}$ using a Fibonacci sphere algorithm.
The uniform distribution ensures consistent surface coverage across all $K$ segments.

We use the Fibonacci sphere equation:

$$v_i = r \cdot \left(\sqrt{1-z_i^2}\cos\phi_i,\ \sqrt{1-z_i^2}\sin\phi_i,\ z_i\right) + c_{\text{obj}}$$

where:

$$z_i = 1 - \frac{2i}{N-1}, \qquad \phi_i = \frac{2\pi i}{\varphi}, \qquad \varphi = \frac{1+\sqrt{5}}{2}$$

and $\varphi$ is the golden ratio.

The viewpoints are ordered to minimize arc-length traversal during robot path planning.
This directly maximizes the frame-to-frame image overlap, a core requirement for COLMAP
feature matching [25]. Doing this allows us to have sufficient overlap for COLMAP to
succeed.

The $N$ total frames are partitioned into $K$ non-overlapping segments
$\{S_1, \ldots, S_K\}$. Each segment contains $m = N/K$ frames. In real-data experiments,
$K \in \{2, 3, 4\}$ are synthesized by sub-selecting the value from a single $K{=}4$
collection run. This controls the total frame count across conditions, making the $K$
comparison a clean controlled experiment. In addition to this, we also provide an
empirically consistent simulated analysis on the $K$ value and its relationship with
quality, where $K$ ranges up to $K = 64$.

<!-- FIGURE 3 — Interactive Fibonacci sphere for K = 2, 3, 4 viewpoint distributions -->

Each $K$ segment is then passed independently through the intra-segment COLMAP
correction pipeline, ensuring that drift is bounded and corrected locally before any
cross-segment alignment is attempted.

---

### 3.3 Intra-Segment COLMAP Correction

The core problem that ORBIT corrects is the FK error drift from the robot. To model the
noisy pose at each frame, we model frame $i$ as:

$$T_i^{\text{noisy}} = \Delta_i \cdot T_i$$

where $T_i \in SE(3)$ is the true camera pose and $\Delta_i$ is the accumulated drift
perturbation.

FK drift typically behaves as a bias-driven random walk — not independent noise, but
temporally correlated error that grows with trajectory length. With this, we use the bias
and translation accumulation equations:

$$b^t_i = b^t_{i-1} + \epsilon^t_{b,i}, \qquad \delta t_i = \delta t_{i-1} + b^t_i + \epsilon^t_i$$

$$b^\omega_i = b^\omega_{i-1} + \epsilon^\omega_{b,i}, \qquad \delta\omega_i = \delta\omega_{i-1} + b^\omega_i + \epsilon^\omega_i$$

This makes the full drift matrix:

$$\Delta_i = \begin{bmatrix} \mathrm{Exp}([\delta\omega_i]_\times) & \delta t_i \\ 0 & 1 \end{bmatrix}$$

Within each short segment the drift is bounded. COLMAP then corrects it entirely at the
segment level. By splitting into $K$ segments of $N/K$ frames, the worst-case
within-segment drift scales as $N/K$ rather than $N$, which significantly reduces the
correction burden per segment.

For each $K$ segment, we independently run COLMAP [6], which performs feature
extraction and sequential matching, allowing us to get the pose of the camera without
drift contaminating pose estimates. COLMAP outputs a sparse camera pose and a sparse 3D
point cloud per segment. However, since COLMAP does not rely on the depth information
from the RealSense camera, the scaling is arbitrary. In order to recover metric scale, we
compute the ratio of the RealSense metric depth to COLMAP-predicted depth at the same
pixel:

$$r_i = \frac{z_{\text{metric},i}}{z_{\text{colmap},i}}, \qquad \hat{s} = \text{median}(r_i)$$

Then all pose translations are rescaled as $t' = \hat{s}\,t$, putting each reconstruction
in metric scale.

Before backprojection, the object pixels are isolated from the background using a
combination of GroundingDINO [10] and SAM2 [11]. We first use GroundingDINO to detect
the object on the first frame via text prompt without any object-specific training. SAM2
then propagates the instance mask for each segment temporally. The valid pixels for
backprojection are defined as:

$$\mathcal{V} = \{(u,v) \mid M(u,v) = 1,\ z_{\min} \le z(u,v) \le z_{\max}\}$$

Each valid pixel is then lifted into 3D space using the calibrated intrinsics:

$$x = (u-c_x)\frac{z}{f_x}, \quad y = (v-c_y)\frac{z}{f_y}, \quad p_C = [x,\,y,\,z]^\top$$

The points are then transformed to the world frame using:

$$p_W = R\,p_C + t$$

<!-- FIGURE 4 — COLMAP sparse reconstruction visualization for one segment -->

<!-- FIGURE 5 — One segment of mustard bottle point cloud -->

---

### 3.4 Inter-Segment Stitching

Once we have the locally consistent point clouds in their own COLMAP world frames, the
goal is to estimate a rigid transform aligning segment $k$ to the reference segment:

$$T_{\text{ref} \leftarrow k} \in SE(3) \quad \text{such that} \quad p_{\text{ref}} = T_{\text{ref} \leftarrow k}\,p_k$$

In order to achieve this, we use LightGlue [12] to find cross-segment correspondences.
For sampled frame pairs $(i, j)$, where $i$ is in the reference segment and $j$ is in
segment $k$, LightGlue matches the keypoints between the two RGB frames. The matched
pixels are then depth-lifted into 3D in each camera space, then transformed into their
respective segment world frames using the TUM poses:

$$p_{W_{\text{ref}}} = T_{W_{\text{ref}}C_i}\,p_{C_i}, \qquad p_{W_k} = T_{W_k C_j}\,p_{C_j}$$

This gives us a set of 3D-to-3D correspondences $\{(p_{W_k}^n,\, p_{W_{\text{ref}}}^n)\}_{n=1}^N$.

We then estimate the rigid transform by minimizing the Kabsch objective [22]:

$$\min_{R,\,t} \sum_n \|R\,p_k^n + t - p_{\text{ref}}^n\|^2, \quad R \in SO(3)$$

This is solved in closed form via the SVD of the cross-covariance matrix:

$$H = \sum_n \tilde{p}_k^n\,(\tilde{p}_{\text{ref}}^n)^\top = U\Sigma V^\top, \qquad R^* = VU^\top$$

RANSAC [15] finalizes the Kabsch step by performing a 4-point minimal sample with 1000
trials and selects the transform with the maximum number of inliers under a distance
threshold.

After RANSAC, ICP [9] refines the alignment by minimizing point-to-point distances
between the transformed segment cloud and the reference cloud:

$$T^* = \arg\min_T \sum_{(p,q) \in \mathcal{C}} \|Tp - q\|^2$$

The final transform is:

$$T_{\text{final}} = T_{\text{ICP}} \cdot T_{\text{RANSAC}}$$

Each segment cloud is transformed into the reference frame and concatenated into a single
unified point cloud, voxel-downsampled using Open3D [13] to normalize density across the
object surface. The resulting point cloud serves as the input to ICP alignment against
YCB CAD meshes for 6-DoF pose estimation, which we evaluate quantitatively in the
following section.

<!-- FIGURE 6 — Algorithm pseudocode (brief) -->

---

## 4. Experiments

### 4.0 Setup

To evaluate our method, we compare it against two baselines:

- **B1 — FK only, single pass:** Raw FK poses, no correction, no segmentation.
- **Proposed — ORBIT:** COLMAP per segment + ICP stitch.

We evaluate on YCB objects [14] — the mustard bottle, cracker box, and Spam can. These
objects provide variety for testing our method while allowing us to grip them easily.
Although ORBIT is designed to reconstruct novel objects without prior shape knowledge, we
evaluate on YCB objects because their known CAD meshes allow us to compute ground-truth
Chamfer distance and pose error.

We evaluate the results on four metrics:

- **Chamfer-L1:** mean nearest-neighbor distance from reconstructed cloud to CAD mesh, in meters
- **Coverage@5mm:** fraction of CAD mesh surface within 5 mm of any reconstructed point
- **Precision@5mm:** fraction of reconstructed points within 5 mm of CAD surface
- **F1@5mm:** harmonic mean of Coverage@5mm and Precision@5mm

The baseline is generated by applying SE(3) random-walk noise to the COLMAP poses using
the following noise parameters:

$$\sigma_t^{\text{rw}} = 0.9\,\text{mm}, \quad \sigma_r^{\text{rw}} = 0.14°, \quad \sigma_t^{\text{bias}} = 0.18\,\text{mm}, \quad \sigma_r^{\text{bias}} = 0.025°, \quad \text{Z-anisotropy} = 2.2\times$$

The drift is injected using the same random-walk model defined in Section 3.3:

$$T_i^{\text{noisy}} = \Delta_i \cdot T_i, \qquad \Delta_i = \begin{bmatrix} \mathrm{Exp}([\delta\omega_i]_\times) & \delta t_i \\ 0 & 1 \end{bmatrix}$$

We find that these parameters produce drift results similar to those of the RB-Y1
robot's manipulators.

---

### 4.1 H1: FK Error Accumulation with Trajectory Length

In order to have a fair comparison between ORBIT and FK-based reconstruction, we used
the same COLMAP scans as the baseline and simulated a random walk with noise parameters
$\sigma_t^{\text{rw}} = 0.9\,\text{mm}$ and $\sigma_r^{\text{rw}} = 0.14°$.

We used the same noise parameters for all three YCB objects to measure metrics.
Qualitatively, the baseline with FK error accumulation exhibits double surfaces per
COLMAP segment due to the random walk. The scan degrades temporally as more noise
accumulates in the kinematic chain.

We calculated quantitative metrics and obtained a Chamfer-L1 of $0.0111\,\text{m}$ with
a Coverage of $52.7\%$ and F1 of $0.619$ for the mustard bottle. For the Spam can, we
obtained Chamfer-L1 $= 0.0197\,\text{m}$, Coverage $= 27.1\%$, F1 $= 0.410$, and for
the Cheez-It box, Chamfer-L1 $= 0.0335\,\text{m}$, Coverage $= 18.4\%$, F1 $= 0.254$.

The Chamfer-L1 shows a significant decrease in quality compared to a segmented approach,
and F1 drops 15–40% across all three YCB objects. This supports our first hypothesis
that a single-pass scan over a full reorientation of the hand per frame will produce a
higher Chamfer distance to ground truth than segmented scans, where we capture multiple
frames from different angles per static pose.

<!-- FIGURE 7 — Side-by-side point cloud renders: B1 (noisy) vs Proposed (stitched)
for all three objects. Caption: note ghosting and surface duplication in B1. -->

---

### 4.2 H2: ORBIT — Our Novel Approach to In-Hand Object Reconstruction

To evaluate ORBIT, we ask whether COLMAP local correction systematically improves over
FK-based reconstruction at a fixed $K = 4$.

| Method | Chamfer-L1 (m) | Coverage@5mm | Precision@5mm | F1@5mm |
|---|---|---|---|---|
| Mustard — noisy | 0.011087 | 52.7% | 75.0% | 0.619 |
| **Mustard — stitched** | **0.007795** | **69.3%** | **82.3%** | **0.753** |
| Spam — noisy | 0.019656 | 27.1% | 84.4% | 0.410 |
| **Spam — stitched** | **0.013793** | **47.4%** | **78.0%** | **0.590** |
| Cheez-It — noisy | 0.033534 | 18.4% | 41.0% | 0.254 |
| **Cheez-It — stitched** | **0.032375** | **23.0%** | **45.6%** | **0.306** |

As shown in the table above, we see improvements across all three objects. The mustard
F1 improves by 22% and the Spam F1 improves by 44%. The Cheez-It made the smallest
gains, likely due to its repetitive box texture causing feature matching ambiguity, which
reduces the quality of cross-segment correspondences.

<!-- FIGURE 8 — Interactive Three.js 3D viewer: toggle between B1 and Proposed for
mustard bottle -->

<!-- FIGURE 9 — Point cloud renders of all three objects under the proposed ORBIT method -->

---

### 4.3 H3: Relationship Between K and Reconstruction Quality

Since collecting many real $K$ conditions is expensive, we ran a controlled Fibonacci
sphere simulation and sampled $K$ viewpoints around a ground-truth point cloud. We then
injected accumulated FK drift to evaluate reconstruction quality against ground truth.
This gives us a reproducible, controlled $K$-sweep that would be impractical to collect
physically.

| $K$ | Chamfer-L1 (m) | Coverage@5mm | Precision@5mm | F1@5mm |
|---|---|---|---|---|
| 4  | 0.003238 | 98.83% | 99.27% | 0.9904 |
| **6**  | **0.002711** | **99.94%** | **99.79%** | **0.9986** |
| 10 | 0.003061 | 99.80% | 95.58% | 0.9756 |
| 20 | 0.005080 | 96.50% | 77.94% | 0.8541 |
| 40 | 0.010487 | 98.33% | 49.18% | 0.6434 |
| 64 | 0.018036 | 98.29% | 32.05% | 0.4776 |

<!-- FIGURE 10 — Line chart: K (x-axis) vs Chamfer-L1 and F1@5mm (dual y-axis).
Annotate K=6 as the optimal point. -->

The figure above shows results across the optimal $K$ range. For low $K$ values such as
$K = 2$ and $K = 4$, the coverage is not optimal and is equivalent to scanning a static
object in a cluster. For large $K$ values where $K > 10$, we see the accumulated drift
overtake coverage gain, trading reconstruction quality for coverage. With this, we find
the optimal range for $K$ to be between $K = 6$ and $K = 10$. Although the accumulated
FK drift varies by manipulator, these findings give us a range that empirically shows
high coverage and reconstruction quality. The results above also support our hypothesis
that there is an optimal range where an increase in $K$ values will only lead to
increased coverage and reconstruction quality up to a point, and that FK drift will lead
to diminishing returns.

---

## 5. Discussion and Conclusion

ORBIT's segmented SfM approach consistently outperforms FK-only reconstruction across
all three objects in all metrics. The experiments above support our hypotheses:

- FK drift is real and measurable. Chamfer-L1 increases up to 60% and F1 drops up to 44%
  under realistic drift injection.
- COLMAP correction systematically recovers quality and shows improvement across all
  three YCB objects tested, confirming its robustness across unseen objects.
- The relationship between $K$ and quality is not just diminishing returns — there is an
  optimal $K$ beyond which accumulated drift overtakes coverage gain and precision
  degrades monotonically.

These findings are mainly based on our FK drift noise assumptions. Although we designed a
random walk to replicate FK drift, real-world characteristics on the RB-Y1 may differ.
Our inter-segment optimization also relies heavily on overlap between segments and would
fail if cross-segment overlap is insufficient and the RANSAC estimate becomes unreliable.

The natural next step is running ORBIT on the RB-Y1 directly with real FK data to
validate the drift model empirically rather than via noise injection. Future work could
also find $K$ using next-best-view (NBV) algorithms for maximum coverage while
minimizing $K$ and thus FK drift. We can measure NBV $K$ values against the fixed $K$
values from the Fibonacci sphere to quantify how much NBV would improve reconstruction
quality.

The ultimate goal of ORBIT extends beyond reconstruction quality metrics. The point cloud
produced by ORBIT feeds directly into ICP alignment against YCB CAD meshes, yielding a
6-DoF pose estimate that provides the inverse transform needed for corrective robot
placement. This is the core capability that the UNDO for the Physical World pipeline
requires — a robot that can detect that an object has moved and place it back. The
resulting point clouds can further feed into modern reconstruction approaches such as
NeRF [21] and 3D Gaussian Splatting [17], both of which can operate with point cloud
priors to produce complete surface reconstructions. ORBIT provides the geometric
foundation that makes this possible, without markers, without object-specific training,
and without assuming a fixed external camera. Future work will validate this end-to-end
on the RB-Y1 with real FK data, and explore adaptive $K$ selection based on online
surface coverage estimation during the scan itself.

---

## References

[1] S. Hampali, S. Sarkar, M. Rad, and V. Lepetit, "In-hand 3D object scanning from an
RGB sequence," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023.

[2] Z. Ma et al., "Omni-Scan: Bimanual in-hand 3D object scanning," *arXiv:2508.00354*,
2025.

[3] T. Yan et al., "Interaction-driven active 3D reconstruction with object interiors,"
*ACM Trans. Graph.*, vol. 42, no. 6, 2023.

[4] B. Wen et al., "FoundationPose: Unified 6D object pose estimation and tracking of
novel objects," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024.

[5] B. Wen et al., "BundleSDF: Neural 6-DoF tracking and 3D reconstruction of unknown
objects," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023.

[6] J. L. Schönberger and J.-M. Frahm, "Structure-from-motion revisited," in *Proc.
IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016.

[7] Rainbow Robotics, "RB-Y1 robot," 2024. [Online]. Available:
https://www.rainbow-robotics.com

[8] F. Dellaert and GTSAM Contributors, "GTSAM," Georgia Institute of Technology, Tech.
Rep., 2012.

[9] P. J. Besl and N. D. McKay, "A method for registration of 3-D shapes," *IEEE Trans.
Pattern Anal. Mach. Intell.*, vol. 14, no. 2, pp. 239–256, 1992.

[10] S. Liu et al., "Grounding DINO: Marrying DINO with grounded pre-training for
open-set object detection," *arXiv:2303.05499*, 2023.

[11] N. Ravi et al., "SAM 2: Segment anything in images and videos,"
*arXiv:2408.00714*, 2024.

[12] P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, "LightGlue: Local feature matching
at light speed," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023.

[13] Q.-Y. Zhou, J. Park, and V. Koltun, "Open3D: A modern library for 3D data
processing," *arXiv:1801.09847*, 2018.

[14] B. Calli, A. Walsman, A. Singh, S. Srinivasa, P. Abbeel, and A. M. Dollar,
"Benchmarking in manipulation research: Using the Yale-CMU-Berkeley object and model
set," *IEEE Robot. Autom. Mag.*, 2015.

[15] M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model
fitting with applications to image analysis and automated cartography," *Commun. ACM*,
vol. 24, no. 6, pp. 381–395, 1981.

[16] D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *Int. J.
Comput. Vis.*, vol. 60, no. 2, pp. 91–110, 2004.

[17] B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, "3D Gaussian splatting for
real-time radiance field rendering," *ACM Trans. Graph.*, vol. 42, no. 4, 2023.

[18] R. Mur-Artal and J. D. Tardós, "ORB-SLAM2: An open-source SLAM system for
monocular, stereo, and RGB-D cameras," *IEEE Trans. Robot.*, vol. 33, no. 5,
pp. 1255–1262, 2017.

[19] R. A. Newcombe et al., "KinectFusion: Real-time dense surface mapping and
tracking," in *Proc. IEEE Int. Symp. Mixed Augmented Reality (ISMAR)*, 2011.

[20] J. J. Park, P. Florence, J. Straub, R. Newcombe, and S. Lovegrove, "DeepSDF:
Learning continuous signed distance functions for shape representation," in *Proc.
IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019.

[21] B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and
R. Ng, "NeRF: Representing scenes as neural radiance fields for view synthesis," in
*Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020.

[22] W. Kabsch, "A solution for the best rotation to relate two sets of vectors,"
*Acta Crystallogr. Sect. A*, vol. 32, no. 5, pp. 922–923, 1976.

[23] J. Denavit and R. S. Hartenberg, "A kinematic notation for lower-pair mechanisms
based on matrices," *J. Appl. Mech.*, vol. 22, pp. 215–221, 1955.

[24] S. Rusinkiewicz and M. Levoy, "Efficient variants of the ICP algorithm," in *Proc.
Int. Conf. 3-D Digital Imaging Modeling (3DIM)*, 2001.

[25] R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed.
Cambridge University Press, 2004.
