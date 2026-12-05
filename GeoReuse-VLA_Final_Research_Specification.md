# GeoReuse-VLA
## Geometry-Addressed, Position-Transportable Neural Caching for Efficient Vision-Language-Action Inference

**Research specification — publication-grade scope**  
**Version:** 1.0  
**Novelty audit date:** 23 September 2026  
**Intended trajectory:** AI.703 final project → full research paper, with the *same core system and evaluation plan from day one*  
**Primary venue framing:** ICRA / CVPR; NeurIPS-style framing if the contribution generalizes beyond one VLA family  
**Status:** Research hypothesis and implementation plan. Novelty claims must be re-audited immediately before submission.

---

## 0. Executive summary

Vision-Language-Action (VLA) models repeatedly process highly redundant visual observations in a closed control loop:

\[
o_t \rightarrow \pi \rightarrow a_t \rightarrow o_{t+1} \rightarrow \pi \rightarrow a_{t+1}.
\]

Recent systems already exploit this redundancy. **VLA-Cache** reuses visual-token KV states across consecutive observations; **EfficientVLA** removes multiple forms of VLA inference redundancy; **Action-aware Dynamic Pruning (ADP)** uses end-effector dynamics to adapt token retention; **SP-VLA** jointly schedules models and prunes tokens; **DepthCache** uses depth and motion to compress visual tokens; **rMuscle** reuses internal states across repeated robot executions. In parallel, **GeomVLA** shows that a shared 3D metric representation is valuable for VLA reasoning, **WorldKV** uses camera/action correspondence to retrieve historical KV chunks in action-conditioned world models, and **Kamera** shows that multimodal KV states can be moved between sequence positions using positional re-rotation plus a conditioning repair mechanism.

These works make a simple “3D VLA cache” insufficiently novel.

**GeoReuse-VLA therefore targets a narrower systems gap:**

> **Current VLA reuse mechanisms are mainly observation-, token-, temporal-, motion-, or task-similarity-driven. They do not explicitly treat persistent physical 3D correspondence as the cache address for transporting neural computation across changing image-token positions, while maintaining cache coherence under robot interaction.**

The core system has two coupled ideas:

1. **SE(3)-aligned cross-view neural-state reuse**  
   Depth and camera pose map visual regions into a persistent 3D reference frame. Cached neural states can therefore be found even when the corresponding physical region moves to a different image patch after camera motion.

2. **Interaction-aware cache coherence**  
   Reuse is rejected when geometry, occlusion, independent object motion, or robot interaction indicates that a cached world region may have changed. The goal is not “reuse as much as possible,” but **maximize net inference savings under a task-quality constraint**.

A publication-grade implementation will evaluate multiple VLA backbones, multiple benchmarks, controlled camera-motion sweeps, physical interaction, dynamic distractors, pose/depth noise, at least one real-robot setting if available, and full systems profiling including cache-management overhead.

The central hypothesis is:

\[
\boxed{
\text{Physical correspondence is a more stable reuse key than image-coordinate persistence under ego-motion.}
}
\]

The stronger systems hypothesis is:

\[
\boxed{
\text{Geometry-addressed reuse + explicit cache coherence can move the latency--quality Pareto frontier of VLA inference.}
}
\]

---

# 1. Motivation

## 1.1 Why VLA inference is a systems problem

A VLA policy is not queried once. It repeatedly receives visual observations, language context, and robot state, then generates actions. Even when the task changes slowly, much of the visual world remains persistent:

- static table surfaces,
- walls and shelves,
- background objects,
- robot fixtures,
- large portions of the workspace,
- previously observed objects that move only occasionally.

Yet a conventional VLA may re-encode and re-process these regions every control step.

Let the VLA be

\[
a_t = \pi(I_t,\,l,\,q_t),
\]

where:

- \(I_t\): current visual observation,
- \(l\): language instruction,
- \(q_t\): robot state,
- \(a_t\): predicted action.

For many neighboring timesteps,

\[
I_t \approx I_{t+1}
\]

over a large fraction of the scene. The systems opportunity is therefore to avoid recomputing neural states that remain sufficiently valid.

This opportunity has already been validated by recent VLA acceleration work. The research question is no longer **whether redundancy exists**. The harder question is:

> **What is the correct identity of a reusable visual computation when the robot and camera move in 3D?**

---

## 1.2 Why existing temporal reuse becomes fragile under ego-motion

Consider a stationary cup.

At timestep \(t\), the cup lies around image patch \(p_t\). After camera or wrist motion, the same cup lies around a different image patch \(p_{t+1}\):

\[
p_t \neq p_{t+1}.
\]

However, its world location remains approximately constant:

\[
X^w_t \approx X^w_{t+1}.
\]

The apparent motion is therefore caused by **ego-motion**, not necessarily by physical scene change.

A cache tied primarily to previous image/token identity risks two failure modes:

1. **False miss:**  
   The same physical region moves to another token position, so previously computed state is not found or not reused.

2. **False reuse:**  
   A token location appears visually similar, but the corresponding physical region has changed due to manipulation, occlusion, or independently moving objects.

GeoReuse-VLA addresses both:

\[
\text{3D correspondence} \rightarrow \text{candidate reuse}
\]

followed by

\[
\text{cache-coherence checks} \rightarrow \text{safe reuse or recompute}.
\]

---

# 2. Visual intuition

## 2.1 The core failure mode

```text
FRAME t                                      FRAME t+1
camera pose T_t                              camera pose T_{t+1}

┌──────────────────────┐                    ┌──────────────────────┐
│                      │                    │                      │
│        CUP           │     camera         │ CUP                  │
│         ●            │  ─────────────▶    │  ●                   │
│                      │      moves         │                      │
└──────────────────────┘                    └──────────────────────┘
         │                                            │
      token 31                                     token 7
         │                                            │
         └──────────── SAME PHYSICAL REGION ──────────┘
                                │
                                ▼
                         world point X^w

Image-coordinate identity changed.
Physical-world identity did not.
```

### Conventional temporal view

```text
token 31 at t  ≠  token 7 at t+1
→ likely recompute
```

### GeoReuse-VLA view

```text
token 31 at t
     │
     ├── back-project with depth + pose
     ▼
world region X^w
     ▲
     ├── reproject into new camera
     │
token 7 at t+1

→ candidate reusable neural state
```

---

# 3. Final research question

## Main question

> **Can reusable neural computation in VLA inference be indexed by persistent 3D scene correspondence, transported across image-token positions under SE(3) ego-motion, and kept coherent under physical interaction?**

## Sub-questions

1. **Characterization:**  
   How quickly do current temporal/token caches lose useful reuse as camera translation and rotation increase?

2. **Representation:**  
   Which VLA intermediate states remain reusable across geometrically corresponding views?

3. **Position transport:**  
   When a reusable state moves from sequence position \(m\) to \(n\), what correction is required?

4. **Coherence:**  
   How should the runtime detect when a previously valid physical region becomes stale due to occlusion, object motion, or robot interaction?

5. **Systems efficiency:**  
   Does saved neural computation exceed the cost of geometry, lookup, validation, data movement, and cache management?

6. **Generality:**  
   Do the conclusions hold across multiple VLA architectures and camera configurations?

---

# 4. Refined novelty position

## 4.1 What we must **not** claim

We should **not** claim any of the following:

- “First VLA caching method.”  
  VLA-Cache and subsequent work already exist.

- “First action-aware efficient VLA.”  
  ADP and SP-VLA already use action dynamics.

- “First depth-aware VLA acceleration.”  
  DepthCache already exists.

- “First persistent 3D neural memory for robotics.”  
  Neural Volumetric Memory and many spatial-memory systems predate this.

- “First geometry-aware VLA.”  
  GeomVLA, GeoPredict, GST-VLA, RAVEN, and related work already establish strong 3D/geometric approaches.

- “First position-independent multimodal KV reuse.”  
  Kamera directly studies position-invariant multimodal KV reuse and positional re-rotation.

- “First camera/action-based historical KV retrieval.”  
  WorldKV uses camera/action correspondence for world-model KV retrieval.

- “First cross-execution VLA state reuse.”  
  rMuscle reuses visual-token outputs and action-stage internal activation patterns across repeated executions.

## 4.2 Defensible novelty target

The proposed contribution is the **combination and system abstraction**:

> **A VLA inference runtime in which cached neural computation is addressed by persistent 3D scene correspondence, explicitly remapped across changing image-token positions under SE(3) ego-motion, and maintained using region-level physical cache-coherence signals.**

The distinctive unit is not merely:

\[
\text{previous frame token}
\]

or

\[
\text{similar task execution}
\]

but approximately:

\[
\boxed{
\text{physical scene region}
\rightarrow
\text{reusable neural state}
}
\]

subject to view and interaction validity.

The strongest paper contribution should be framed as **cross-view computational reuse for embodied inference**, not as “memory” in the general robotics sense.

---

# 5. Related work and exact boundary

| Work | Primary target | Reuse / reduction mechanism | Geometry explicit? | Action aware? | Cross-view physical addressing? | Main distinction from GeoReuse-VLA |
|---|---|---|---:|---:|---:|---|
| VLA-Cache, NeurIPS 2025 | VLA inference | reuse static visual-token KV across frames | No explicit 3D world address | task-relevant recomputation | Limited | GeoReuse explicitly maps reused state across views via 3D correspondence |
| EfficientVLA, NeurIPS 2025 | VLA inference | layer pruning + visual token selection + action-head feature cache | No | Indirect | No | GeoReuse focuses on cross-view state transport and coherence |
| ADP, ICLR 2026 | VLA inference | action-aware token pruning | No | Yes | No | ADP modulates how much to prune; GeoReuse identifies which physical region a cached state belongs to |
| SP-VLA, ICLR 2026 | VLA inference | model scheduling + token pruning | No | Yes | No | Different abstraction: scheduling/pruning vs cross-view reuse |
| LAC, 2026 | VLA inference | learned token cache selector using image + optical flow | 2D motion signal | task-aware | Not explicit 3D | GeoReuse separates ego-motion from physical scene change using pose/depth |
| DepthCache, 2026 | VLA inference | depth-guided token merging + motion-adaptive compression | Depth structural prior | Yes, motion adaptive | No persistent 3D state address | GeoReuse uses geometry for correspondence and reuse, not only compression |
| rMuscle, 2026 | VLA inference | cross-execution context/action cache | Not core | workload/task similarity | No explicit SE(3) addressing | GeoReuse targets viewpoint-induced reuse fragmentation |
| GeomVLA, CoRL 2026 | VLA policy quality | shared 3D scene/motion/action representation | Yes | Yes | 3D representation | GeoReuse uses geometry for systems-level computation reuse |
| WorldKV, 2026 | video world-model inference | retrieve historical KV chunks using camera/action correspondence | Yes | Yes | Yes, for world-model memory | Different workload and granularity; GeoReuse targets VLA closed-loop inference and region-level cache coherence |
| Kamera, 2026 | multimodal KV reuse | position-invariant KV transport + conditioning repair | Not robotics-specific | No | No physical 3D map | GeoReuse may use positional transport as a subroutine, but contributes geometric addressing + physical coherence |
| WorldCache, ICML 2026 | diffusion world models | heterogeneous token prediction/skipping | physics-inspired token dynamics | world-model dynamics | No VLA cross-view cache | Different model class and reuse mechanism |

**Important:** this table is a working novelty audit, not a legal “first” claim. It must be re-checked before submission.

---

# 6. Proposed system: GeoReuse-VLA

The system is composed of six modules:

1. **Observation Adapter**
2. **SE(3) Correspondence Engine**
3. **Neural State Store**
4. **Position Transport Layer**
5. **Physical Cache-Coherence Engine**
6. **Reuse Scheduler + Runtime Profiler**

---

# 7. End-to-end workflow

```mermaid
flowchart TD
    A[RGB / RGB-D observation] --> B[Patch / visual token grid]
    P[Camera intrinsics + SE(3) pose] --> C[3D back-projection]
    B --> C
    C --> D[Geometry-addressed cache lookup]

    D -->|No candidate| R[Fresh neural computation]
    D -->|Candidate| V[Validity checks]

    Q[Robot joints + executed action] --> V
    F[Ego-motion-compensated flow residual] --> V
    Z[Depth / occlusion consistency] --> V

    V -->|Invalid / uncertain| R
    V -->|Valid| T[Position transport / layer-specific state reconstruction]

    T --> M[Merge reused + fresh token states]
    R --> M

    M --> N[VLA multimodal backbone / action head]
    N --> O[Robot action]
    O --> U[Update cache metadata and coherence state]
    U --> D
```

### Plain-text fallback for Notion

```text
 RGB / RGB-D
      │
      ├─────────────── Camera intrinsics + SE(3) pose
      │                                │
      ▼                                ▼
 Visual patches ───────────────► 3D back-projection
                                      │
                                      ▼
                         Geometry-addressed cache lookup
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                   │
                 no match                           candidate
                    │                                   │
                    ▼                                   ▼
              fresh compute                  physical validity gate
                                                        │
                                     ┌──────────────────┼─────────────────┐
                                     │                  │                 │
                                  depth/             residual          robot swept
                                  occlusion          scene motion       volume/contact
                                     │                  │                 │
                                     └──────────────────┼─────────────────┘
                                                        │
                                            valid? ─────┴───── invalid
                                              │                  │
                                              ▼                  ▼
                                     position transport      recompute
                                              │                  │
                                              └────────┬─────────┘
                                                       ▼
                                            merge neural states
                                                       │
                                                       ▼
                                                     VLA
                                                       │
                                                       ▼
                                                 robot action
                                                       │
                                                       ▼
                                             cache/coherence update
```

---

# 8. Geometry-addressed cache representation

A cache entry should not be only \((K,V)\).

For cache region \(j\), define:

\[
C_j =
\left(
X_j^w,\,
n_j^w,\,
v_j,\,
g_j,\,
H_j,\,
p_j,\,
t_j,\,
c_j,\,
s_j
\right)
\]

where:

- \(X_j^w \in \mathbb{R}^3\): world-space anchor or voxel centroid,
- \(n_j^w\): estimated surface normal if available,
- \(v_j\): view direction when the state was computed,
- \(g_j\): cheap appearance / shallow descriptor,
- \(H_j\): cached neural state(s),
- \(p_j\): original image/sequence position,
- \(t_j\): last refresh timestep,
- \(c_j\): confidence,
- \(s_j\): cache-coherence state.

Possible coherence states:

\[
s_j \in
\{\texttt{CLEAN},\,\texttt{SUSPECT},\,\texttt{INVALID}\}.
\]

A spatial hash / voxel index can map \(X^w\) to candidate entries.

---

# 9. From pixels to world coordinates

For patch center

\[
p_{t,i}=
\begin{bmatrix}
u_{t,i}\\v_{t,i}\\1
\end{bmatrix}
\]

with depth \(d_{t,i}\) and camera intrinsic matrix \(K\),

\[
X^c_{t,i}
=
d_{t,i} K^{-1}p_{t,i}.
\]

Given camera-to-world pose

\[
T^t_{wc}\in SE(3),
\]

the world coordinate is

\[
\bar X^w_{t,i}
=
T^t_{wc}
\begin{bmatrix}
X^c_{t,i}\\1
\end{bmatrix}.
\]

For a token covering multiple pixels, robust depth statistics should be used instead of a single center pixel, for example median valid depth or a small local point cluster.

---

# 10. Candidate retrieval

For current token \(i\), retrieve a candidate set

\[
\mathcal N_i
=
\{j:
\|X^w_{t,i}-X_j^w\|_2 < \epsilon_x
\}.
\]

A geometry-only nearest neighbor is insufficient. The candidate score should include geometry, surface orientation, view change, appearance consistency, cache age, and physical risk:

\[
S_{ij}
=
w_x S_x
+
w_n S_n
+
w_v S_v
+
w_g S_g
+
w_c c_j
-
w_a R^{act}_j
-
w_m R^{motion}_j
-
w_t A_j.
\]

Example terms:

### Position similarity

\[
S_x=
\exp\left(
-\frac{\|X^w_{t,i}-X_j^w\|_2^2}
{2\sigma_x^2}
\right).
\]

### Surface-normal consistency

\[
S_n =
\max(0,\,
n^w_{t,i}\cdot n^w_j).
\]

### View-direction consistency

\[
S_v =
\exp\left(
-\frac{\angle(v_{t,i},v_j)^2}
{2\sigma_v^2}
\right).
\]

### Shallow feature similarity

\[
S_g =
\cos(g_{t,i},g_j).
\]

### Age penalty

\[
A_j = 1-\exp(-\lambda (t-t_j)).
\]

The cache proposes reuse only if

\[
\max_{j\in \mathcal N_i} S_{ij} > \tau_{\text{reuse}}.
\]

---

# 11. Why viewpoint conditioning is necessary

A world point is not guaranteed to have the same neural representation from every viewpoint.

Reasons include:

- occlusion,
- self-occlusion,
- specular surfaces,
- non-Lambertian appearance,
- changing local context,
- patch-boundary changes,
- view-dependent representation learned by the vision encoder.

Therefore GeoReuse-VLA does **not** assume

\[
X_i^w=X_j^w
\Rightarrow
H_i=H_j.
\]

Instead:

\[
X_i^w\approx X_j^w
\]

only generates a **reuse candidate**.

The validity gate must decide whether the candidate is still usable.

---

# 12. Physical cache coherence

A key refinement over the original idea is that the system should be designed like a **cache-coherence problem**, not just a nearest-neighbor retrieval problem.

A cache entry transitions through:

```mermaid
stateDiagram-v2
    [*] --> CLEAN
    CLEAN --> SUSPECT: near robot interaction / residual motion / age
    CLEAN --> INVALID: strong depth or visibility conflict
    SUSPECT --> CLEAN: verified by fresh observation
    SUSPECT --> INVALID: inconsistency confirmed
    INVALID --> CLEAN: recompute and refresh
```

Plain-text view:

```text
             +------------------+
             |      CLEAN       |
             +------------------+
               |             |
    weak risk  |             | strong inconsistency
               v             v
        +-------------+   +-------------+
        |   SUSPECT   |   |   INVALID   |
        +-------------+   +-------------+
          |       |              |
 verified |       | failed       | recompute
          |       v              |
          +----> INVALID         |
          |                      |
          +----------<-----------+
             refresh → CLEAN
```

This language is useful because the research problem is structurally similar to maintaining correctness of cached state under external writes: **the physical world can “write” to a region without the neural cache being aware unless the runtime detects it.**

---

# 13. Coherence signal 1: visibility and depth consistency

For cached world point \(X_j^w\), project it into the current camera:

\[
\tilde p_{t,j}
=
\pi(KT^t_{cw}X^w_j)
\]

with predicted depth \(\hat d_{t,j}\).

Compare against current depth:

\[
e^d_j
=
|D_t(\tilde p_{t,j})-\hat d_{t,j}|.
\]

If

\[
e^d_j>\epsilon_d,
\]

the cached region may be:

- occluded,
- displaced,
- replaced,
- behind a new object,
- affected by pose/depth error.

Large depth residual should mark the entry **SUSPECT** or **INVALID**.

---

# 14. Coherence signal 2: ego-motion-compensated residual scene motion

Raw optical flow confounds camera motion with physical object motion.

Because camera pose and depth are known, we can predict the pixel displacement caused purely by ego-motion.

Let:

\[
\hat p^{ego}_{t+1,i}
=
\pi\left(
KT^{t+1}_{cw} X^w_{t,i}
\right).
\]

Observed correspondence from optical flow gives

\[
p^{obs}_{t+1,i}.
\]

Define independent-motion residual:

\[
R^{motion}_{t,i}
=
\|
p^{obs}_{t+1,i}
-
\hat p^{ego}_{t+1,i}
\|_2.
\]

Interpretation:

- small residual: observed motion is explained by camera motion,
- large residual: scene point likely moved independently or correspondence failed.

This is more directly tied to the research question than using raw optical flow alone.

---

# 15. Coherence signal 3: robot swept-volume interaction risk

The robot itself is a known source of physical change.

For executed action \(a_t\), obtain or approximate the swept volume of robot links:

\[
\mathcal V(a_t).
\]

For cache anchor \(X_j^w\),

\[
d_a(X_j)
=
\min_{y\in\mathcal V(a_t)}
\|X_j^w-y\|_2.
\]

Define risk:

\[
R^{act}(X_j)
=
\exp\left(
-\frac{d_a(X_j)^2}
{2\sigma_a^2}
\right).
\]

High risk means:

> this region lies close to where the robot physically moved, so cached state should be treated conservatively.

This differs from existing action-aware pruning that uses motion dynamics primarily to control a pruning ratio. Here, robot geometry participates in a **spatial cache-coherence protocol**.

An advanced variant can include predicted contact or manipulated-object masks:

\[
R^{phys}
=
\alpha R^{swept}
+
\beta R^{contact}
+
\gamma R^{object}.
\]

---

# 16. Position transport

Cross-view reuse often moves state from one visual-token position to another.

If cached state was computed at sequence position \(m\) and is inserted at \(n\), positional handling matters.

For RoPE-based attention, if

\[
K_m = R(m)\tilde K,
\]

then a basic rebase is

\[
K_n^{reuse}
=
R(n)R(m)^{-1}K_m.
\]

Because RoPE rotations are orthogonal,

\[
R(m)^{-1}=R(m)^\top.
\]

Values \(V\) are not directly RoPE-rotated in the standard formulation, but both \(K\) and \(V\) may already encode context from neighboring tokens. **Re-rotation fixes positional phase; it does not guarantee restoration of contextual conditioning.**

This is why GeoReuse-VLA treats position transport as architecture-dependent.

### Model-dependent strategy

#### Case A — cache before positional/contextual mixing
Reuse projected visual features or early visual states.

Advantages:

- technically safer,
- easier to move between positions,
- architecture-general.

Disadvantage:

- saves less compute than deep KV reuse.

#### Case B — cache layer-wise KV
Reuse deeper states with positional correction.

Advantages:

- greater possible savings.

Risks:

- contextual dependence,
- architecture-specific positional treatment,
- possible accumulated error.

#### Case C — position-independent KV repair
Use or adapt a method such as Kamera's position re-rotation / conditioning repair as a **component**, not as our novelty claim.

This becomes an ablation:

\[
\text{early-feature reuse}
\quad\text{vs}\quad
\text{KV rebase}
\quad\text{vs}\quad
\text{KV rebase + conditioning repair}.
\]

---

# 17. Layer-wise reuse frontier

One publication-level characterization should answer:

> **At which model depth does geometric correspondence stop being a reliable predictor of neural-state equivalence?**

For each layer \(\ell\), compare the freshly computed state with geometrically transported state:

\[
E_\ell
=
\frac{
\|H_{\ell}^{fresh}
-
H_{\ell}^{reuse}\|_2
}{
\|H_{\ell}^{fresh}\|_2+\epsilon
}.
\]

Also measure downstream action divergence:

\[
D_a^{(\ell)}
=
\|a_t^{fresh}-a_t^{reuse(\ell)}\|.
\]

This creates a **reuse frontier** across model depth.

A likely outcome is:

- shallow visual features: high cross-view stability,
- mid-level projected features: moderate stability,
- deep multimodal KV: higher context dependence.

The data, not an assumption, should decide where the production cache is injected.

---

# 18. Runtime design

## 18.1 Core fast path

```text
1. Receive RGB-D + pose + robot state
2. Build current token-to-3D mapping
3. Query spatial cache
4. Run coherence tests
5. Select reuse mask
6. Transport valid states
7. Compute only missing/invalid states
8. Merge states
9. Continue VLA inference
10. Update cache asynchronously
```

## 18.2 GPU/CPU cache hierarchy

For a publication-grade system, design the runtime from the beginning with two tiers:

### Hot cache — GPU
Contains:

- recent regions,
- high reaccess probability,
- current workspace,
- states needed for low-latency reuse.

### Warm cache — CPU / host memory
Contains:

- older but potentially revisitable regions,
- long-horizon scene history,
- evicted GPU entries.

A cache promotion policy can use:

\[
P_j =
\alpha f^{reuse}_j
+
\beta c_j
+
\gamma proximity_j
-
\delta age_j.
\]

This hierarchy is **not a primary novelty claim** because systems such as WorldKV and rMuscle already use GPU/CPU state storage ideas. It is included so the implementation can scale without redesigning the architecture later.

---

# 19. Reuse scheduler

For token/region \(i\), the runtime chooses:

\[
z_i \in \{0,1\},
\]

where

- \(z_i=1\): recompute,
- \(z_i=0\): reuse.

A deterministic first version:

\[
z_i
=
\mathbb{1}
[
S_i < \tau_s
\lor
e^d_i > \tau_d
\lor
R^{motion}_i > \tau_m
\lor
R^{act}_i > \tau_a
\lor
c_i < \tau_c
].
\]

A later learned scheduler may replace thresholds, but only after the deterministic version is understood. This prevents the project from hiding systems behavior inside a learned gate.

---

# 20. Formal optimization objective

Let:

- \(L(\mathbf z)\): end-to-end inference latency,
- \(Q(\mathbf z)\): robotic task quality/success,
- \(M(\mathbf z)\): cache memory,
- \(E_s(\mathbf z)\): stale-reuse error,
- \(C_{mgr}(\mathbf z)\): cache-management cost.

We seek:

\[
\min_{\mathbf z}
L(\mathbf z)
\]

subject to

\[
Q(\mathbf z)
\ge
Q_{full}-\epsilon_Q,
\]

\[
M(\mathbf z)\le M_{max},
\]

and optionally

\[
E_s(\mathbf z)\le \epsilon_s.
\]

A weighted research objective is:

\[
J =
L
+
\lambda_1 E_s
+
\lambda_2 M
+
\lambda_3 \max(0,Q_{full}-Q-\epsilon_Q).
\]

The goal is explicitly **not** maximum cache hit rate.

The goal is:

\[
\boxed{
\text{maximum useful compute reuse under correctness and memory constraints}.
}
\]

---

# 21. Systems cost model

Let:

- \(N\): number of visual tokens,
- \(C_\ell\): cost of the reusable portion per token,
- \(r\): recompute fraction,
- \(C_{geo}\): geometry cost,
- \(C_{lookup}\): cache lookup,
- \(C_{valid}\): coherence validation,
- \(C_{move}\): cache state transfer,
- \(C_{merge}\): merge overhead.

Baseline:

\[
C_{base}
=
NC_\ell.
\]

GeoReuse-VLA:

\[
C_{geoReuse}
=
rNC_\ell
+
C_{geo}
+
C_{lookup}
+
C_{valid}
+
C_{move}
+
C_{merge}.
\]

Net speedup:

\[
S
=
\frac{C_{base}}
{C_{geoReuse}}.
\]

A necessary condition for success is:

\[
(1-r)NC_\ell
>
C_{geo}+C_{lookup}+C_{valid}+C_{move}+C_{merge}.
\]

This must be measured rather than assumed.

---

# 22. Research hypotheses

## H1 — Ego-motion fragmentation exists

For current frame/token caches, useful reuse decreases substantially as camera SE(3) displacement increases.

Let \(H(\Delta T)\) denote useful reuse under camera transformation \(\Delta T\).

Hypothesis:

\[
\left|
\frac{\partial H_{temporal}}
{\partial \|\Delta T\|}
\right|
>
0
\]

and is large enough to create a measurable systems opportunity.

This is the **kill hypothesis**: if it is false, the project must be reconsidered.

---

## H2 — Geometry improves cross-view reuse

For equivalent task quality,

\[
H_{GeoReuse}(\Delta T)
>
H_{temporal}(\Delta T)
\]

for sufficiently large viewpoint changes.

---

## H3 — Physical coherence reduces harmful reuse

During manipulation and dynamic-object motion,

\[
E_{stale}^{Geo+Coherence}
<
E_{stale}^{GeoOnly}.
\]

---

## H4 — Net systems benefit is positive

\[
C_{saved}
>
C_{cache-management}.
\]

The strongest paper result is not a high reuse ratio but a lower measured end-to-end latency.

---

## H5 — There exists a layer-wise reuse frontier

Some model layers support cross-view state transport substantially better than others:

\[
E_{\ell_1}
<
E_{\ell_2}
\]

for meaningful ranges of \(\ell_1,\ell_2\).

---

## H6 — Geometry improves robustness over 2D motion cues under ego-motion

At matched compute budgets:

\[
Q_{GeoReuse}
\ge
Q_{flow-cache}
\]

and/or

\[
H_{GeoReuse}
>
H_{flow-cache}
\]

under large camera motion, occlusion, or re-observation.

---

# 23. Publication-grade evaluation scope

We should **not** build a small class prototype and later redesign it. The repository, logging, benchmark harness, and cache API should support the full paper from the first implementation.

## 23.1 VLA backbones

Target at least **three** structurally different backbones if compute permits:

1. **OpenVLA / OpenVLA-OFT family**  
   Important because VLA-Cache and ADP provide direct baselines.

2. **\(\pi\)-family or another modern flow/diffusion VLA**  
   Tests whether the mechanism generalizes beyond OpenVLA-style decoding.

3. **GR00T / another accessible modern VLA**  
   Useful for cross-architecture evidence, especially because DepthCache reports across multiple VLA types.

If hardware limits prevent three full backbones initially, the software interface should still be designed for them.

---

## 23.2 Benchmarks

Minimum target:

- **LIBERO**
- **SIMPLER / SimplerEnv**
- **RoboTwin or RoboTwin2.0** if model compatibility is practical
- one **real robot** suite if hardware access is available

Why multiple suites matter:

- LIBERO gives standard manipulation tasks and comparison with VLA caching literature.
- SIMPLER offers established VLA evaluation.
- RoboTwin adds broader embodied variation.
- Real-robot tests prevent the work from depending entirely on perfect simulator depth/pose.

---

## 23.3 Camera conditions

Create controlled camera sweeps instead of relying only on natural trajectories.

### Rotation

\[
0^\circ,\,
5^\circ,\,
10^\circ,\,
20^\circ,\,
30^\circ,\,
45^\circ
\]

### Translation

Choose physically meaningful offsets based on camera type:

\[
0,\,
2,\,
5,\,
10,\,
20 \text{ cm}
\]

or normalized equivalents.

### Camera configurations

- static external camera,
- wrist/eye-in-hand camera,
- multi-view if supported.

---

## 23.4 Scene dynamics

Evaluate:

1. static scene,
2. camera motion only,
3. robot motion without contact,
4. grasp,
5. lift,
6. push/drag,
7. place,
8. occlusion,
9. object reappearance,
10. independently moving distractor,
11. multiple visually similar objects,
12. repeated task execution.

This decomposes **ego-motion** from **world-motion**, which is central to the paper.

---

## 23.5 Sensor-noise robustness

Perfect simulator pose/depth is not enough.

Inject:

### Depth noise

\[
D' = D + \epsilon_D
\]

with controlled magnitude.

### Pose translation noise

\[
t' = t + \epsilon_t.
\]

### Pose rotation noise

\[
R' = R\exp([\epsilon_\omega]_\times).
\]

Report degradation in:

- cache match precision,
- cache hit rate,
- stale reuse,
- latency,
- task success.

This is important for real deployment.

---

# 24. Baselines

A strong paper should include:

### B0 — Full VLA inference
No caching/pruning.

### B1 — VLA-Cache
Critical direct baseline.

### B2 — Learned adaptive token caching (LAC)
If code/checkpoints are sufficiently reproducible.

### B3 — Optical-flow-warped cache
A strong 2D motion baseline.

### B4 — DepthCache
Where public code/model support makes a fair comparison possible.

### B5 — ADP / action-aware pruning
Tests whether physical coherence offers something beyond action-dynamic compute allocation.

### B6 — rMuscle
Especially for repeated-execution workloads if code becomes available.

### B7 — Geometry-only GeoReuse
Our ablation without coherence.

### B8 — Full GeoReuse-VLA
Geometry + validity + interaction coherence + position transport.

---

# 25. Required ablations

Let:

- \(G\): geometry-addressed correspondence,
- \(D\): depth/visibility validation,
- \(M\): ego-motion-compensated residual motion,
- \(A\): swept-volume interaction risk,
- \(P\): position transport,
- \(H\): hot/warm hierarchy.

Evaluate at least:

\[
G
\]

\[
G+D
\]

\[
G+D+M
\]

\[
G+D+M+A
\]

\[
G+D+M+A+P
\]

and if implemented:

\[
G+D+M+A+P+H.
\]

Also ablate cache injection depth:

\[
\ell \in
\{
\text{projected visual},
\text{early LLM},
\text{mid LLM},
\text{deep KV}
\}.
\]

---

# 26. Metrics

## 26.1 End-to-end systems metrics

- mean latency,
- P50 latency,
- P95 latency,
- P99 latency,
- CUDA/GPU kernel time,
- control frequency (Hz),
- GPU utilization,
- GPU memory,
- host memory,
- cache transfer bytes,
- cache lookup time,
- geometry time,
- validation time,
- synchronization overhead.

## 26.2 Reuse metrics

### Raw hit rate

\[
H_{raw}
=
\frac{\#\text{cache hits}}
{\#\text{queries}}.
\]

### Useful hit rate

A cache hit is “useful” only if it does not materially harm action/task quality.

\[
H_{useful}
=
\frac{\#\text{valid reused states}}
{\#\text{queries}}.
\]

### Stale reuse rate

\[
E_{stale}
=
\frac{\#\text{incorrectly reused states}}
{\#\text{reused states}}.
\]

### Saved-compute ratio

\[
R_{save}
=
\frac{
C_{base}-C_{neural,actual}
}{
C_{base}
}.
\]

### Net savings

\[
R_{net}
=
\frac{
T_{base}-T_{GeoReuse}
}{
T_{base}
}.
\]

Net savings is more important than theoretical FLOPs.

---

## 26.3 Robotics metrics

- episode success rate,
- average task completion time,
- number of control steps,
- collision/failure rate if measurable,
- action deviation from full inference,
- trajectory deviation,
- grasp/place precision where available.

For continuous action output:

\[
D_a
=
\frac{1}{T}
\sum_t
\|a_t^{reuse}-a_t^{full}\|_2.
\]

For pose actions, separate translation and rotation errors.

---

# 27. Signature figures for the eventual paper

## Figure A — Useful reuse vs camera motion

```text
Useful cache hit rate
100% │
     │ ──────────────── GeoReuse-VLA
 80% │                 ╲
     │                  ╲
 60% │  temporal / flow  ╲
     │        ╲
 40% │         ╲
     │          ╲
 20% │           ╲
     │
  0% └──────────────────────────────
       low       SE(3) motion       high
```

The exact curve is an experimental result, not an assumed outcome.

---

## Figure B — Latency vs task quality Pareto frontier

```text
Task success
100% │                     Full inference
     │                  ●
 98% │            ● GeoReuse
     │        ●
 96% │   ● competing cache/prune method
     │
     └──────────────────────────────────
           slow                    fast
                  latency →
```

The paper succeeds if GeoReuse shifts the Pareto frontier rather than merely reporting more cache hits.

---

## Figure C — Layer-wise reuse frontier

```text
Reuse error / action divergence
high │                         ●
     │                    ●
     │               ●
     │          ●
low  │ ●   ●
     └──────────────────────────────
       shallow        model depth → deep
```

This figure determines safe cache-injection layers.

---

## Figure D — Net runtime breakdown

```text
Baseline:
| visual compute | multimodal compute | action head |

GeoReuse:
| geom | lookup | validate | reduced neural compute | action head |
```

This prevents hidden cache overhead.

---

# 28. The decisive early kill study

Before months of implementation, run the following experiment.

## Goal

Test whether **ego-motion actually causes a meaningful loss of useful reuse in strong existing VLA caches**.

## Procedure

1. Reproduce VLA-Cache on a supported OpenVLA model.
2. Freeze the scene and task.
3. Vary camera rotation and translation in a controlled way.
4. Measure:
   - cache reuse ratio,
   - latency,
   - action deviation,
   - task success.
5. Build an **oracle geometry correspondence** using simulator ground-truth depth/pose.
6. Estimate the upper bound of cross-view reusable tokens.

## Go criterion

Proceed if there is a meaningful gap:

\[
H_{oracle-geometry}
-
H_{existing-cache}
>
\Delta_{min}
\]

and the gap corresponds to enough neural compute to matter.

## Stop/pivot criterion

If strong temporal/optical-flow baselines already retain nearly all useful reuse across realistic camera motion, the main premise is weak.

Possible pivot:

> **cache coherence under interaction**, focusing on stale-reuse prevention rather than cross-view hit rate.

This kill study is mandatory. It protects the project from becoming a technically impressive solution to a negligible problem.

---

# 29. Implementation architecture

A clean repository should separate model integration from cache logic.

```text
georeuse-vla/
├── georeuse/
│   ├── geometry/
│   │   ├── backproject.py
│   │   ├── reproject.py
│   │   ├── spatial_hash.py
│   │   └── flow_residual.py
│   ├── cache/
│   │   ├── entry.py
│   │   ├── store_gpu.py
│   │   ├── store_cpu.py
│   │   ├── lookup.py
│   │   ├── eviction.py
│   │   └── coherence.py
│   ├── transport/
│   │   ├── feature_transport.py
│   │   ├── rope_rebase.py
│   │   └── context_repair.py
│   ├── policy/
│   │   ├── threshold_policy.py
│   │   └── learned_policy.py
│   ├── runtime/
│   │   ├── executor.py
│   │   ├── profiler.py
│   │   └── async_update.py
│   └── adapters/
│       ├── openvla.py
│       ├── openvla_oft.py
│       ├── pi_family.py
│       └── groot.py
├── benchmarks/
│   ├── libero/
│   ├── simpler/
│   ├── robotwin/
│   └── camera_sweep/
├── baselines/
│   ├── vla_cache/
│   ├── optical_flow/
│   ├── depthcache/
│   └── adp/
├── analysis/
│   ├── reuse_frontier/
│   ├── latency_breakdown/
│   ├── noise_robustness/
│   └── plots/
└── tests/
```

---

# 30. Model adapter contract

Each VLA adapter should expose:

```python
class VLAAdapter:
    def tokenize_observation(...)
    def run_to_cache_boundary(...)
    def export_cacheable_state(...)
    def inject_reused_state(...)
    def continue_forward(...)
    def predict_action(...)
```

The cache system should not depend directly on OpenVLA internal names.

That design choice is important if we want multi-backbone results without rewriting the runtime.

---

# 31. Experimental logging schema

Every inference step should log:

```text
episode_id
task_id
timestep
camera_pose
camera_motion_norm
num_visual_tokens
num_cache_candidates
num_reused
num_recomputed
num_invalid_depth
num_invalid_motion
num_invalid_action
geometry_ms
lookup_ms
validation_ms
transport_ms
neural_compute_ms
end_to_end_ms
gpu_memory_mb
cpu_cache_mb
action_full
action_reuse
episode_success
```

This level of instrumentation should exist from the first prototype so we do not later discover that essential paper figures cannot be reconstructed.

---

# 32. Real-robot plan

A publishable robotics paper is stronger with at least a small real-world validation.

## Minimal real-robot experiment

A fixed manipulation station with:

- RGB-D camera and/or wrist RGB-D,
- calibrated camera intrinsics/extrinsics,
- known robot joint state,
- repeatable pick/place/push tasks,
- controlled camera perturbation if physically possible.

Test:

1. fixed viewpoint,
2. wrist-camera ego-motion,
3. object manipulation,
4. occlusion,
5. depth/pose noise naturally present in hardware.

The real-robot goal is not a huge benchmark. It is to verify that the cache does not rely on simulator-perfect state.

---

# 33. Failure modes that must be evaluated

## 33.1 Dynamic objects not caused by the robot
Mitigation: ego-motion-compensated residual flow.

## 33.2 Pose drift
Mitigation: confidence decay, reprojection residuals, periodic refresh.

## 33.3 Depth holes/noise
Mitigation: robust patch depth, uncertainty-aware thresholds.

## 33.4 Visually identical neighboring objects
Mitigation: geometry + descriptor + semantic/object cues.

## 33.5 Deformable objects
World-point identity becomes unstable. Treat as low-confidence/dynamic.

## 33.6 Specular / transparent surfaces
Depth and appearance may both become unreliable.

## 33.7 Large viewpoint change
Same surface may expose unseen appearance. View-direction gating is necessary.

## 33.8 Context-dependent deep KV
Positional rebase alone is insufficient; use shallower cache boundary or conditioning repair.

## 33.9 Geometry overhead
If lookup/validation dominates, move computations to GPU, batch queries, and/or reduce cache granularity.

## 33.10 Memory blow-up
Use fixed-budget admission/eviction and hot/warm tiers.

---

# 34. Expected contributions if hypotheses hold

A strong final paper would claim approximately:

### Contribution 1 — Characterization
We identify and quantify **ego-motion-induced cache fragmentation** in VLA inference, showing when frame/token reuse misses computation that remains physically persistent.

### Contribution 2 — Geometry-addressed neural cache
We introduce **SE(3)-aligned cross-view state reuse**, in which cached neural states are associated with persistent 3D scene regions and remapped to current visual-token positions.

### Contribution 3 — Physical cache coherence
We introduce a region-level coherence mechanism using depth/visibility consistency, ego-motion-compensated residual motion, and robot swept-volume interaction risk to reject stale reuse.

### Contribution 4 — Layer-aware state transport
We characterize the **cross-view reuse frontier** across VLA layers and integrate architecture-appropriate position transport for states that move between sequence positions.

### Contribution 5 — End-to-end systems evidence
We provide multi-backbone, multi-benchmark, noise-robustness, and real-robot evaluation with detailed latency and memory accounting.

---

# 35. What would make the paper genuinely strong

The paper should not depend on a single headline speedup.

The strongest evidence package is:

1. a previously under-characterized systems phenomenon,
2. a mechanism directly tied to that phenomenon,
3. controlled experiments isolating the mechanism,
4. net wall-clock improvement,
5. preserved closed-loop task quality,
6. generality across architectures,
7. robustness to realistic sensor error,
8. a real-robot validation,
9. clear failure cases,
10. released code and reproducible benchmark scripts.

---

# 36. What would make reviewers reject it

Likely rejection reasons:

- “This is VLA-Cache plus depth.”
- “Optical flow already solves correspondence.”
- “Kamera already solves cross-position KV transport.”
- “WorldKV already uses camera/action correspondence.”
- “Action-aware pruning already uses robot motion.”
- “Speedup comes only from simulator-perfect depth and pose.”
- “The method has high theoretical reuse but no end-to-end speedup.”
- “Only one VLA model is tested.”
- “No evidence that camera motion is a real bottleneck.”
- “Deep KV reuse is technically unjustified.”
- “A large implementation with weak ablations makes it impossible to know what matters.”

The methodology above is designed specifically to answer these objections.

---

# 37. Novelty-defense paragraph for the future paper

A careful version could read:

> Existing efficient VLA methods exploit temporal similarity, learned token saliency, action-stage redundancy, depth-guided compression, or similarity across repeated executions. Separately, recent work has shown the value of 3D geometric representations in VLA policies, camera/action-indexed memory in world models, and position-independent KV transport in multimodal transformers. GeoReuse-VLA targets a different systems problem: preserving reusable VLA computation when ego-motion moves persistent physical content across visual-token positions. We use calibrated SE(3) geometry to address cached neural state by physical scene correspondence and introduce a cache-coherence mechanism that explicitly distinguishes ego-motion from physical scene change and robot interaction. Thus, geometry is used not merely as a representation prior, but as the addressing and validity substrate of an inference cache.

This is stronger and more defensible than claiming “first 3D VLA cache.”

---

# 38. Paper narrative

The eventual paper should tell a simple story.

```text
Observation 1:
VLA inference repeats expensive visual computation.

                ↓

Observation 2:
Existing caches exploit temporal / token similarity.

                ↓

Problem:
Ego-motion changes token coordinates even when the physical world is unchanged.

                ↓

Characterization:
Useful reuse fragments as viewpoint changes.

                ↓

Idea:
Address neural state by persistent 3D scene correspondence.

                ↓

New problem:
Physical worlds change; a persistent cache can become stale.

                ↓

Solution:
Depth + residual motion + robot-interaction cache coherence.

                ↓

Systems implementation:
Layer-aware transport + bounded GPU/CPU cache runtime.

                ↓

Result:
Better latency–quality trade-off under realistic embodied motion.
```

---

# 39. Full research workflow

```mermaid
flowchart LR
    A[Novelty audit] --> B[Kill study]
    B -->|Gap confirmed| C[Baseline reproduction]
    B -->|Gap weak| P[Pivot to coherence-focused problem]
    C --> D[Geometry correspondence]
    D --> E[Layer-wise reuse study]
    E --> F[Position transport]
    F --> G[Cache coherence]
    G --> H[GPU-optimized runtime]
    H --> I[Multi-backbone evaluation]
    I --> J[Noise + dynamic-scene stress tests]
    J --> K[Real robot]
    K --> L[Paper + code release]
```

This is **one project**, not a “class prototype followed by a separate publication extension.”

---

# 40. Development stages and exit criteria

## Stage 0 — Literature + kill study
**Exit:** quantified gap between strong existing cache and geometry oracle under camera motion.

## Stage 1 — Reproducible baselines
**Exit:** VLA-Cache/full-inference results reproduced within acceptable tolerance.

## Stage 2 — Geometry cache
**Exit:** correct cross-view token correspondence and measurable reuse gain.

## Stage 3 — Layer reuse frontier
**Exit:** empirical safe cache boundary selected.

## Stage 4 — Physical coherence
**Exit:** lower stale-reuse rate under grasp/push/occlusion/dynamic-object conditions.

## Stage 5 — Optimized runtime
**Exit:** positive end-to-end wall-clock speedup after all overheads.

## Stage 6 — Breadth
**Exit:** results on multiple models and benchmarks.

## Stage 7 — Deployment robustness
**Exit:** pose/depth noise tests and real-robot validation.

## Stage 8 — Paper package
**Exit:** reproducible scripts, complete ablations, statistical reporting, released code where permitted.

---

# 41. Statistical reporting

Do not report single-run success rates only.

For each configuration:

- multiple seeds where stochasticity matters,
- enough robot episodes per task,
- confidence intervals or standard error,
- bootstrap intervals for latency and success,
- significance tests only where meaningful.

For latency, report distribution:

\[
P50,\;P95,\;P99
\]

rather than average alone.

For task success:

\[
\hat p = \frac{k}{n}
\]

with a binomial confidence interval.

---

# 42. Hardware profiling

Because this is also an AI-systems contribution, record:

- GPU model,
- CPU model,
- RAM,
- CUDA version,
- PyTorch version,
- precision,
- batch size,
- inference compilation settings,
- memory bandwidth context,
- profiler traces.

Use:

- PyTorch Profiler,
- Nsight Systems,
- Nsight Compute where kernel-level analysis is needed.

Measure whether GeoReuse changes:

- kernel launch count,
- GEMM sizes,
- attention compute,
- memory traffic,
- CPU–GPU synchronization.

A speedup claim should explain **why the GPU became faster**, not only that wall-clock time decreased.

---

# 43. Publication targets

## 43.1 ICRA — strongest natural robotics target

**ICORE 2026 rank:** A*

Best fit if the final paper emphasizes:

- VLA deployment,
- embodied closed-loop inference,
- manipulation,
- real-robot validation,
- task success + systems performance.

For a strong ICRA submission, include:

- multiple manipulation benchmarks,
- at least one physical robot setting,
- realistic camera motion,
- clear robotics significance.

---

## 43.2 CVPR — strong A* target under a cross-view/vision framing

**ICORE 2026 rank:** A*

Best fit if the paper emphasizes:

- cross-view visual representation reuse,
- geometry,
- 3D correspondence,
- viewpoint robustness,
- efficient vision for Physical AI.

For CVPR, strengthen:

- representation analysis,
- multiple visual/VLA backbones,
- visual correspondence comparisons,
- large and rigorous cross-view experiments.

---

## 43.3 NeurIPS — A* if the method becomes broadly general

**ICORE 2026 rank:** A*

Best fit if the contribution generalizes from one robotics runtime into a broader principle such as:

> geometry-conditioned computational reuse for streaming multimodal transformers.

NeurIPS would benefit from:

- general algorithmic framing,
- multiple architectures,
- broader tasks,
- stronger learning/systems analysis.

---

## 43.4 CoRL

Scientifically very relevant to the topic, but **ICORE 2026 currently lists CoRL as unranked**, so it does not satisfy an explicit “A* by ICORE” requirement.

---

# 44. Venue strategy

Do not decide the venue solely from the idea.

Decide from the strongest final evidence.

### If the strongest result is:
**robotics + real hardware + closed-loop manipulation**
→ target **ICRA**

### If the strongest result is:
**cross-view geometry + efficient visual representation**
→ target **CVPR**

### If the strongest result is:
**general cross-view cache transport across multimodal transformer families**
→ target **NeurIPS**

The system should be built so all three framings remain possible.

---

# 45. Proposed final title variants

### Systems/robotics
**GeoReuse-VLA: Geometry-Addressed Neural State Reuse for Efficient Vision-Language-Action Inference**

### Stronger cross-view wording
**GeoReuse-VLA: SE(3)-Aligned Cross-View Neural Caching for Vision-Language-Action Models**

### Cache-coherence emphasis
**GeoReuse-VLA: Physical Cache Coherence for Cross-View VLA Inference**

### More conference-paper style
**The World Moved in the Image, Not in 3D: Geometry-Aligned Neural Reuse for Efficient VLA Inference**

The safest current working title is:

> **GeoReuse-VLA: SE(3)-Aligned Cross-View Neural Caching with Physical Cache Coherence for Efficient Vision-Language-Action Inference**

---

# 46. Proposed abstract — publication-grade version

Vision-Language-Action (VLA) policies operate in closed loop, repeatedly processing visual observations whose physical content often persists across control steps. Recent inference accelerators exploit this redundancy through temporal token caching, pruning, learned saliency, depth-guided compression, or cross-execution state reuse. However, these mechanisms do not directly address a fundamental property of embodied perception: ego-motion can move the same physical scene region across image-token positions even when the world itself is unchanged. We investigate **cross-view neural-state reuse** for VLA inference and propose **GeoReuse-VLA**, a geometry-addressed caching runtime that associates reusable neural states with persistent 3D scene regions rather than only prior image coordinates. Depth, camera calibration, and SE(3) pose establish candidate correspondence across viewpoints, while layer-specific position transport enables valid states to be inserted at current token positions. Because persistent caches can become stale when the world changes, GeoReuse-VLA introduces a physical cache-coherence mechanism using depth/visibility residuals, ego-motion-compensated scene motion, and robot swept-volume interaction risk to selectively invalidate affected regions. We further characterize the layer-wise cross-view reuse frontier of VLA representations and account explicitly for geometry, lookup, state-transfer, and validation overhead. We plan to evaluate GeoReuse-VLA across multiple VLA backbones and manipulation benchmarks under controlled camera motion, occlusion, physical interaction, sensor noise, and real-robot deployment. Our central hypothesis is that physical 3D correspondence provides a more stable addressing mechanism for reusable neural computation under ego-motion, and that explicit physical coherence can convert that additional reuse into lower end-to-end latency without sacrificing closed-loop task performance.

---

# 47. Simple explanation

A robot looks at a table and computes a large neural representation.

Then its wrist camera moves five centimeters.

The table appears at different pixels, but it is still the same table.

Most systems think in observations:

> “new image → run the model again.”

GeoReuse-VLA asks:

> “Which parts of this new image are actually parts of the physical world I already computed?”

Depth and camera pose tell us where the pixels live in 3D.

If an old scene region is still present and unchanged, its expensive neural state becomes a candidate for reuse.

If the robot touched that region, an object moved independently, or depth says something is now occluding it, the cache entry is invalidated and recomputed.

So the short version is:

> **Do not cache pixels. Cache reusable computation attached to the physical world — and maintain it like a coherent systems cache.**

---

# 48. One-slide version

```text
PROBLEM
VLA recomputes persistent visual content at every control step.

EXISTING
Temporal / learned / action-aware caches exploit repeated frames,
but viewpoint motion changes where the same physical region appears.

OUR IDEA
GeoReuse-VLA

RGB-D + Pose
     ↓
SE(3) world correspondence
     ↓
Geometry-addressed neural cache
     ↓
Physical coherence:
depth + residual motion + robot interaction
     ↓
Position/layer-aware state transport
     ↓
Selective recomputation
     ↓
Lower VLA latency with bounded task-quality loss
```

---

# 49. Immediate next technical actions

1. **Set up VLA-Cache + OpenVLA/OFT baseline.**
2. **Build camera-motion sweep benchmark.**
3. **Run the kill study.**
4. **Measure oracle world-correspondence reuse.**
5. **Profile which visual / multimodal layers dominate time.**
6. **Implement geometry-addressed cache at the safest high-value layer.**
7. **Add depth/occlusion validation.**
8. **Add ego-motion-compensated residual motion.**
9. **Add swept-volume interaction invalidation.**
10. **Only then move to deeper KV transport and GPU/CPU hierarchy.**
11. **Keep the adapter API multi-backbone from the first commit.**
12. **Keep full profiling/logging enabled from the first experiment.**

---

# 50. Final research thesis

The project should be judged by this thesis:

\[
\boxed{
\begin{aligned}
&\text{Embodied observations change faster in image coordinates}\\
&\text{than the physical world changes in 3D.}\\[3pt]
&\text{Therefore, physical correspondence can be used as a}\\
&\text{stable address for reusable neural computation.}\\[3pt]
&\text{To make this useful in real robots, the cache must also}\\
&\text{maintain coherence under occlusion, motion, and interaction.}
\end{aligned}
}
\]

That is the final scientific identity of **GeoReuse-VLA**.

---

# References / novelty audit

1. **VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching.** NeurIPS 2025.  
   https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html

2. **EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models.** NeurIPS 2025.  
   https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a2ef31a1e45908901adc0ca853a8faf-Abstract-Conference.html

3. **Action-aware Dynamic Pruning for Efficient Vision-Language-Action Manipulation.** ICLR 2026.  
   https://arxiv.org/abs/2509.22093

4. **SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration.** ICLR 2026.  
   https://proceedings.iclr.cc/paper_files/paper/2026/hash/4072543747a14bbed76284cf2c04b9e9-Abstract-Conference.html

5. **Learning to Accelerate Vision-Language-Action Models through Adaptive Visual Token Caching.** 2026.  
   https://arxiv.org/abs/2602.00686

6. **DepthCache: Depth-Guided Training-Free Visual Token Merging for Vision-Language-Action Model Inference.** 2026.  
   https://arxiv.org/abs/2603.10469

7. **rMuscle: Robotic Muscle Memory for Efficient Vision-Language-Action Model Inference.** 2026.  
   https://arxiv.org/abs/2609.19104

8. **GeomVLA: Unifying Scene, Motion, and Action in 3D.** CoRL 2026.  
   https://arxiv.org/abs/2609.13812

9. **WorldKV: Efficient World Memory with World Retrieval and Compression.** 2026.  
   https://arxiv.org/abs/2605.22718

10. **Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse.** 2026.  
    https://arxiv.org/abs/2606.23581

11. **WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching.** ICML 2026.  
    https://arxiv.org/abs/2603.06331

12. **Neural Volumetric Memory for Visual Locomotion Control.** 2023.  
    https://arxiv.org/abs/2304.01201

13. **RAVEN: End-to-end Equivariant Robot Learning with RGB Cameras.** ICLR 2026.  
    https://proceedings.iclr.cc/paper_files/paper/2026/hash/e161c856cc5c0e60dd447d45ff33c447-Abstract-Conference.html

14. **OpenVLA: An Open-Source Vision-Language-Action Model.**  
    https://proceedings.mlr.press/v270/kim25c.html

15. **GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation.** CVPR 2026.  
    https://openaccess.thecvf.com/content/CVPR2026/html/Qian_GeoPredict_Leveraging_Predictive_Kinematics_and_3D_Gaussian_Geometry_for_Precise_CVPR_2026_paper.html

16. **GST-VLA: Structured Gaussian Spatial Tokens for 3D Depth-Aware Vision-Language-Action Models.** 2026.  
    https://arxiv.org/abs/2603.09079

---

## Venue-ranking note

As of the ICORE 2026 portal:

- **ICRA — A\***
- **CVPR — A\***
- **NeurIPS — A\***
- **CoRL — currently unranked in ICORE 2026**

Ranking source:  
https://portal.core.edu.au/conf-ranks/

---

## Final caution

The field is moving extremely fast. Several directly relevant papers — including **rMuscle** and **GeomVLA** — appeared in September 2026. Therefore:

> **Do not freeze a “first” claim now. Freeze the problem, mechanism, evaluation, and contribution boundary. Re-run the novelty audit immediately before paper submission.**

