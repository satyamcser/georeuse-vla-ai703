# GeoReuse-VLA Research Idea and Related Work Explainer

**Created:** 2 October 2026  
**Purpose:** beginner-friendly but detailed explanation of the GeoReuse-VLA research idea, the papers around it, the exact gap, what we have achieved so far, and what still remains.  
**Source documents:** `GeoReuse-VLA_Final_Research_Specification.md`, `GeoReuse-VLA_Working_Implementation_Specification.md`, `context.md`, plus the linked paper pages in the bibliography.  
**Important status note:** as of this document, no GeoReuse GPU job is currently running. The last planned GPU timing rerun was paused because GPU occupancy changed.

---

# 1. One-sentence version

GeoReuse-VLA tries to make Vision-Language-Action robot policies faster by reusing neural computation for the **same physical 3D scene region**, even when camera motion moves that region to a different image-token position, while rejecting reuse when robot interaction, occlusion, depth inconsistency, or motion makes the cached state unsafe.

Short version:

```text
Do not cache only "image token 31".
Cache "the physical cup/table/bowl region in 3D",
then remap it when the camera moves.
```

---

# 2. The field in plain language

## 2.1 What is a Vision-Language-Action model?

A Vision-Language-Action model, or VLA, is a robot policy that takes:

- an image or multiple camera images,
- a language instruction,
- sometimes robot state such as joint position or gripper state,

and predicts an action for the robot.

Example:

```text
Observation:
  camera image of table
Instruction:
  "put the black bowl on the plate"
Robot state:
  current gripper pose

VLA output:
  move delta, gripper command, or action chunk
```

In closed-loop manipulation, this happens repeatedly:

```text
observation_t -> policy -> action_t -> observation_t+1 -> policy -> action_t+1
```

The robot does not call the model once. It calls the model many times during one task. That makes VLA inference a systems problem, not only a policy-learning problem.

## 2.2 Why inference speed matters

Large VLA models are expensive. They repeatedly encode visual tokens and run transformer layers. In robotics, latency affects:

- how fast the robot can react,
- how smooth the control loop is,
- whether the robot misses short-lived contact/pose opportunities,
- whether the system can run on available hardware,
- whether the policy can be used outside a lab setup.

So the field has many methods that try to avoid redundant computation.

The key observation is simple:

```text
Most of the scene does not change much between two adjacent robot-control steps.
```

The table is still there. The cabinet is still there. Many background objects are still there. Even the target object may remain the same physical object across frames.

The hard part is deciding **what counts as the same thing**.

---

# 3. The core problem GeoReuse-VLA targets

## 3.1 Image tokens are unstable under camera motion

Most VLA vision encoders split an image into patches/tokens.

Imagine a cup.

```text
Frame t:
  cup appears at image token 31

Frame t+1:
  camera moved slightly
  same physical cup now appears at image token 7
```

The physical cup did not move, but its image-token coordinate changed.

A cache that mainly thinks in image-token positions may see:

```text
token 31 at t != token 7 at t+1
```

That can cause two failures:

1. **False miss:** the same physical region is not reused because it moved to another token.
2. **False reuse:** the same token position is reused even though the physical region there changed.

GeoReuse-VLA says the stable identity should be:

```text
physical 3D region in the scene
```

not merely:

```text
same token index in the image
```

## 3.2 Why this is especially important for robot cameras

In robot manipulation, camera motion can be large relative to the workspace:

- wrist camera moves with the end effector,
- third-person camera may see robot/object occlusion,
- the arm changes what is visible,
- objects are manipulated and may be occluded or moved,
- the same object can disappear and reappear.

So temporal similarity alone is fragile. A patch may look static in image space while its physical meaning changed, or a physical object may move across many patch positions while remaining a valid reuse candidate.

---

# 4. GeoReuse-VLA intuition

## 4.1 The basic loop

GeoReuse-VLA uses geometry to connect tokens across time.

```text
image token at time t
  -> use depth + camera pose
  -> recover approximate 3D world point
  -> store neural state under that physical address
  -> at time t+1, project/lookup the same 3D region
  -> if still valid, reuse or transport neural state
```

This creates a different kind of cache key.

Traditional token cache:

```text
cache key ~= image token position
```

GeoReuse cache:

```text
cache key ~= physical 3D scene region + validity metadata
```

## 4.2 A concrete example

Suppose the model computes useful intermediate transformer states for a table corner, a bowl, and a plate.

At time `t`:

```text
bowl -> token 42
plate -> token 57
table edge -> token 73
```

At time `t+1`, the camera shifts:

```text
bowl -> token 31
plate -> token 49
table edge -> token 88
```

A naive image-token cache may fail because the token ids changed.

GeoReuse tries to say:

```text
token 42 at t and token 31 at t+1 correspond to the same physical bowl region
therefore, token 42's cached state can be transported to token 31
```

But it must also ask:

```text
Did the robot touch it?
Is it occluded?
Did depth disagree?
Did the object move independently?
Is the wrist-camera view too risky?
```

If the answer is risky, recompute instead of reuse.

---

# 5. The exact research question

The main research question is:

> Can reusable neural computation in VLA inference be indexed by persistent 3D scene correspondence, transported across image-token positions under SE(3) ego-motion, and kept coherent under physical interaction?

That has six sub-questions:

1. **Characterization:** how quickly do existing VLA caches lose useful reuse as camera motion increases?
2. **Representation:** which intermediate VLA states remain reusable across geometrically corresponding views?
3. **Position transport:** if a reusable state moves from sequence position `m` to `n`, what correction is needed?
4. **Coherence:** how do we detect when a cached physical region became stale?
5. **Systems efficiency:** does saved neural compute exceed the overhead of geometry, lookup, validation, data movement, and merge?
6. **Generality:** does this hold across models, simulators, tasks, camera settings, and real sensing noise?

---

# 6. What GeoReuse-VLA is not claiming

This matters a lot for novelty.

We should **not** claim:

- first VLA cache,
- first VLA acceleration method,
- first depth-aware VLA method,
- first action-aware efficient VLA,
- first 3D representation for VLA,
- first position-independent KV reuse,
- first robotic memory system,
- first historical KV retrieval system.

Those would be weak or false claims because nearby papers already exist.

The stronger and more defensible claim is:

> GeoReuse-VLA is a VLA inference runtime where cached neural computation is addressed by persistent 3D scene correspondence, explicitly remapped across image-token positions under SE(3) camera motion, and protected by region-level physical cache-coherence checks under robot interaction.

The clean phrase is:

```text
cross-view computational reuse for embodied inference
```

---

# 7. Related work, paper by paper

This section explains the relevant papers as if you are new to the field, then states the gap each leaves for GeoReuse-VLA.

## 7.1 VLA-Cache

**Paper:** [VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html), NeurIPS 2025.

**What it does:** VLA-Cache accelerates VLA inference by reusing cached key/value states for visual tokens that appear static across adjacent frames. It also recomputes task-relevant tokens to protect action quality and adapts reuse across layers.

**Why it is strong:** it is directly about VLA inference acceleration and is our main baseline. It reports speedups and control-frequency gains while keeping task success close to full inference.

**Gap for us:** its reuse is not explicitly addressed by persistent 3D world regions. If the camera moves, the same physical object can move to a different token position. GeoReuse targets that exact fragmentation.

**How GeoReuse relates:** GeoReuse starts from VLA-Cache as a strong baseline and adds geometry-aware filtering, transport, and coherence. The project must never frame itself as merely "VLA-Cache plus depth"; the difference is physical-region addressing and cache coherence.

## 7.2 EfficientVLA

**Paper:** [EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a2ef31a1e45908901adc0ca853a8faf-Abstract-Conference.html), NeurIPS 2025.

**What it does:** EfficientVLA attacks several redundancies in VLA inference: language-layer pruning, visual token selection, and caching intermediate features in a diffusion-style action head.

**Why it is strong:** it is broad and systems-oriented. It says VLA efficiency is not one bottleneck; there are multiple redundant parts of the pipeline.

**Gap for us:** it does not make persistent 3D scene correspondence the identity of reusable computation. It is about pruning/selecting/compressing compute, not remapping cached neural states across camera viewpoint changes.

**How GeoReuse relates:** GeoReuse is narrower but deeper on one issue: when physical content persists but image-token location changes, how should computation be reused safely?

## 7.3 ADP: Action-aware Dynamic Pruning

**Paper:** [Action-aware Dynamic Pruning for Efficient Vision-Language-Action Manipulation](https://arxiv.org/abs/2509.22093), arXiv 2025 / ICLR 2026-era work.

**What it does:** ADP observes that visual-token redundancy depends on the manipulation stage. During coarse movement, the policy can often prune more. During fine manipulation, it should retain more visual detail. It uses action dynamics to adapt token retention.

**Why it is strong:** it ties efficiency to robot behavior, not only image similarity.

**Gap for us:** ADP uses action dynamics to decide how much visual information to keep. It does not identify reusable computation by physical 3D scene region or transport K/V states from old token positions to new token positions.

**How GeoReuse relates:** our cache-coherence system can use action risk, but action risk is one signal inside a physical cache protocol. The main identity is still the physical 3D region.

## 7.4 SP-VLA

**Paper:** [SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4072543747a14bbed76284cf2c04b9e9-Abstract-Conference.html), ICLR 2026.

**What it does:** SP-VLA combines model scheduling and token pruning. The idea is to allocate different amounts of computation depending on the situation.

**Why it is strong:** it treats efficient VLA inference as a scheduling problem, not just a static compression problem.

**Gap for us:** scheduling and pruning are not the same as geometry-addressed cross-view state reuse. SP-VLA does not solve the question "this old token state belongs to the same physical object now visible at a different token."

**How GeoReuse relates:** GeoReuse could eventually use a scheduler too, but the novel unit being scheduled is geometry-validated physical reuse.

## 7.5 LAC: Learned/adaptive visual token caching

**Paper:** [Learning to Accelerate Vision-Language-Action Models through Adaptive Visual Token Caching](https://arxiv.org/abs/2602.00686), arXiv 2026.

**What it does:** LAC learns modules that decide which tokens to reuse and how many tokens to reuse, instead of relying only on static or heuristic caching policies.

**Why it is strong:** it makes cache allocation task-aware and trainable.

**Gap for us:** learned token reuse can still be based mainly on image/task signals. GeoReuse asks for a more physically grounded address: depth + pose + 3D correspondence + validity checks.

**How GeoReuse relates:** a learned policy could later be added to GeoReuse, but only after the deterministic geometry/coherence behavior is understood. Our current plan intentionally starts with interpretable thresholds.

## 7.6 DepthCache

**Paper:** [DepthCache: Depth-Guided Training-Free Visual Token Merging for Vision-Language-Action Model Inference](https://arxiv.org/abs/2603.10469), arXiv 2026.

**What it does:** DepthCache uses depth as a structural prior for token merging and compression. It can preserve near-field workspace detail and compress distant/background regions more aggressively.

**Why it is strong:** it directly brings depth into VLA efficiency and reports results across multiple VLA architectures.

**Gap for us:** DepthCache uses depth to guide compression. GeoReuse uses 3D geometry as an address for cache lookup and cross-view transport. Those are different mechanisms.

**How GeoReuse relates:** DepthCache strengthens the argument that geometry/depth matters for efficient VLA inference. But GeoReuse is not simply depth-based merging; it is persistent physical correspondence and neural-state transport.

## 7.7 rMuscle

**Paper:** [rMuscle: Robotic Muscle Memory for Efficient Vision-Language-Action Model Inference](https://arxiv.org/abs/2609.19104), arXiv 2026.

**What it does:** rMuscle reuses internal states across repeated or similar robot executions. It frames the robot as having a kind of computational "muscle memory."

**Why it is strong:** it is directly about robotic reuse and internal-state reuse, so it is close to our territory.

**Gap for us:** rMuscle targets reuse across repeated executions or workload/task similarity. GeoReuse targets viewpoint-induced fragmentation inside closed-loop VLA inference, where the same physical region moves to different image-token positions.

**How GeoReuse relates:** we must be careful not to claim first internal-state reuse for robots. Our distinction is SE(3)-aligned physical-region addressing and cache coherence under interaction.

## 7.8 GeomVLA

**Paper:** [GeomVLA: Unifying Scene, Motion, and Action in 3D](https://arxiv.org/abs/2609.13812), CoRL 2026-era work.

**What it does:** GeomVLA argues that 3D geometry is valuable for VLA reasoning by using unified scene, motion, and action representations.

**Why it is strong:** it supports the broad principle that manipulation policies benefit from 3D structure.

**Gap for us:** GeomVLA is about policy representation/quality. GeoReuse is a systems runtime for computation reuse. We are not saying "3D helps policies" in general; we are saying "3D correspondence can be the cache address for reusable neural computation."

**How GeoReuse relates:** GeomVLA is adjacent and supportive but not identical. Our contribution is efficiency/runtime/coherence, not only geometric policy modeling.

## 7.9 WorldKV

**Paper:** [WorldKV: Efficient World Memory with World Retrieval and Compression](https://arxiv.org/abs/2605.22718), arXiv 2026.

**What it does:** WorldKV stores and retrieves historical KV chunks for action-conditioned video world models, using camera/action correspondence and compression.

**Why it is strong:** it is very close conceptually because it uses camera/action correspondence for KV retrieval.

**Gap for us:** WorldKV targets autoregressive video/world-model generation, not closed-loop VLA manipulation. Its memory unit and evaluation goal are different. GeoReuse targets VLA policy inference, task success, manipulation interaction, and region-level physical cache coherence.

**How GeoReuse relates:** WorldKV prevents us from claiming "first camera/action-based historical KV retrieval." Our contribution has to be specifically VLA closed-loop cross-view reuse with physical coherence.

## 7.10 Kamera

**Paper:** [Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse](https://arxiv.org/abs/2606.23581), arXiv 2026.

**What it does:** Kamera studies how to move multimodal KV cache chunks across sequence positions. It uses positional re-rotation and a conditioning repair patch to restore information lost by naive position-independent reuse.

**Why it is strong:** it directly addresses a technical issue we also face: if K/V state was computed at one sequence position, can it be reused at another?

**Gap for us:** Kamera is not a robotics-specific physical scene correspondence system. It does not use robot camera pose, depth, object interaction, or region-level physical cache coherence.

**How GeoReuse relates:** Kamera-like re-rotation or repair may become a component in our position transport layer. But our novelty is not "KV can be moved"; it is "which physical region should the moved KV correspond to, and when is it physically safe to reuse?"

## 7.11 WorldCache

**Paper:** [WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching](https://arxiv.org/abs/2603.06331), ICML 2026.

**What it does:** WorldCache accelerates world models by predicting/skipping heterogeneous tokens, using dynamics of generated worlds.

**Why it is strong:** it shows token caching is important beyond VLA models.

**Gap for us:** it is not a VLA manipulation cache and does not address cross-view physical-region reuse in a robot control loop.

**How GeoReuse relates:** it supports the broader trend that token caching matters, but it is not the same problem.

## 7.12 OpenVLA / OpenVLA-OFT

**Paper:** [OpenVLA: An Open-Source Vision-Language-Action Model](https://proceedings.mlr.press/v270/kim25c.html).

**What it does:** OpenVLA is an open VLA model family. OpenVLA-OFT is an optimized/fine-tuned path used by current LIBERO/VLA-Cache experiments.

**Why it matters for us:** it gives us a strong, public, reproducible backbone and connects directly to official VLA-Cache integration.

**How GeoReuse relates:** OpenVLA-OFT is our first main implementation target because the baseline stack exists and can be reproduced on the lab GPU server.

## 7.13 Other geometric robotics papers

The original spec also mentions Neural Volumetric Memory, RAVEN, GeoPredict, and GST-VLA.

Their shared lesson:

```text
Geometry, 3D structure, equivariance, kinematics, and spatial tokens matter in robotics.
```

But our target is different:

```text
Use geometry to safely reuse neural computation at inference time.
```

So these papers support the motivation but do not erase the systems novelty.

---

# 8. The exact novelty boundary

GeoReuse-VLA sits at the intersection of:

1. VLA inference acceleration,
2. temporal/token caching,
3. 3D camera geometry,
4. KV/neural-state transport,
5. robot interaction-aware cache coherence.

Many papers cover one or two of these. The novelty is the coupled runtime:

```text
physical 3D correspondence
  -> candidate reusable neural state
  -> position transport across token locations
  -> physical coherence check
  -> reuse or recompute
```

The strongest novelty phrase:

> Geometry-addressed, SE(3)-aligned cross-view neural-state reuse for VLA inference, with explicit physical cache coherence under robot interaction.

The weakest phrase to avoid:

> VLA-Cache plus depth.

Why that weak phrase is wrong:

- depth alone is not enough;
- the cache identity is persistent 3D correspondence;
- the runtime transports neural state across token positions;
- the system must maintain coherence under occlusion and robot action;
- final success depends on wall-clock savings after all overheads.

---

# 9. System modules

GeoReuse-VLA has six conceptual modules.

## 9.1 Observation adapter

Takes simulator or real-robot observations and extracts:

- RGB images,
- depth images if available,
- camera intrinsics,
- camera extrinsics / SE(3) pose,
- robot state,
- action history,
- model-specific token grids.

The adapter should hide simulator/model quirks so the cache logic is not hard-coded to one model.

## 9.2 SE(3) correspondence engine

Maps image tokens to 3D points and matches them across frames.

Basic idea:

```text
token center pixel + depth + camera intrinsics -> camera-frame 3D point
camera-frame 3D point + camera pose -> world-frame 3D point
world-frame point at t -> corresponding image/token at t+1
```

This is where ego-motion is separated from physical scene change.

## 9.3 Neural state store

Stores reusable neural states, such as:

- visual features,
- K/V cache tensors,
- layer-specific states,
- token ids,
- metadata about where/when the state was computed.

A cache entry is not just a tensor. It needs:

```text
world anchor
view direction
token position
layer/state type
confidence
last refresh time
coherence state
interaction risk
```

## 9.4 Position transport layer

Moves cached neural state from old token position to current token position.

For example:

```text
source token at old frame: 42
target token at new frame: 31
copy/repair/rebase cached K/V state from source slot to target slot
```

For transformer K/V states, this is nontrivial because positional encoding affects keys. RoPE-style position correction may be needed, and deeper layers may contain contextual information that is not cleanly movable.

That is why the project includes layer-frontier experiments.

## 9.5 Physical cache-coherence engine

Decides whether a cache entry is still safe.

Important signals:

- depth consistency,
- visibility and occlusion,
- residual motion beyond ego-motion,
- robot swept-volume or contact risk,
- wrist-camera risk,
- age/confidence,
- task relevance.

The philosophy:

```text
Geometry proposes reuse.
Coherence authorizes reuse.
```

## 9.6 Reuse scheduler and runtime profiler

Controls when to reuse, transport, recompute, or fallback.

It must measure:

- model inference time,
- geometry capture time,
- correspondence time,
- geometry join time,
- KV transport time,
- trace/logging overhead,
- total step latency,
- success rate,
- action divergence,
- memory use.

The final proof must be wall-clock, not only theoretical FLOPs.

---

# 10. What we have achieved so far

## 10.1 Stage 0: premise validation is complete

Stage 0 asked:

```text
Is there really a viewpoint-motion problem that geometry can help with?
```

The answer so far is yes.

Completed:

- local and server workspaces established;
- lab GPU server environment created under `/rhome/satyam/projects/georeuse-vla`;
- OpenVLA-OFT and official VLA-Cache baseline environment reproduced;
- LIBERO reset/render pipeline works;
- calibrated RGB-D export works;
- camera intrinsics/extrinsics and metric-depth conversion work;
- camera perturbation and correspondence sweeps work;
- synthetic ego-motion and coherence stress tests exist;
- paired full-inference/VLA-Cache smoke runs passed;
- bounded multi-task/multi-seed baseline subset passed.

Key Stage 0 result:

```text
direct shifted-frame instrumentation shows geometry-safe precision drops to about 39%
at 0.03-0.05 m camera shift, even when official static selection remains above 53%.
```

Interpretation:

```text
Image-token/static similarity is not enough authority under viewpoint motion.
```

That validates the core premise.

## 10.2 Stage 1: runtime bridge and geometry-aware filtering

We implemented same-frame geometry tracing inside VLA-Cache/OpenVLA-OFT rollouts.

First direct same-frame result:

```text
primary stream:
  keep 95.73%
  transport 0.00%
  recompute 4.27%

wrist stream:
  keep 51.05%
  transport 49.28%
  recompute 48.95%
```

Interpretation:

```text
The wrist camera is where cross-view transport matters most.
```

That is intuitive because wrist-camera ego-motion is stronger.

## 10.3 Runtime modes implemented

We implemented progressively stronger runtime modes:

1. `same-token-filter`
   - Keeps only geometry-safe same-token reuse.
   - Very conservative.

2. `transport-target-filter`
   - Allows valid moved physical regions to reuse target token ids.
   - Recovers some wrist reuse.

3. `kv-transport-target-filter`
   - Explicitly moves previous-frame DynamicCache K/V states from source token slots to current target token slots.

4. `kv-transport-inline-filter`
   - Stages KV moves inside the existing VLA-Cache pass to avoid duplicate selection work.

5. `kv-transport-inline-filter` with `--kv-transport-start-layer 2`
   - Skips copying layers before the first pruning point because they recompute visual tokens anyway.

6. Dynamic wrist-risk modes:
   - `transport-target-filter-dynamic-wrist-risk`
   - `kv-transport-inline-filter-dynamic-wrist-risk`

## 10.4 Explicit KV transport proof

We implemented real source-to-target cache-state movement:

```text
source token slot from previous frame
  -> copied across cache layers
  -> target token slot in current frame
```

In early smoke evidence:

```text
KV transport records: 9
requested/applied moves per cached query: 29.67
cache layers touched: 32 initially, then 30 with start_layer_idx = 2
cache sequence length: about 605
```

This matters because it moves us beyond "masking tokens." We now have actual neural-state relocation.

## 10.5 Full LIBERO-Spatial comparison and failure diagnosis

First full LIBERO-Spatial comparison:

```text
official VLA-Cache: 30/30
GeoReuse transport-target masking: 27/30
GeoReuse pruning-aware KV transport: 27/30
```

All failures were task 9:

```text
black bowl on wooden cabinet -> plate
```

This was good scientifically because it exposed a real failure mode.

Diagnostic findings:

- failure was shared by transport-target and KV modes;
- therefore explicit KV relocation was not the main fault;
- same-token filter also failed task 9;
- wrist fallback recovered task 9 to `3/3`;
- full-suite wrist fallback recovered `30/30`.

Interpretation:

```text
The issue was wrist-stream over-filtering / reuse-policy risk,
not the existence of KV transport itself.
```

## 10.6 Dynamic wrist-risk policy

We implemented an interpretable per-query risk policy for the wrist stream.

The idea:

```text
If wrist geometry looks risky, fall back to official VLA-Cache wrist behavior.
Keep primary GeoReuse active.
```

Strict dynamic thresholds recovered:

```text
task 9: 3/3
full LIBERO-Spatial: 30/30
```

Full-suite transport-target dynamic wrist-risk:

```text
success: 30/30
mean step time: 217.79 ms
primary reuse: 30.91%
wrist reuse: 32.33%
primary GeoReuse used: 375/375 primary records
wrist GeoReuse allowed: 24/375 wrist records
wrist fallback used: 351/375 wrist records
```

Full-suite KV dynamic wrist-risk:

```text
success: 30/30
mean step time: 187.55 ms
primary reuse: 30.84%
wrist reuse: 32.43%
primary GeoReuse used: 375/375 primary records
wrist GeoReuse allowed: 21/375 wrist records
wrist fallback used: 354/375 wrist records
KV transport records: 21
mean requested/applied KV moves: 25.86
start layer: 2
copied layers: 30
mean sequence length: 602
```

Why this is significant:

```text
The system did not simply chase more reuse.
It learned to be conservative in physically risky wrist-camera cases,
while preserving full task success.
```

This is directly aligned with physical cache coherence.

## 10.7 Profiling and optimization work

We added trace-off and timing controls:

- selection trace can be disabled;
- geometry trace can be full/summary/none;
- timing trace can record per-query buckets.

Mixed-subset timing profile:

```text
scope: LIBERO-Spatial tasks 0,1,2,9
seeds: 7,11,13
trials: 1 per task/seed
mode: kv-transport-inline-filter-dynamic-wrist-risk
result: 12/12 success
mean step time: 263.84 ms
primary reuse: 30.68%
wrist reuse: 31.46%
timing records: 159
KV transport records: 9
```

Timing buckets before batched capture:

```text
frame capture: 9.49 ms/query
geometry join: 2.28 ms/query
correspondence: 1.80 ms/query
KV staging: 0.66 ms/query
wrist-risk decision: 0.11 ms/query
```

Then we optimized calibrated frame capture:

```text
frame capture: 9.49 -> 4.37 ms/query
before_get_action_ms: 11.82 -> 6.23 ms/query
mixed-subset step time: 263.84 -> 250.14 ms
success: 12/12
```

Important caution:

```text
These are shared-GPU measurements, not final latency claims.
```

Then we implemented a CPU-side correspondence optimization:

- cached token-center grids,
- avoided constructing inverse SE3 objects in projection,
- reused projection results for token assignment and depth visibility,
- validated with `28 passed`.

This optimization has not yet been GPU-profiled because we paused the rerun when GPU occupancy changed.

---

# 11. Why our current results matter

Our current results are not the final paper claim yet. But they are already meaningful because the work has crossed several important research thresholds.

## 11.1 We have reproduced a strong baseline

This prevents the project from being a toy comparison. Official VLA-Cache is the right baseline because it directly targets VLA inference acceleration.

## 11.2 We validated the premise

We measured that image-token/static selection becomes physically unreliable under small camera shifts. That gives a real reason for GeoReuse to exist.

## 11.3 We implemented the hard bridge

The work is not just analysis. We inserted geometry-aware decisions into OpenVLA-OFT/VLA-Cache rollouts and moved K/V cache states across token positions.

## 11.4 We found and fixed a real failure

The first full-suite GeoReuse modes got `27/30`, not `30/30`.

That was not a disaster; it was useful. We diagnosed:

```text
task-9 failure -> wrist-stream risk -> dynamic wrist policy -> 30/30 recovery
```

This is exactly the kind of evidence an A+ project needs: not only positive numbers, but mechanism and diagnosis.

## 11.5 We preserved task success while using geometry/KV transport

The current strongest result:

```text
kv-transport-inline-filter-dynamic-wrist-risk
full LIBERO-Spatial
30/30 success
explicit KV transport path active
primary GeoReuse active on all primary records
```

That shows the method can be made safe on the first full suite.

---

# 12. What is not proven yet

We should be honest.

The following are **not yet final claims**:

- final end-to-end speedup over official VLA-Cache;
- statistically robust latency advantage;
- generality across OpenPI and GR00T;
- generality across SimplerEnv and RoboTwin;
- full physical coherence under object motion/contact/occlusion;
- real-robot deployment;
- exact layer-wise reuse frontier;
- full RoPE/position-repair story for all cache boundaries.

The current evidence supports:

```text
the premise is valid,
the runtime bridge works,
explicit KV transport works,
dynamic risk gating recovers task success,
first overhead optimizations are working.
```

The final paper-grade claim needs cleaner timing and broader evaluation.

---

# 13. How to explain the novelty in a report

## 13.1 Bad explanation

Avoid:

```text
We add depth to VLA-Cache.
```

That sounds incremental and is not accurate.

## 13.2 Better explanation

Use:

```text
Existing VLA caches reuse computation across nearby frames, but their reusable unit is still mostly tied to image-token/temporal similarity.
GeoReuse-VLA changes the cache address to persistent 3D physical correspondence, then transports neural state across image-token positions and validates it using physical coherence checks.
```

## 13.3 Strongest explanation

Use:

```text
GeoReuse-VLA treats efficient VLA inference as a physical cache-coherence problem.
Depth and camera pose propose which cached neural states correspond to the same world region after SE(3) camera motion.
A coherence policy then rejects stale reuse caused by occlusion, object motion, wrist-camera risk, or robot interaction.
This targets false misses and false reuse modes that temporal token caches cannot reliably distinguish.
```

---

# 14. How the story maps to AI.703 / A+ goals

For a strong AI.703 artifact, the project needs:

1. **Clear research question**
   - We have one: can physical 3D correspondence be the cache address for VLA neural-state reuse?

2. **Strong baselines**
   - Official VLA-Cache is reproduced and used.
   - Full inference baseline exists.

3. **Novel mechanism**
   - Geometry-addressed correspondence.
   - Position/KV transport.
   - Physical risk/coherence gating.

4. **Ablations**
   - same-token filter,
   - transport-target filter,
   - KV transport,
   - pruning-aware transport,
   - wrist fallback,
   - dynamic wrist-risk,
   - trace-on/off and timing controls.

5. **Failure diagnosis**
   - task-9 failure was diagnosed and recovered.

6. **Visual and artifact evidence**
   - SVG visual proofs and JSON/MD reports exist for Stage 0 and Stage 1.

7. **Honest limitations**
   - final latency claim is not yet made.
   - shared-GPU measurements are treated as preliminary.

This is currently well aligned with an A+ trajectory, provided we complete clean profiling and broaden the evaluation.

---

# 15. What remains to finish the research program

## 15.1 Near-term Stage 1 tasks

1. Run the paused GPU timing rerun when a cleaner GPU window exists.
2. Compare correspondence-optimized code against the batched-capture timing baseline.
3. Produce a fair timing table against official VLA-Cache.
4. Add stronger visual proof for token movement and KV transport.
5. Continue reducing geometry/correspondence overhead.

## 15.2 Medium-term technical tasks

1. Layer-wise reuse frontier:
   - which layers can safely reuse transported states?
   - where does contextual error become too high?

2. Physical coherence:
   - depth residual,
   - occlusion checks,
   - robot swept-volume risk,
   - residual motion beyond ego-motion.

3. Position transport:
   - RoPE correction,
   - possible Kamera-inspired repair,
   - layer-specific transport policy.

4. Memory and runtime:
   - GPU/CPU cache hierarchy,
   - async cache update,
   - memory pressure analysis,
   - CUDA/event timing.

## 15.3 Final full-scope tasks

The original scope remains:

- OpenVLA-OFT,
- OpenPI pi0.5,
- NVIDIA GR00T N1.7,
- LIBERO,
- SimplerEnv,
- RoboTwin 2.0,
- robustness to pose/depth noise,
- real RGB-D robot validation if available,
- complete statistical reporting.

This scope should not be reduced because of local compute limitations. The lab GPU server is the authoritative compute lane.

---

# 16. Recommended paper/report structure

## Abstract

State the problem:

```text
VLA inference repeatedly processes redundant visual observations, but temporal token caches can fragment under camera ego-motion.
```

State the method:

```text
GeoReuse-VLA indexes cached neural states by 3D scene correspondence, transports them across token positions, and validates them with physical coherence signals.
```

State current result:

```text
On OpenVLA-OFT/LIBERO-Spatial, dynamic wrist-risk GeoReuse recovers 30/30 success while using explicit geometry/KV transport.
```

Do not overclaim final speedup until clean profiling is finished.

## Introduction

Explain:

- VLA closed-loop redundancy,
- why camera motion breaks image-token cache identity,
- why physical correspondence is a better reuse key,
- why robot interaction requires cache coherence.

## Related Work

Group papers into:

1. VLA caching and acceleration: VLA-Cache, EfficientVLA, LAC, ADP, SP-VLA, DepthCache.
2. Geometry-aware VLA/robot learning: GeomVLA, GeoPredict, GST-VLA, RAVEN.
3. KV/memory reuse: Kamera, WorldKV, WorldCache, rMuscle.
4. Base models and benchmarks: OpenVLA, OpenPI, GR00T, LIBERO, SimplerEnv, RoboTwin.

## Method

Describe:

- token-to-world projection,
- world-space cache entries,
- candidate retrieval,
- coherence gating,
- position/KV transport,
- scheduler and fallback policy.

## Experiments

Include:

- Stage 0 ego-motion fragmentation,
- official VLA-Cache reproduction,
- same-token vs transport vs KV transport,
- dynamic wrist-risk ablation,
- timing breakdown,
- layer frontier,
- robustness.

## Results

Current result table should separate:

- success quality,
- reuse rates,
- KV transport counts,
- overhead/timing,
- final speed claims.

## Limitations

Be clear:

- final latency not yet claimed,
- shared-GPU timings are preliminary,
- current implementation is OpenVLA-OFT/LIBERO-first,
- physical coherence signals are still being expanded.

---

# 17. Current evidence table

| Evidence item | Status | Meaning |
|---|---:|---|
| OpenVLA-OFT/VLA-Cache baseline environment | Done | Strong baseline path exists |
| Stage 0 camera-motion fragmentation | Done | Physical correspondence is motivated |
| Same-frame RGB-D/camera-pose trace | Done | Direct rollout geometry is available |
| Same-token GeoReuse filter | Done | Conservative runtime bridge works |
| Transport-target filter | Done | Moved-token target reuse is wired |
| Explicit KV transport | Done | Real source-to-target cache movement works |
| Inline KV transport | Done | Duplicate selection overhead reduced |
| Pruning-layer-aware KV transport | Done | Avoids copying pre-pruning layers |
| Full suite initial GeoReuse | 27/30 | Exposed task-9 wrist failure |
| Wrist fallback diagnostic | 30/30 | Failure source isolated |
| Dynamic wrist-risk policy | 30/30 | Interpretable per-query recovery |
| KV dynamic wrist-risk full suite | 30/30 | Strongest current functional result |
| Batched frame capture profiling | Done | Frame capture overhead reduced by 54% |
| Correspondence CPU optimization | Done | CPU tests passed, GPU profiling pending |
| Final clean latency claim | Pending | Needs cleaner GPU window |

---

# 18. Simple mental model

Imagine the VLA has already spent compute understanding a patch of the table.

Without GeoReuse:

```text
camera moves
table patch appears somewhere else
model may compute it again
```

With GeoReuse:

```text
camera moves
geometry says this is the same table patch
coherence says it is still valid
cache state is transported to the new token position
model recomputes only what is unsafe or important
```

That is the whole project in one mental picture.

---

# 19. Bibliography and links

1. [VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html)
2. [EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a2ef31a1e45908901adc0ca853a8faf-Abstract-Conference.html)
3. [Action-aware Dynamic Pruning for Efficient Vision-Language-Action Manipulation](https://arxiv.org/abs/2509.22093)
4. [SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4072543747a14bbed76284cf2c04b9e9-Abstract-Conference.html)
5. [Learning to Accelerate Vision-Language-Action Models through Adaptive Visual Token Caching](https://arxiv.org/abs/2602.00686)
6. [DepthCache: Depth-Guided Training-Free Visual Token Merging for Vision-Language-Action Model Inference](https://arxiv.org/abs/2603.10469)
7. [rMuscle: Robotic Muscle Memory for Efficient Vision-Language-Action Model Inference](https://arxiv.org/abs/2609.19104)
8. [GeomVLA: Unifying Scene, Motion, and Action in 3D](https://arxiv.org/abs/2609.13812)
9. [WorldKV: Efficient World Memory with World Retrieval and Compression](https://arxiv.org/abs/2605.22718)
10. [Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse](https://arxiv.org/abs/2606.23581)
11. [WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching](https://arxiv.org/abs/2603.06331)
12. [OpenVLA: An Open-Source Vision-Language-Action Model](https://proceedings.mlr.press/v270/kim25c.html)

---

# 20. Bottom line

GeoReuse-VLA is novel when framed correctly:

```text
not just caching,
not just depth,
not just pruning,
not just 3D representation,
but geometry-addressed neural-state reuse with physical cache coherence
for closed-loop VLA inference.
```

Our current work has already validated the premise, reproduced the main baseline, implemented real KV transport, found and repaired a full-suite failure mode, and produced the first dynamic-risk result with `30/30` LIBERO-Spatial success.

The next decisive research milestone is a clean latency-quality comparison against official VLA-Cache after the latest overhead optimizations, run during a suitable GPU window without interfering with other users.

---

**Final status (16 December 2026).** The project is complete. Final results, report figures and demos: https://satyamcser.github.io/georeuse-vla-results/ (see also the top-level `README.md`).
