# Dec 7 Q&A prep

These are the questions examiners are most likely to ask, each with a short answer backed by our own numbers. Each answer starts with the honest one-liner. Slide numbers refer to the main deck, `GeoReuse_VLA_Presentation_Dec7_Main.pptx`.

---

**1. Why does VLA-Cache save only 3.3 ms over full inference? The paper reports much more.**

On our setup there is very little to save. In the live run, full inference took 163.1 ms per warmed query and VLA-Cache took 159.8 ms. The paired difference was −3.3 ms, and VLA-Cache was faster in 5 of 6 blocks.

Reuse covers only part of the image: in our traces, VLA-Cache's final reuse was about 35–44% of primary patches per query, and it adds its own selection work. We have not profiled where the rest of the 160 ms goes on this GPU.

We did not reproduce the paper's hardware or settings, so we don't claim our number contradicts it. It only bounds the room on this setup. (Slide 13; `runs/dec7-taskc-matched3-20261205T084057Z`)

**2. Isn't the +12.6 ms just host load?**

Partly, very likely. The host's 1-minute load averaged 87.1 on 64 cores (max 88), so the admission rule (load ≤ 75% of cores) was waived. GeoReuse's geometry runs on the CPU, so contention hurts it most. On an idle host on 3 October the gap was only +2.39 ms (208.36 vs 205.97 ms).

The direction is consistent in both runs, though: GeoReuse was never faster than VLA-Cache on average. That is why it is labelled an engineering run, not certification. (Slide 13)

**3. Why is geometry slower at all?**

Capture and join dominate. On the instrumented 3 October trace, frame capture cost 3.85 ms and the geometry join 2.04 ms per query. Every component optimisation we verified saves about 0.07 ms per query together, about 3% of the +2.39 ms idle gap. Batched copy is real (2.82× at 30 layers), but at the historical move frequency it is worth only 0.031 ms per query. (Slides 5, 6, 9)

**4. Four episodes per case is tiny. How confident is "success held"?**

Per cell, not very, and we say so. One more thing we found: seeds 7, 11 and 13 replay byte-identical rollouts, because the policy is deterministic and LIBERO starts from the same initial state. So each arm and condition has only 4 distinct episodes (tasks 0, 1, 2 and 9), whatever the seed count. The 95% Wilson interval for 4/4 is 51%–100%. The same applies to Task C's 24/24 per arm: 4 distinct episodes repeated for timing.

Pooled, the evidence is stronger. Across the overnight sweep (no shift, 3, 5, 10 and 20 cm, and a 10° yaw), 72 of 72 distinct episodes succeeded (Wilson 95%–100%), and 60 of 60 under a shift (94%–100%). That rules out a large drop on these four tasks. It cannot rule out failures on other tasks or initial states.

The geometry result is firmer: 62% unsafe at 3 cm, 65% at 5 cm, and 100% at 10 cm, 20 cm and 10° yaw. (Slides 11, 12; `runs/dec7-shift-sweep-62-20261206`)

**5. Slide 10 says 4.4% unsafe under natural motion, but the shift control shows 0%. Which is right?**

Both are right, under different frame bookkeeping:
- The 30 September trace used the pinned upstream rollout. It passes the current frame as VLA-Cache's "previous" frame, so VLA-Cache's pixel static test compared each frame with itself and could not see motion. 39 of 157 patches that had moved were reused.
- The 5 December runs use cache-epoch frames, which compare against the frame the cache came from. There VLA-Cache reused 0 of 695 moved patches (0 of 5,343 tokens).

So under natural motion, VLA-Cache's own pixel test already does the job on the static camera.

The caveat: static ids were not logged in either run, so this rests on the upstream source code and the counts. (Footnote on slide 10; `runs/dec7-natural-motion-reconcile-20261205T1400Z`)

**6. The wrist camera is 100% unsafe, even without a shift, yet everything succeeds. Doesn't that make "unsafe" meaningless?**

It shows that "geometry-unsafe" does not mean "harmful to the policy". The wrist camera moves with the arm, so almost no wrist token stays at the same position across queries: 406 of 406 at the first shifted query, and 98.0% (900/918) in the September trace.

VLA-Cache reuses them anyway, and success is 100%. Either the policy is robust to stale wrist features, or those tokens carry little weight for the action. We have not separated those two explanations.

A second point: "unsafe" uses a 3 cm depth tolerance, and under a camera shift most unsafe tokens fail the depth test rather than moving in the image. That test may be conservative for textureless regions. (Slides 10, 11)

**7. Then what would make geometry-aware reuse worthwhile?**

A setting where stale reuse actually costs success, and where reuse saves more than a few milliseconds. Candidates:
- not just larger camera motion: we tried 10 and 20 cm shifts and a 10° yaw, where all of VLA-Cache's primary reuse was geometry-unsafe, and every episode still succeeded
- longer-horizon or contact-rich suites such as LIBERO-Long
- a deployment where the vision encoder or prefill dominates latency

The test is simple: success must drop for VLA-Cache and be recovered by GeoReuse. Until then, the honest claim is "no benefit shown". (Slides 12, 14)

**8. The freshness rule (30.2% lower value error) was designed and tested on the same episode. Isn't that overfitting?**

Yes, that is a fair criticism. The earlier age audit that motivated the rule used the same LIBERO-Spatial task 0, seed 7 episode.

The rule has no tuned threshold: it ranks candidates by age within VLA-Cache's own pool, at an equal per-query budget. It improved value error in 8 of 9 queries and tied in the first. Still, it is one episode, an offline replay with no forward effect on later queries, and fidelity rather than success. A held-out episode is needed before claiming it generalises. (Slide 7)

**9. Is the comparison fair to VLA-Cache?**

We used the published code at the pinned revision a490988, with the published thresholds (top-150 static patches, top-100 attention). All three arms ran on the same GPU, in rotated order, under paired blocks.

The one deliberate change is the cache-epoch frame protocol, which fixes the upstream bookkeeping in question 5. Faithful-upstream runs are kept separately and not mixed in. If anything this choice favours VLA-Cache, because it makes its pixel test motion-aware.

**10. What is the main contribution, if the end-to-end result is negative?**

Three things:
1. A measured, honest negative result with its mechanism: no room to gain on this benchmark, and stale reuse did not hurt success even under camera shift.
2. Verified components: exact batched KV copy (2.82× at 30 layers), and wrist geometry that maps 1.50× faster than DIS-FAST, although DIS-FAST is more accurate.
3. An upstream bookkeeping finding (question 5) that changes how VLA-Cache's static test behaves.

The next step is the harder setting in question 7.

**11. If all primary reuse is unsafe at 20 cm and the robot still succeeds, is geometry protecting anything?**

On this benchmark, no, and that is the main finding. With every reused primary token geometry-unsafe at 10 cm, 20 cm and 10° yaw, VLA-Cache still succeeded 4/4 in each condition. The shift did change behaviour: full-inference episode lengths changed with the camera. It still completed the task. Geometry can only pay off where a stale token changes an action enough to fail. We did not find such a setting on LIBERO-Spatial. (Slide 12)
