# Natural-motion primary unsafe share: 4.4% vs 0%

**Question.** VLA-Cache's final (post-attention) primary reuse was 39/893 (4.4%) geometry-unsafe
in the 30 Sep same-frame trace, but 0/5,343 on every query of the 5 Dec shift-capture no-shift
control. Why?

**Answer: the temporal frame protocol that feeds VLA-Cache's pixel static test.** Offline, from
saved traces; analyzer `analysis/dec7_natural_motion_reconcile.py`, numbers and input hashes in
`result.json`.

| | 30 Sep trace | 5 Dec no-shift control |
|---|---|---|
| Tasks / seed / queries | task 0 / 7 / 10 cached queries | tasks 0,1,2,9 / 7 / 48 cached queries |
| Temporal protocol | pinned upstream (`prev_images` = current frame) | `cache-epoch` (`prev_images` = frame the cache came from) |
| Geometry join | 3 cm depth tolerance, 180° patch rotation, no crop correction | same |
| Patches with invalid correspondence (moved in depth/occluded since previous query) | 157 | 695 |
| Of those, in VLA-Cache's final reuse | 39 (24.8%) | **0 (0%)** |
| Final reused candidates | 893 (34.9% of patches) | 5,343 (43.5% of patches) |
| Unsafe share | 4.4% | 0% |

## Evidence

1. **Upstream compares the frame with itself.** The pinned `run_libero_eval.py`
   (vla-cache a4909880) appends the current image to `replay_images`, then sets
   `prev_img = replay_images[-1]` and passes it as `prev_images`. `find_static_patches`
   therefore scores each patch against itself; every patch passes the 0.996 similarity
   threshold and the top-150 "static" set is decided by floating-point ties, not motion.
   (Documented first in `analysis/stage1_three_hour_window_handoff_20261003.md`.)
2. **The 30 Sep run predates the cache-epoch wrapper.** Its run config has no
   `temporal_frame_protocol` field; the 5 Dec control logs `"temporal_frame_protocol": "cache-epoch"`.
3. **Same frame, different static set.** At query 1 of task 0 both runs see the same geometry
   (244/256 valid in both), yet the static/attention overlap is 67 vs 36 and candidates 83 vs 114.
   Only the static set can differ there.
4. **Motion-blind vs motion-aware selection.** Under upstream, moved patches entered reuse at
   24.8%, below but near the 34.9% base rate (consistent with a selector that ignores motion;
   the shortfall is consistent with attention favouring the moving arm). Under cache-epoch,
   0 of 695 moved/occluded patches were reused: the pixel test rejects them.

## Conclusion

The 4.4% is an artifact of upstream frame bookkeeping, not of VLA-Cache's design. With the
corrected cache-epoch protocol, VLA-Cache's own pixel test already excludes naturally moving
primary patches, so geometry adds nothing for the static primary camera under natural motion.
Geometry only flags primary reuse under a camera shift (62.4% / 65.1%), and success held there.

## What remains

- VLA-Cache's static ids were not logged in either run, so point 1 is shown from source and
  the counts, not from the selected ids themselves.
- The 30 Sep code is not in this repository (restored 5 Dec); the tolerance and rotation are
  confirmed from the records' summaries and orientation notes, not from that code version.
- Host and GPU differ between the runs; trajectories diverge after query 2 (task 0 query 3:
  230 vs 228 valid).
