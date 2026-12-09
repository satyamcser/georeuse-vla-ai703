#!/usr/bin/env python3
"""Build the final GeoReuse-VLA technical report (paper style) as a .docx.

Every number is taken from a committed result file; the appendix lists the files, their
SHA-256 and the commits. Existing reports are not modified. Run from the repository root
with python-docx installed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

OUT = Path("output/report/GeoReuse_VLA_Final_Report.docx")
FIG = Path("output/report/figures/final")
R = Path("runs")

# ------------------------------------------------------------------ numbers from result files
taskc = json.load(open(R / "dec7-taskc-matched3-20261205T084057Z/result.json"))
sweep = json.load(open(R / "dec7-shift-sweep-62-20261206/result.json"))
shift = json.load(open(R / "dec7-shift-capture-62-20261205T085159Z/result.json"))
recon = json.load(open(R / "dec7-natural-motion-reconcile-20261205T1400Z/result.json"))
fresh = json.load(open(R / "georeuse-equal-budget-vla-cache-20261202T1537Z/result.json"))
wrist = json.load(open(R / "georeuse-wrist-dis-20261202T1541Z/result.json"))
scal = json.load(open(R / "georeuse-local-2080ti-scaling-20261202T124007Z/result.json"))
shadow = json.load(open(R / "georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json"))
REC = Path("artifacts/remote/shift-record-62gpu7-20261206T1350Z")

A = taskc["arms"]
P = taskc["paired_block_deltas"]
g_o = P["georeuse_minus_official"]["mean_ms"]
o_f = P["official_minus_full"]["mean_ms"]
g_f = P["georeuse_minus_full"]["mean_ms"]
load_mean = taskc["host_load1"]["mean"]
fo, fa = fresh["arms"]["official"], fresh["arms"]["age_only"]
v_drop = 1 - fa["query_mean_value"] / fo["query_mean_value"]
k_drop = 1 - fa["query_mean_key"] / fo["query_mean_key"]
wm = wrist["mapping_timing_ms"]
wt = wrist["all_targets"]
row30 = next(r for r in scal["rows"] if r["copied_layers"] == 30 and r["moves"] == 27
             and r["dtype"] == "torch.bfloat16" and r["layout"] == "contiguous")
ref30, cand30 = row30["reference"]["median_ms"], row30["candidate"]["median_ms"]
exact = sum(r["exact_before_and_after_timing"] for r in scal["rows"])
budget = scal["budget"]


def first_shift(case, stream="primary"):
    c = next(c for c in shift["cases"] if c["case"] == case)
    j = c["first_shifted_query_join"][stream]
    return j["unsafe"], j["candidates"]


def sweep_row(cond, arm="official"):
    return next(r for r in sweep["summary"] if r["condition"] == cond and r["arm"] == arm)


pooled = sweep["pooled"]


def rec_q2(case):
    for line in (REC / case / "geometry.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("query_index") == 2 and r.get("stream") == "primary" and r.get("status") == "ok":
            g = r["geometry_join_summary"]
            return g["post_attention_candidate_count"] - g["same_token_reuse_count"], g["post_attention_candidate_count"]


rec = {c: rec_q2(c) for c in ("case-00-shift-0.0", "case-01-shift-0.20", "case-02-yaw-10")}
rec_success = all("Success: True" in next((REC / c / "logs").glob("EVAL-*[0-9].txt")).read_text()
                  for c in rec)
sc = recon["sep30_trace"], recon["dec5_control"]

# ------------------------------------------------------------------ document helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
for s in ("Heading 1", "Heading 2", "Title"):
    doc.styles[s].font.color.rgb = RGBColor(0x10, 0x28, 0x3B)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = footer.add_run("GeoReuse-VLA final report  ·  page ")
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
footer._p.append(fld)
fig_no = [0]
tab_no = [0]


def para(text, *, italic=False, size=None, align=None, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic, r.bold = italic, bold
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def figure(path, caption, width=6.3):
    fig_no[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(style="Caption")
    c.add_run(f"Figure {fig_no[0]}. ").bold = True
    c.add_run(caption)
    return fig_no[0]


def table(rows, widths, caption):
    tab_no[0] += 1
    c = doc.add_paragraph(style="Caption")
    c.add_run(f"Table {tab_no[0]}. ").bold = True
    c.add_run(caption)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.width = Inches(widths[j])
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.bold = i == 0
    doc.add_paragraph()
    return tab_no[0]


pct = lambda u, t: f"{u}/{t} ({100 * u / t:.1f}%)"

# ------------------------------------------------------------------ title and abstract
doc.add_paragraph("GeoReuse-VLA: Geometry-Addressed KV-Cache Reuse for Vision-Language-Action Inference",
                  style="Title")
para("Final technical report  ·  Satyam Mishra  ·  AI.703  ·  December 2026", italic=True)
doc.add_heading("Abstract", level=1)
para(
    "Vision-language-action (VLA) policies re-encode every camera frame at every query, although much of the "
    "scene is unchanged. VLA-Cache reuses the key/value (KV) states of image patches that look static, but it "
    "addresses reuse by pixel position, which breaks when a camera moves. We present GeoReuse, which decides "
    "reuse per token from metric depth and camera pose, can transport cached KV to the token where a surface "
    "now appears, and binds geometry to the cache epoch. Integrated into OpenVLA-OFT on LIBERO-Spatial, "
    f"geometry identifies stale reuse precisely: after a camera shift, {pct(*first_shift('case-02-official-shift-0.03'))} "
    "of VLA-Cache's final reused head-camera tokens were geometry-unsafe at 3 cm and 100% at 10 cm, 20 cm and a "
    f"10° yaw. It also explains a reported 4.4% natural-motion unsafe share as an upstream frame-bookkeeping "
    f"artifact (0 of {sc[1]['invalid_correspondence_patches']} moved patches reused with correct frames). However, "
    "the method did not pay off end to end. In a live three-arm run GeoReuse was "
    f"{g_o:+.1f} ms per query slower than VLA-Cache, which itself saved only {abs(o_f):.1f} ms over full "
    f"inference, and every arm succeeded in every episode, including all {pooled['all, all conditions']['distinct_episodes']} "
    "distinct episodes of a camera-shift sweep up to 20 cm. We report these as engineering runs on a loaded "
    "host, not certification, and argue that geometry-aware reuse can only pay off in settings where stale "
    "reuse actually costs success.")

# ------------------------------------------------------------------ 1 introduction
doc.add_heading("1  Introduction and motivation", level=1)
para(
    "A robot policy runs in a closed loop. At every query, OpenVLA-OFT encodes a head (agentview) and a wrist "
    "image into 2 × 256 visual tokens and runs a 7-billion-parameter Llama 2 decoder, producing a chunk of "
    f"8 actions. In our live runs a warmed query took {A['full']['mean_ms']:.1f} ms with full inference on one "
    "RTX A6000. Consecutive head-camera frames are nearly identical, so recomputing them is largely redundant, "
    "which is the lever that token caching exploits. The wrist camera, by contrast, moves with the arm and "
    "changes every query (Figure 1).")
figure(FIG / "motivation_cameras.png",
       "Head and wrist camera views at queries 0, 4 and 8 of one LIBERO-Spatial episode (task 0, seed 7; "
       "saved simulation frames from the 4 Oct 2026 capture).", 5.6)
para(
    "Existing reuse methods key the cache by pixel position: token i is reused if patch i looks unchanged. "
    "When the camera moves, the same pixel shows a different surface. We ask whether keying reuse by the 3D "
    "surface a token shows, using depth and pose that a simulator or RGB-D robot already provides, makes "
    "reuse safer and, after paying for the geometry, faster. We structure the study around four questions:")
bullets(["Q1 Validity: can geometry tell which cached tokens are still valid?",
         "Q2 Reuse quality: can we reuse better at the same budget?",
         "Q3 Cost: is it cheap enough to pay off?",
         "Q4 Outcomes: does it change task success?"])

# ------------------------------------------------------------------ 2 related work
doc.add_heading("2  Related work", level=1)
rw = [("Work", "What it does", "Relation to camera motion"),
      ("OpenVLA-OFT (Kim et al., 2025; arXiv:2502.19645)", "Fine-tuned VLA with parallel decoding and action chunks", "Our base policy; recomputes all image tokens"),
      ("VLA-Cache (Xu et al., NeurIPS 2025; arXiv:2502.02175)", "Reuses KV of pixel-static, low-attention patches", "Same-position reuse only"),
      ("Adaptive visual token caching (arXiv:2602.00686)", "Learned cache selection from image and optical flow", "2D motion cue, no 3D addressing"),
      ("SpecPrune-VLA (arXiv:2509.05614)*", "Visual token pruning for VLAs", "No cross-view re-addressing known to us"),
      ("KV-Efficient VLA (arXiv:2509.21354)*", "KV-cache efficiency for VLAs", "No cross-view re-addressing known to us"),
      ("DepthCache (arXiv:2603.10469)*", "Depth-guided training-free token merging", "Depth used to compress, not to re-address"),
      ("Kamera (arXiv:2606.23581)*", "Position-invariant multimodal KV reuse", "General multimodal, not robot geometry"),
      ("EfficientVLA (NeurIPS 2025)", "Layer pruning, token selection, feature caching", "Not camera-motion aware"),
      ("LIBERO (Liu et al., NeurIPS 2023; arXiv:2306.03310)", "Lifelong manipulation benchmark", "Our evaluation suite"),
      ("LIBERO-Plus (arXiv:2510.13626)", "Perturbed LIBERO variant", "Candidate harder setting"),
      ("DIS (Kroeger et al., ECCV 2016; arXiv:1603.03590)", "Fast dense optical flow", "Our wrist-mapping baseline"),
      ("RoFormer / RoPE (Su et al.; arXiv:2104.09864)", "Rotary position embedding", "Why moved keys need re-rotation")]
table(rw, [2.4, 2.1, 1.9], "Prior work and how each relates to camera motion.")
para("* Needs verification: for DepthCache, Kamera, SpecPrune-VLA and KV-Efficient VLA we rely on titles and "
     "identifiers recorded in our related-work audit; their mechanisms and camera-motion behaviour have not "
     "been re-checked against the papers. No author lists are given where we could not confirm them.",
     italic=True, size=9)
para(
    "Positioning. Token caching, depth-aware VLA acceleration and position-independent KV reuse all exist. "
    "Our contribution is to combine per-token 3D correspondence with a real VLA KV cache, move KV to new "
    "token positions, and measure where this helps and where it does not.")

# ------------------------------------------------------------------ 3 method
doc.add_heading("3  Method", level=1)
figure(FIG / "fig_architecture.png",
       "GeoReuse pipeline per query. Blue steps run on the host CPU, green on the GPU. Timings are "
       "instrumented means from 258 warmed queries (3 Oct 2026); buckets overlap.", 6.4)
doc.add_heading("3.1  Per-token validity from depth and pose", level=2)
para(
    "For each query we capture RGB, metric depth, intrinsics K and camera pose T for both cameras. A pixel "
    "(u, v) with depth d in the current frame is back-projected, X_w = T_wc · d · K⁻¹[u, v, 1]ᵀ, and "
    "re-projected into the cached frame's camera, [u′, v′, 1]ᵀ ∝ K′ · T_c′w · X_w. Pixels are mapped onto "
    "the 16 × 16 token grid of the 256-pixel image and rotated 180° into the model's patch order. A "
    "correspondence is valid if it lands in frame and the cached depth agrees within 3 cm; when two "
    "sources land on one target the target is recomputed. The 0.9-area centre crop applied by the model "
    "is not corrected (about 5 px at 256 px).")
doc.add_heading("3.2  Per-token decision and KV transport", level=2)
para(
    "Every token that VLA-Cache would reuse is classified: same token valid → reuse in place; content "
    "moved to this token from another → transport the cached KV; no valid source → recompute. Transport "
    "copies cached K and V from decoder layer 2 upwards with a two-kernel gather-then-scatter copy that "
    "snapshots sources before any write, so cycles and repeated sources stay correct. Keys are copied "
    "byte-for-byte and are not yet re-rotated for RoPE, so a moved key keeps the rotary phase of its old "
    "position (a known limitation, Section 6).")
figure(FIG / "geometry_decision_wrist.png",
       "One wrist query (query 3 vs cached query 2): RGB, metric depth and the per-token decision. "
       "No token can be reused in place, 122 can be transported and 134 must be recomputed.", 4.2)
doc.add_heading("3.3  Cache-epoch frame contract", level=2)
para(
    "Geometry is only meaningful if the frame it describes is the frame the cache was computed from. "
    "We bind each camera record to its query and cache epoch and pass VLA-Cache the image of that epoch "
    "as its previous frame. The pinned upstream rollout instead passes the current frame as "
    "'previous' (prev_img = replay_images[-1] right after appending the current image), so its pixel "
    "static test compares a frame with itself (Section 5.1).")
doc.add_heading("3.4  Freshness ranking", level=2)
para(
    "Within VLA-Cache's own static-minus-attention pool and its exact per-query reuse count, we prefer "
    "the most recently computed cache entries (optionally gated by geometry). This changes which slots "
    "are reused, not how many.")
doc.add_heading("3.5  Wrist-risk guard", level=2)
para(
    "The wrist stream falls back to plain VLA-Cache for a query if any threshold is exceeded: reuse or "
    "transport rate above 0.60, collision rate above 0.20, mean pixel displacement above 64 px, or "
    "valid correspondence below 0.50. The head stream always uses GeoReuse. The guard therefore never "
    "does worse than the baseline's own decision.")

# ------------------------------------------------------------------ 4 setup
doc.add_heading("4  Experimental setup", level=1)
setup = [("Item", "Setting"),
         ("Model", "OpenVLA-OFT 7B, LIBERO-Spatial checkpoint; VLA-Cache revision a4909880"),
         ("Live hardware", "One RTX A6000 on a shared lab host (.62, GPU 7)"),
         ("Component hardware", "Local RTX 2080 Ti for copy-kernel and replay studies"),
         ("Host load", f"1-minute load mean {load_mean:.1f} on 64 cores during the live 3-arm run; "
                       "the 75% admission rule was waived by the owner"),
         ("Tasks", "LIBERO-Spatial tasks 0, 1, 2 and 9; one trial each"),
         ("Seeds", "7, 11, 13; they replay byte-identical rollouts, so each arm and condition has 4 distinct episodes"),
         ("Arms", "Full inference (no cache) · VLA-Cache (cache-epoch frames) · GeoReuse "
                  "(KV transport inline filter + wrist-risk guard, layers ≥ 2)"),
         ("Camera shift", "Agentview translated along world x by 3/5/10/20 cm, or yawed 10°, once after query 1, persisting"),
         ("Timing", "CUDA-synchronised get_action; first 3 queries per process and first 2 per task excluded"),
         ("Process", "nice 10, 4 CPU threads, one GPU, admission checks on GPU UUID, occupants, util ≤ 5%, free ≥ 37 GB")]
table(setup, [1.6, 4.8], "Experimental setup. All live runs are engineering runs, not certification.")

# ------------------------------------------------------------------ 5 results
doc.add_heading("5  Results", level=1)
doc.add_heading("5.1  Q1 Validity: geometry detects stale reuse", level=2)
u3, t3 = first_shift("case-02-official-shift-0.03")
u5, t5 = first_shift("case-05-official-shift-0.05")
u0, t0 = first_shift("case-00-official-shift-0.0")
w3, wt3 = first_shift("case-02-official-shift-0.03", "wrist")
para(
    "We shifted the agentview camera once after query 1 and joined VLA-Cache's final post-attention reused "
    "token ids at the first shifted query with geometry captured at both queries (tasks 0/1/2/9, seed 7). "
    f"Head-camera reuse was geometry-unsafe for {pct(u3, t3)} at 3 cm and {pct(u5, t5)} at 5 cm, against "
    f"{pct(u0, t0)} without a shift. The wrist was unsafe for {pct(w3, wt3)} in every case, including the "
    "control, because it moves with the arm. All arms succeeded 4/4 in every case.")
figure(FIG / "fig_shift_capture.png", "Geometry-unsafe share of VLA-Cache's final reused tokens at the first "
       "shifted query, by camera, with task success per arm (5 Dec 2026).")
para(
    f"Reconciling 4.4% with 0%. A 30 September trace had reported {sc[0]['unsafe']}/{sc[0]['post_attention_candidates']} "
    "(4.4%) head-camera reuse unsafe under natural motion, while the 5 December control showed "
    f"{sc[1]['unsafe']}/{sc[1]['post_attention_candidates']}. Both use the same join (3 cm tolerance, 180° rotation). "
    "The difference is the frame protocol: the September run used the upstream rollout, whose static test "
    f"compares a frame with itself, and reused {sc[0]['unsafe']} of {sc[0]['invalid_correspondence_patches']} "
    f"moved or occluded patches; with cache-epoch frames VLA-Cache reused 0 of {sc[1]['invalid_correspondence_patches']}. "
    "At query 1 both runs see identical geometry "
    f"({recon['first_query_same_frame_check']['sep30_q1_valid']}/256 valid) yet different static sets "
    f"(attention overlap {recon['first_query_same_frame_check']['sep30_q1_overlap']} vs "
    f"{recon['first_query_same_frame_check']['dec5_task0_q1_overlap']}). VLA-Cache's static ids were not logged in "
    "either run, so this rests on source code and counts. Figure 5 shows the corrected case: all 603 layer-2 "
    "reused head-camera tokens of a replayed episode are geometry-safe and lie on the background.")
figure(FIG / "reuse_overlay_poster.png", "Replay of VLA-Cache's reused tokens (4 Oct 2026 capture, cache-epoch "
       "frames): every reused head-camera token is geometry-safe (green).", 5.0)
para(
    "Wrist mapping versus optical flow. On nine saved wrist query pairs (2,304 destinations per method), "
    f"calibrated geometry mapped in a median {wm['geometry']['median']:.3f} ms versus {wm['dis_fast']['median']:.3f} ms "
    f"for OpenCV DIS-FAST ({wm['dis_fast']['median'] / wm['geometry']['median']:.2f}× faster, "
    f"{wm['geometry']['count']} paired timings), but DIS preserved values better (mean relative L2 "
    f"{wt['dis_fast']['value_relative_l2']['mean']:.4f} vs {wt['geometry']['value_relative_l2']['mean']:.4f}) and "
    f"fell back less often ({wt['dis_fast']['fallback']} vs {wt['geometry']['fallback']} slots).")
figure(FIG / "fig_wrist_dis.png", "Wrist value-vector error and mapping time: calibrated geometry versus DIS-FAST.")

doc.add_heading("5.2  Q2 Reuse quality: freshness at equal budget", level=2)
para(
    f"At VLA-Cache's exact retained count ({fo['slot_key']['count']} head-camera layer-2 slots over nine queries "
    "of one episode), preferring fresher entries lowered the query-weighted mean value relative L2 from "
    f"{fo['query_mean_value']:.4f} to {fa['query_mean_value']:.4f} ({100 * v_drop:.1f}%) and key error by "
    f"{100 * k_drop:.1f}%. Geometry plus age and age-only chose the same slots, so the gain comes from freshness. "
    "This is one episode, offline, and measures fidelity, not success. Transporting wrist values improved "
    f"{shadow['improved']} of {shadow['improved'] + shadow['regressed']} slots in one saved query and worsened "
    f"{shadow['regressed']}.")
figure(FIG / "fig_freshness.png", "Mean value relative L2 per query: observed VLA-Cache versus freshness "
       "ranking at equal budget.")

doc.add_heading("5.3  Q3 Cost: the geometry does not pay for itself", level=2)
para(
    f"The batched copy is exact and fast: across all {len(scal['rows'])} configurations every byte matched "
    f"({exact}/{len(scal['rows'])}), and at 30 layers with 27 moves (BF16, contiguous) the median fell from "
    f"{ref30:.3f} to {cand30:.3f} ms per operation ({ref30 / cand30:.2f}×; {row30['candidate_faster_pairs']} of 64 pairs "
    "faster). But the historical trace staged moves in only "
    f"{sum(v for k, v in budget['profile_move_counts'].items() if k != '0')} of "
    f"{sum(budget['profile_move_counts'].values())} warmed queries, giving a modelled saving of "
    f"{budget['local_median_weighted_saving_scenario_ms_per_query']:.3f} ms per query against an idle-host gap of "
    f"{budget['historical_mean_gap_ms_per_query']:.2f} ms. Instrumented overhead is dominated by frame capture "
    "(3.85 ms) and the geometry join (2.04 ms) on the CPU (Figure 8); a default-off static-camera shortcut "
    "saves 0.017 ms per query.")
figure(FIG / "fig_overhead.png", "Historical overhead buckets (left; overlapping) and verified component "
       "savings (right).")
para(
    "Live three-arm run. On one A6000, tasks 0/1/2/9 × seeds 7/11/13 × 2 repeats with rotated arm order, every "
    f"arm succeeded {A['full']['successes']}/{A['full']['episodes']}. Warmed mean latency was "
    f"{A['full']['mean_ms']:.1f} ms (full), {A['official']['mean_ms']:.1f} ms (VLA-Cache) and "
    f"{A['georeuse']['mean_ms']:.1f} ms (GeoReuse). Paired over six blocks, GeoReuse − VLA-Cache was "
    f"{g_o:+.2f} ms, VLA-Cache − full {o_f:+.2f} ms and GeoReuse − full {g_f:+.2f} ms. The host load averaged "
    f"{load_mean:.1f} on 64 cores, which likely penalises CPU-side geometry most.")
figure(FIG / "fig_taskc_latency.png", "Live three-arm run: mean latency per arm and paired differences "
       "(engineering run, host load 87/64, not certification).")

doc.add_heading("5.4  Q4 Outcomes: stale reuse never cost success", level=2)
rows = [("Condition", "Success (distinct, all arms)", "Wilson 95% per arm", "VLA-Cache head reuse unsafe at first shifted query")]
for cond in ("no shift", "3 cm", "5 cm", "10 cm", "20 cm", "yaw 10°"):
    r = sweep_row(cond)
    rs = [sweep_row(cond, a) for a in ("full", "official", "georeuse")]
    k = sum(x["distinct_successes"] for x in rs)
    n = sum(x["distinct_episodes"] for x in rs)
    u = r["primary_unsafe_first_shifted"]
    rows.append((cond, f"{k}/{n}", f"{100 * r['wilson95'][0]:.0f}–{100 * r['wilson95'][1]:.0f}%",
                 f"{u[0]}/{u[1]} ({100 * u[2]:.1f}%)"))
table(rows, [1.1, 1.7, 1.4, 2.4], "Camera-shift size sweep (54 runs; seeds replay identical rollouts, so success "
      "counts distinct episodes).")
pa = pooled["all, all conditions"]
ps = pooled["all, shifted only"]
para(
    f"Every arm succeeded in every condition. Pooled, {pa['distinct_successes']}/{pa['distinct_episodes']} distinct "
    f"episodes succeeded (Wilson {100 * pa['wilson95'][0]:.0f}–100%), and {ps['distinct_successes']}/{ps['distinct_episodes']} "
    f"under a shift ({100 * ps['wilson95'][0]:.0f}–100%). Latency showed no consistent arm ordering in the sweep "
    "(geometry tracing was enabled in all arms).")
figure(FIG / "fig_sweep.png", "Sweep: task success per arm with Wilson intervals (left) and VLA-Cache's "
       "geometry-unsafe head-camera reuse at the first shifted query (right).")
para(
    "Recorded rollouts (6 Dec 2026). Three VLA-Cache rollouts of task 0, seed 7 were recorded with frames saved: "
    f"no shift ({rec['case-00-shift-0.0'][0]}/{rec['case-00-shift-0.0'][1]} reused head-camera tokens unsafe at query 2), "
    f"20 cm ({rec['case-01-shift-0.20'][0]}/{rec['case-01-shift-0.20'][1]}) and 10° yaw "
    f"({rec['case-02-yaw-10'][0]}/{rec['case-02-yaw-10'][1]}). "
    + ("All three succeeded." if rec_success else "Not all succeeded."))
figure(FIG / "shift_rollouts_poster.png", "Recorded rollouts at query 3: no shift, 20 cm shift, 10° yaw "
       "(simulation, one frame per policy query).", 6.0)

# ------------------------------------------------------------------ 6 discussion
doc.add_heading("6  Discussion", level=1)
doc.add_heading("6.1  Contributions: claimed versus achieved", level=2)
ca = [("Claimed contribution", "Status", "Evidence"),
      ("Per-token validity from depth and pose", "Demonstrated", f"Live in the OpenVLA-OFT loop; flags {100 * u3 / t3:.0f}–100% of reuse after a shift"),
      ("KV transport to new token positions", "Partly", f"Byte-exact two-kernel copy ({ref30 / cand30:.2f}× at 30 layers); no RoPE re-rotation"),
      ("Cache-epoch frame contract", "Demonstrated", "Explains 4.4% vs 0%; 0 moved patches reused with correct frames"),
      ("Freshness ranking at equal budget", "Partly", f"−{100 * v_drop:.1f}% value error, one episode, offline"),
      ("Faster inference than VLA-Cache", "Not shown", f"{g_o:+.1f} ms per query under load; +2.39 ms idle (Oct)"),
      ("Higher success under camera motion", "Not shown", "100% in every arm; nothing to protect")]
table(ca, [2.3, 1.1, 3.0], "Claimed contributions and what the evidence supports.")
doc.add_heading("6.2  Limitations and threats to validity", level=2)
bullets([
    "Sample size: seeds replay identical rollouts, so each arm and condition has only 4 distinct episodes "
    "(Wilson 51–100% per cell); only the pooled 72/72 is tight, and only for these four tasks and initial states.",
    f"Host load: live timings ran at a 1-minute load of about {load_mean:.0f} on 64 cores; CPU-side geometry is "
    "likely penalised most. Idle-host certification was not repeated.",
    "Freshness was tuned and measured on one episode, offline, without feeding alternate caches forward.",
    "The 0.9-area centre crop is not corrected in the geometry join; moved keys are not RoPE re-rotated.",
    "The 4.4% vs 0% explanation rests on upstream source and counts; static patch ids were not logged.",
    "Several related-work entries need verification against the papers (Section 2).",
    "All results are in simulation (LIBERO-Spatial) with privileged depth and pose."])

# ------------------------------------------------------------------ 7 future work, 8 conclusion
doc.add_heading("7  Future work", level=1)
bullets(["Harder settings where stale reuse can cost success: more initial states, LIBERO-Long and LIBERO-Plus.",
         "A cheaper capture path, the dominant 3.85 ms overhead.",
         "RoPE-correct key transport.",
         "A learned staleness predictor instead of fixed thresholds.",
         "Idle-host certification timing and held-out episodes for the freshness rule."])
doc.add_heading("8  Conclusion", level=1)
para(
    "Geometry is an accurate detector of stale KV reuse in a VLA: it flags most or all of VLA-Cache's reuse "
    "after a camera change and explains an upstream bookkeeping artifact. On LIBERO-Spatial, however, stale "
    "reuse never cost success and VLA-Cache left only milliseconds to save, so geometry-aware reuse did not pay "
    "off. Before engineering a smarter cache, one should first show that the baseline cache fails and that "
    "there is time left to save; the next step is a setting where both hold.")

# ------------------------------------------------------------------ references
doc.add_heading("References", level=1)
refs = ["Kim et al. Fine-tuning vision-language-action models (OpenVLA-OFT). 2025. arXiv:2502.19645.",
        "Xu et al. VLA-Cache: Efficient vision-language-action manipulation via adaptive token caching. NeurIPS 2025. arXiv:2502.02175.",
        "Learning to accelerate vision-language-action models through adaptive visual token caching. 2026. arXiv:2602.00686.",
        "SpecPrune-VLA. arXiv:2509.05614. (needs verification)",
        "KV-Efficient VLA. arXiv:2509.21354. (needs verification)",
        "DepthCache: Depth-guided training-free visual token merging for VLA model inference. 2026. arXiv:2603.10469. (needs verification)",
        "Kamera: Unified position-invariant multimodal KV cache for training-free reuse. 2026. arXiv:2606.23581. (needs verification)",
        "EfficientVLA: Training-free acceleration and compression for vision-language-action models. NeurIPS 2025.",
        "Liu et al. LIBERO: Benchmarking knowledge transfer for lifelong robot learning. NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.03310.",
        "LIBERO-Plus. arXiv:2510.13626.",
        "Kroeger et al. Fast optical flow using dense inverse search. ECCV 2016. arXiv:1603.03590.",
        "Su et al. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864."]
for i, r in enumerate(refs, 1):
    para(f"[{i}] {r}", size=10)

# ------------------------------------------------------------------ appendix
doc.add_heading("Appendix A  Run records, hashes and commits", level=1)
files = ["runs/georeuse-local-2080ti-20261202T122126Z/result.json",
         "runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json",
         "runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json",
         "runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json",
         "runs/georeuse-wrist-dis-20261202T1541Z/result.json",
         "runs/dec7-static-camera-replay-20261205T075819Z/result.json",
         "runs/dec7-stage0-kill-test-audit-20261205T080001Z/result.json",
         "runs/dec7-taskc-matched3-20261205T084057Z/result.json",
         "runs/dec7-shift-capture-62-20261205T085159Z/result.json",
         "runs/dec7-natural-motion-reconcile-20261205T1400Z/result.json",
         "runs/dec7-shift-sweep-62-20261206/result.json",
         "artifacts/remote/shift-record-62gpu7-20261206T1350Z/remote_SHA256SUMS.txt",
         "analysis/stage1_paired_overhead_breakdown_20261003.md"]
rows = [("Result file", "SHA-256 (first 16)")]
for f in files:
    p = Path(f)
    rows.append((f, hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"))
table(rows, [4.6, 1.8], "Result files used for every number in this report.")
para("Mirrored raw run roots (not in git, hashed against the lab host's SHA256SUMS on copy): "
     "artifacts/remote/taskc-matched3-62gpu7-20261205T080931Z, artifacts/remote/shift-capture-62gpu7-20261205T081859Z, "
     "artifacts/remote/shift-sweep-62gpu7-20261205T1400Z, artifacts/remote/shift-record-62gpu7-20261206T1350Z.", size=10)
log = subprocess.run(["git", "log", "--format=%h %ad %s", "--date=short", "-n", "22"],
                     capture_output=True, text=True, check=True).stdout.strip().splitlines()
rows = [("Commit", "Date", "Subject")] + [(l.split(" ", 2)[0], l.split(" ", 2)[1], l.split(" ", 2)[2]) for l in log]
table(rows, [0.8, 1.0, 4.6], "Commits on branch dec7-prep (private repository satyamcser/georeuse-vla-ai703).")

doc.save(OUT)
print("saved", OUT, "figures", fig_no[0], "tables", tab_no[0])
