#!/usr/bin/env python3
"""Generate site/index.html, the public project page, from committed result files.

Plain HTML and CSS, no build step and no external requests; assets live in site/assets/.
Run from the repository root after scripts/build_site_pdfs.py.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

R = Path("runs")
taskc = json.load(open(R / "dec7-taskc-matched3-20261205T084057Z/result.json"))
sweep = json.load(open(R / "dec7-shift-sweep-62-20261206/result.json"))
shift = json.load(open(R / "dec7-shift-capture-62-20261205T085159Z/result.json"))
recon = json.load(open(R / "dec7-natural-motion-reconcile-20261205T1400Z/result.json"))
fresh = json.load(open(R / "georeuse-equal-budget-vla-cache-20261202T1537Z/result.json"))
wrist = json.load(open(R / "georeuse-wrist-dis-20261202T1541Z/result.json"))
scal = json.load(open(R / "georeuse-local-2080ti-scaling-20261202T124007Z/result.json"))
REC = Path("artifacts/remote/shift-record-62gpu7-20261206T1350Z")

A, P = taskc["arms"], taskc["paired_block_deltas"]
fo, fa = fresh["arms"]["official"], fresh["arms"]["age_only"]
wm, wt = wrist["mapping_timing_ms"], wrist["all_targets"]
row30 = next(r for r in scal["rows"] if r["copied_layers"] == 30 and r["moves"] == 27
             and r["dtype"] == "torch.bfloat16" and r["layout"] == "contiguous")
ref30, cand30 = row30["reference"]["median_ms"], row30["candidate"]["median_ms"]
exact = sum(r["exact_before_and_after_timing"] for r in scal["rows"])
budget = scal["budget"]
sc = recon["sep30_trace"], recon["dec5_control"]


def fs(case, stream="primary"):
    c = next(c for c in shift["cases"] if c["case"] == case)
    j = c["first_shifted_query_join"][stream]
    return j["unsafe"], j["candidates"], c["successes"], c["episodes"]


def rec_q2(case):
    for line in (REC / case / "geometry.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("query_index") == 2 and r.get("stream") == "primary" and r.get("status") == "ok":
            g = r["geometry_join_summary"]
            return g["post_attention_candidate_count"] - g["same_token_reuse_count"], g["post_attention_candidate_count"]


def ok(case):
    return "Success: True" in next((REC / case / "logs").glob("EVAL-*[0-9].txt")).read_text()


e = html.escape


def table(head, rows, cls=""):
    h = "".join(f"<th>{e(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def fig(src, cap, alt):
    return f'<figure><img src="assets/img/{src}" alt="{e(alt)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


def video(src, poster, cap):
    return (f'<figure><video controls preload="none" playsinline poster="assets/img/{poster}">'
            f'<source src="assets/video/{src}" type="video/mp4"></video><figcaption>{cap}</figcaption></figure>')


pct = lambda u, t: f"{u}/{t} ({100 * u / t:.1f}%)"

# ----------------------------------------------------------------- tables
q1 = []
for case, label in (("case-00-official-shift-0.0", "No shift"), ("case-02-official-shift-0.03", "3 cm"),
                    ("case-05-official-shift-0.05", "5 cm")):
    u, t, s, n = fs(case)
    wu, wtot, _, _ = fs(case, "wrist")
    q1.append((label, pct(u, t), pct(wu, wtot), f"{s}/{n}"))

sweep_rows = []
for cond in ("no shift", "3 cm", "5 cm", "10 cm", "20 cm", "yaw 10°"):
    rs = {a: next(r for r in sweep["summary"] if r["condition"] == cond and r["arm"] == a)
          for a in ("full", "official", "georeuse")}
    u = rs["official"]["primary_unsafe_first_shifted"]
    succ = " · ".join(f"{rs[a]['distinct_successes']}/{rs[a]['distinct_episodes']}" for a in rs)
    lo, hi = rs["official"]["wilson95"]
    sweep_rows.append((cond, succ, f"{100 * lo:.0f}–{100 * hi:.0f}%", f"{u[0]}/{u[1]} ({100 * u[2]:.0f}%)"))
pa, ps = sweep["pooled"]["all, all conditions"], sweep["pooled"]["all, shifted only"]

rec_rows = []
for case, label in (("case-00-shift-0.0", "No shift"), ("case-01-shift-0.20", "20 cm shift"),
                    ("case-02-yaw-10", "10° yaw")):
    u, t = rec_q2(case)
    rec_rows.append((label, f"{u}/{t}", "succeeded" if ok(case) else "failed"))

live_rows = [(n, f"{A[a]['successes']}/{A[a]['episodes']}", f"{A[a]['mean_ms']:.1f}", f"{A[a]['p50_ms']:.1f}",
              f"{A[a]['p95_ms']:.1f}") for a, n in (("full", "Full inference"), ("official", "VLA-Cache"),
                                                     ("georeuse", "GeoReuse"))]
pair_rows = [(n, f"{P[k]['mean_ms']:+.2f}", f"{P[k]['median_ms']:+.2f}")
             for k, n in (("georeuse_minus_official", "GeoReuse − VLA-Cache"),
                          ("official_minus_full", "VLA-Cache − full"),
                          ("georeuse_minus_full", "GeoReuse − full"))]

claims = [("Per-token validity from depth and pose", "ok", "Demonstrated",
           "Live in the OpenVLA-OFT loop; flags {:.0f}–100% of reuse after a shift".format(
               100 * fs("case-02-official-shift-0.03")[0] / fs("case-02-official-shift-0.03")[1])),
          ("KV transport to new token positions", "part", "Partly",
           f"Byte-exact two-kernel copy, {ref30 / cand30:.2f}× at 30 layers; moved keys not yet re-rotated for RoPE"),
          ("Cache-epoch frame contract", "ok", "Demonstrated",
           f"Explains 4.4% vs 0%: 0 of {sc[1]['invalid_correspondence_patches']} moved patches reused with correct frames"),
          ("Freshness ranking at equal budget", "part", "Partly",
           f"−{100 * (1 - fa['query_mean_value'] / fo['query_mean_value']):.1f}% value error; one episode, offline"),
          ("Faster than VLA-Cache", "no", "Not shown", f"{P['georeuse_minus_official']['mean_ms']:+.1f} ms per query on a loaded host"),
          ("Higher success under camera motion", "no", "Not shown", "Every arm succeeded; nothing to protect")]
claim_rows = [(e(a), e(ev)) for a, c, s, ev in claims]

BIB = [
    ("kim2025openvlaoft", "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success", "Kim and others", "2025", "arXiv:2502.19645", False),
    ("xu2025vlacache", "VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching", "Xu and others", "2025", "NeurIPS 2025; arXiv:2502.02175", False),
    ("adaptivecache2026", "Learning to Accelerate Vision-Language-Action Models through Adaptive Visual Token Caching", "", "2026", "arXiv:2602.00686", False),
    ("specprunevla", "SpecPrune-VLA", "", "2025", "arXiv:2509.05614", True),
    ("kvefficientvla", "KV-Efficient VLA", "", "2025", "arXiv:2509.21354", True),
    ("depthcache2026", "DepthCache: Depth-Guided Training-Free Visual Token Merging for VLA Model Inference", "", "2026", "arXiv:2603.10469", True),
    ("kamera2026", "Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse", "", "2026", "arXiv:2606.23581", True),
    ("efficientvla2025", "EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models", "", "2025", "NeurIPS 2025", False),
    ("liu2023libero", "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning", "Liu and others", "2023", "NeurIPS 2023 Datasets and Benchmarks; arXiv:2306.03310", False),
    ("liberoplus", "LIBERO-Plus", "", "2025", "arXiv:2510.13626", False),
    ("kroeger2016dis", "Fast Optical Flow using Dense Inverse Search", "Kroeger and others", "2016", "ECCV 2016; arXiv:1603.03590", False),
    ("su2021roformer", "RoFormer: Enhanced Transformer with Rotary Position Embedding", "Su and others", "2021", "arXiv:2104.09864", False),
]


def bib(k, t, a, y, note, flag):
    fields = [f"  title  = {{{t}}}"]
    if a:
        fields.append(f"  author = {{{a}}}")
    fields += [f"  year   = {{{y}}}", f"  note   = {{{note}}}"]
    head = '<p class="flag">Needs verification: title and identifier from our related-work audit, not re-checked against the paper.</p>' if flag else ""
    return head + "<pre>" + e(f"@misc{{{k},\n" + ",\n".join(fields) + "\n}") + "</pre>"


bibs = "".join(bib(*b) for b in BIB)

CSS = """
:root{--bg:#f8fbff;--fg:#10283b;--mu:#425769;--ac:#007a70;--sl:#3f6587;--card:#ffffff;--bd:#d8e0e8;
--ok:#d8f0e4;--part:#fbebc8;--no:#f8d8d4;--okf:#0b5d3b;--partf:#7a5200;--nof:#8a2018}
@media (prefers-color-scheme:dark){:root{--bg:#0f1a24;--fg:#e6eef5;--mu:#a9bccb;--ac:#3fc1b0;--sl:#8fb0cf;
--card:#162433;--bd:#2a3b4c;--ok:#1d3b2e;--part:#3d3218;--no:#3d2020;--okf:#9fe3c0;--partf:#f2cf8a;--nof:#f2a99f}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:0 16px 64px}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--bd);z-index:5}
nav .in{max-width:980px;margin:0 auto;padding:10px 16px;display:flex;gap:16px;overflow-x:auto;white-space:nowrap;font-size:14px}
nav a{color:var(--mu);text-decoration:none}nav a:hover{color:var(--ac)}
h1{font-size:clamp(28px,5vw,42px);line-height:1.15;margin:40px 0 8px}
h2{font-size:26px;margin:56px 0 8px;padding-top:8px;border-top:1px solid var(--bd)}
h3{font-size:19px;margin:28px 0 6px;color:var(--sl)}
p.lede{font-size:19px;color:var(--mu);margin:8px 0 20px}
.by{color:var(--mu);font-size:14px}
.btns{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}
.btns a{background:var(--ac);color:#fff;text-decoration:none;padding:8px 14px;border-radius:8px;font-weight:600;font-size:15px}
.btns a.alt{background:transparent;color:var(--ac);border:1.5px solid var(--ac)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:24px 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 16px}
.card b{display:block;font-size:30px;color:var(--ac);line-height:1.1}.card span{color:var(--mu);font-size:14px}
figure{margin:20px 0}figure img,figure video{width:100%;height:auto;border-radius:8px;border:1px solid var(--bd);background:#fff}
figcaption{font-size:14px;color:var(--mu);margin-top:6px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.tw{overflow-x:auto;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:14.5px;background:var(--card)}
th,td{border:1px solid var(--bd);padding:7px 10px;text-align:left;vertical-align:top}
th{background:var(--sl);color:#fff;font-weight:600}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:13px;font-weight:600}
.tag.ok{background:var(--ok);color:var(--okf)}.tag.part{background:var(--part);color:var(--partf)}.tag.no{background:var(--no);color:var(--nof)}
.q{display:inline-block;background:var(--ac);color:#fff;border-radius:6px;padding:0 8px;margin-right:8px;font-size:15px}
.note{background:var(--card);border-left:4px solid var(--ac);padding:10px 14px;border-radius:6px;margin:14px 0;color:var(--mu)}
pre{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px 12px;overflow-x:auto;font-size:13px}
p.flag{color:var(--partf);font-size:13px;margin:14px 0 2px;font-weight:600}
footer{color:var(--mu);font-size:13px;border-top:1px solid var(--bd);margin-top:56px;padding-top:16px}
a{color:var(--ac)}
"""

u3 = fs("case-02-official-shift-0.03")
body = f"""
<nav><div class="in"><a href="#top">GeoReuse-VLA</a><a href="#motivation">Motivation</a><a href="#method">Method</a>
<a href="#q1">Q1 Validity</a><a href="#q2">Q2 Quality</a><a href="#q3">Q3 Cost</a><a href="#q4">Q4 Outcomes</a>
<a href="#demos">Demos</a><a href="#claims">Claims</a><a href="#limits">Limitations</a><a href="#refs">References</a></div></nav>
<main id="top">
<h1>GeoReuse-VLA: geometry-addressed KV-cache reuse for vision-language-action inference</h1>
<p class="by">Satyam Mishra · Instructor (Lecturer): Prof. Dr. Sehoon Kim (김세훈)<br>Course: AI.70300 Systems and Applications of Artificial Intelligence and Machine Learning, Fall 2026, KAIST</p>
<p class="lede">Geometry detects stale cache reuse precisely, but on LIBERO-Spatial stale reuse never cost
success and there were only milliseconds to save, so geometry-aware reuse did not pay off.</p>
<div class="btns"><a href="assets/pdf/GeoReuse_VLA_Report.pdf">Technical report (PDF)</a>
<a class="alt" href="assets/pdf/GeoReuse_VLA_Deck.pdf">Slides (PDF)</a><a class="alt" href="#demos">Video demos</a></div>
{video("shift_rollouts_task0_seed7.mp4", "shift_rollouts_poster.png",
       "Three VLA-Cache rollouts recorded 6 Dec 2026 (LIBERO-Spatial task 0, seed 7): no shift, 20 cm camera shift, 10° camera yaw. "
       "After the change every reused head-camera token is geometry-unsafe, and all three still finish the task. Simulation; one frame per policy query.")}
<div class="cards">
<div class="card"><b>{100 * u3[0] / u3[1]:.0f}–100%</b><span>of VLA-Cache's reused head-camera tokens geometry-unsafe after a 3 cm to 20 cm shift</span></div>
<div class="card"><b>{P['georeuse_minus_official']['mean_ms']:+.1f} ms</b><span>GeoReuse vs VLA-Cache per query, live (loaded host)</span></div>
<div class="card"><b>{P['official_minus_full']['mean_ms']:+.1f} ms</b><span>VLA-Cache vs full inference: all the room there was</span></div>
<div class="card"><b>{pa['distinct_successes']}/{pa['distinct_episodes']}</b><span>distinct episodes succeeded, every arm, up to 20 cm and 10° yaw</span></div>
</div>

<h2 id="motivation">Motivation</h2>
<p>A VLA policy such as OpenVLA-OFT encodes two camera images into 512 visual tokens at every query and runs a
7-billion-parameter decoder over them; in our live runs a warmed query took {A['full']['mean_ms']:.0f} ms with full inference.
The head camera barely changes between queries, so token caching (VLA-Cache) reuses the keys and values of patches that look
unchanged. But reuse is keyed by <em>pixel position</em>: when a camera moves, the same pixel shows a different surface.
The wrist camera moves every query.</p>
{fig("motivation_cameras.png", "Head and wrist views at queries 0, 4 and 8 of one LIBERO-Spatial episode (saved simulation frames).", "Head and wrist camera frames")}

<h2 id="method">Method</h2>
<p>GeoReuse keys reuse by the 3D surface a token shows. Per query it captures RGB, metric depth, intrinsics and pose,
back-projects to 3D, re-projects into the cached camera and maps onto the 16×16 token grid. A token is reused in place if
depth agrees within 3 cm, its cached keys and values are <em>transported</em> if its surface moved to another token, and it is
recomputed otherwise. A wrist guard falls back to plain VLA-Cache when the wrist view changes too much, and geometry is bound to
the cache epoch so that geometry and cache always describe the same frame.</p>
{fig("fig_architecture.png", "GeoReuse pipeline per query. Blue steps run on the host CPU, green on the GPU; capture (3.85 ms) and the join (2.04 ms) dominate the overhead.", "Architecture diagram")}
<div class="grid2">
{fig("geometry_decision_wrist.png", "One wrist query: cached and current RGB, metric depth and the per-token decision (0 reuse in place, 122 transport, 134 recompute).", "Per-token decision")}
<div><h3>What is new, stated modestly</h3><ul>
<li>Per-token validity from depth and pose, not pixel similarity.</li>
<li>KV transport: move cached keys and values to the token where the surface now appears (byte-exact gather/scatter; no RoPE re-rotation yet).</li>
<li>A cache-epoch frame contract binding geometry to the cached frame.</li>
<li>A freshness ranking inside VLA-Cache's own reuse budget.</li></ul>
<p class="note">Not new: VLA token caching, depth-aware VLA acceleration and position-independent KV reuse. The contribution is combining
them with a real VLA KV cache and measuring where this helps and where it does not.</p></div></div>

<h2 id="q1"><span class="q">Q1</span>Can geometry tell which cached tokens are still valid?</h2>
<p>Yes. We shifted the head camera once during each episode and joined VLA-Cache's <em>final</em> reused token ids at the first
shifted query with geometry from both queries (tasks 0/1/2/9, seed 7).</p>
{table(("Camera change", "Head-camera reuse unsafe", "Wrist reuse unsafe", "Success (VLA-Cache)"), q1)}
{fig("fig_shift_capture.png", "Geometry-unsafe share of VLA-Cache's final reused tokens at the first shifted query.", "Shift capture chart")}
<div class="note"><b>Why an older trace showed 4.4% under natural motion.</b> The 30 September trace used the upstream rollout, which
passes the current frame as VLA-Cache's "previous" frame, so its pixel test compared each frame with itself and reused
{sc[0]['unsafe']} of {sc[0]['invalid_correspondence_patches']} moved patches. With cache-epoch frames VLA-Cache reused 0 of
{sc[1]['invalid_correspondence_patches']} ({sc[1]['unsafe']}/{sc[1]['post_attention_candidates']} tokens unsafe).</div>
<h3>Wrist mapping: geometry versus optical flow</h3>
{table(("Method", "Median mapping time", "Mean value error", "Fallback slots"),
       [("Calibrated geometry", f"{wm['geometry']['median']:.3f} ms", f"{wt['geometry']['value_relative_l2']['mean']:.4f}", wt['geometry']['fallback']),
        ("OpenCV DIS-FAST", f"{wm['dis_fast']['median']:.3f} ms", f"{wt['dis_fast']['value_relative_l2']['mean']:.4f}", wt['dis_fast']['fallback'])])}
<p>Geometry maps {wm['dis_fast']['median'] / wm['geometry']['median']:.2f}× faster ({wm['geometry']['count']} paired timings, 2,304 destinations per method),
but DIS-FAST preserves values better.</p>

<h2 id="q2"><span class="q">Q2</span>Can we reuse better at the same budget?</h2>
{table(("Ranking at VLA-Cache's exact budget", "Mean value rel. L2", "Mean key rel. L2"),
       [("Observed VLA-Cache", f"{fo['query_mean_value']:.4f}", f"{fo['query_mean_key']:.4f}"),
        ("Freshness (age-only = geometry + age)", f"{fa['query_mean_value']:.4f}", f"{fa['query_mean_key']:.4f}")])}
{fig("fig_freshness.png", f"Per-query value error over {fo['slot_key']['count']} retained slots: freshness lowers it by {100 * (1 - fa['query_mean_value'] / fo['query_mean_value']):.1f}% (one episode, offline).", "Freshness chart")}

<h2 id="q3"><span class="q">Q3</span>Is it cheap enough?</h2>
<p>No. The batched KV copy is exact in {exact}/{len(scal['rows'])} configurations and {ref30 / cand30:.2f}× faster at 30 layers
({ref30:.3f} → {cand30:.3f} ms per operation), but moves were staged in only 24 of 258 historical queries, worth
{budget['local_median_weighted_saving_scenario_ms_per_query']:.3f} ms per query.</p>
{fig("fig_overhead.png", "Historical overhead buckets (overlapping) and verified component savings.", "Overhead chart")}
<h3>Live three-arm run (one A6000, shared and heavily loaded host)</h3>
{table(("Arm", "Success", "Mean ms", "p50 ms", "p95 ms"), live_rows)}
{table(("Paired over six seed × repeat blocks", "Mean ms", "Median ms"), pair_rows)}
{fig("fig_taskc_latency.png", "Latency per arm and paired differences. Engineering run, not certification.", "Live latency chart")}

<h2 id="q4"><span class="q">Q4</span>Does it change task outcomes?</h2>
<p>No. We swept the camera change after query 1 and kept it for the rest of the episode. Seeds 7, 11 and 13 replay identical
rollouts, so each cell is 4 distinct episodes.</p>
{table(("Condition", "Distinct successes (full · VLA-Cache · GeoReuse)", "Wilson 95% per arm", "VLA-Cache head reuse unsafe"), sweep_rows)}
<p>Pooled: {pa['distinct_successes']}/{pa['distinct_episodes']} distinct episodes (Wilson {100 * pa['wilson95'][0]:.0f}–100%),
{ps['distinct_successes']}/{ps['distinct_episodes']} under a shift ({100 * ps['wilson95'][0]:.0f}–100%).</p>
{fig("fig_sweep.png", "Sweep: success per arm with Wilson intervals, and VLA-Cache's geometry-unsafe head-camera reuse.", "Sweep chart")}
<h3>Recorded rollouts (6 Dec 2026)</h3>
{table(("Case", "Reused head-camera tokens unsafe at query 2", "Task"), rec_rows)}

<h2 id="demos">Video demos</h2>
<div class="grid2">
{video("shift_rollouts_task0_seed7.mp4", "shift_rollouts_poster.png", "Recorded rollouts: no shift, 20 cm shift, 10° yaw.")}
{video("reuse_overlay_task0_seed7.mp4", "reuse_overlay_poster.png", "VLA-Cache's reused tokens coloured by geometry: 603 of 603 safe, all on the background.")}
{video("wrist_correspondence_task0_seed7.mp4", "wrist_correspondence_poster.png", "Wrist correspondence: lines show where each surface moved between queries.")}
{video("historical-query-replay.mp4", "historical_replay_poster.png", "Head and wrist views over ten saved queries of one episode.")}
</div>
<p class="by">All videos are simulation replays or rollouts (LIBERO-Spatial task 0, seed 7); playback speed is illustrative.</p>

<h2 id="claims">Contributions: claimed versus achieved</h2>
{table(("Claimed contribution", "Evidence"), claim_rows)}

<h2 id="limits">Limitations</h2>
<ul>
<li>Seeds replay identical rollouts: 4 distinct episodes per arm and condition (Wilson 51–100% per cell); only the pooled 72/72 is tight, and only for these four tasks.</li>
<li>Live timings ran on a shared, heavily loaded host, which likely penalises CPU-side geometry most; idle-host certification was not repeated.</li>
<li>Freshness was measured on one episode, offline.</li>
<li>The model's centre crop is not corrected in the geometry join; moved keys are not RoPE re-rotated.</li>
<li>The 4.4% vs 0% explanation rests on upstream source code and counts; static patch ids were not logged.</li>
<li>Simulation only (LIBERO-Spatial), with privileged depth and pose.</li>
</ul>
<p><b>Next:</b> settings where stale reuse can cost success (more initial states, LIBERO-Long, LIBERO-Plus), a cheaper capture
path, RoPE-correct transport, a learned staleness predictor, idle-host timing.</p>

<h2 id="refs">References</h2>
{bibs}
<footer>All live results are engineering runs, not certification. Numbers on this page are generated from the project's
result files. Simulation assets from LIBERO.</footer>
</main>
"""

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoReuse-VLA</title>
<meta name="description" content="Geometry-addressed KV-cache reuse for vision-language-action inference: results, tables and video demos.">
<style>{CSS}</style></head><body>{body}</body></html>
"""
Path("site/index.html").write_text(page)
Path("site/.nojekyll").write_text("")
print("wrote site/index.html", len(page), "bytes")
