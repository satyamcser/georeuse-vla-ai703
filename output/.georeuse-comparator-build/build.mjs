import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const workspace = '/home/satyam/Documents/AI.703';
const build = path.join(workspace, 'output/.georeuse-comparator-build');
const skill = '/home/satyam/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations';
const { makeSpeakerNotesParagraphs } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const ink = '#10283B', quiet = '#425769', teal = '#007A70', pale = '#E4F4F2', light = '#F8FBFF';
const notes = [];
const raw = 'Local RTX 2080 Ti run, 2 December 2026';
const rawPath = 'runs/georeuse-local-2080ti-20261202T122126Z/result.json';
const expandedPath = 'runs/georeuse-local-2080ti-scaling-20261202T124007Z';
const scalingPath = expandedPath + '/result.json';
const shadowPath = expandedPath + '/wrist-value-shadow.json';
const equalBudgetPath = 'runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json';
const wristDisPath = 'runs/georeuse-wrist-dis-20261202T1541Z/result.json';
const historical = 'Paired cache-epoch production profile, 3 October 2026';
const oldPath = 'analysis/stage1_paired_cache_epoch_production_20261003_report.md';
const recording = 'Historical joint frame and feature capture, 4 October 2026';
const replayPath = 'artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528';

function text(slide, name, value, x, y, w, h, size, color=ink, bold=false) {
  const box = slide.shapes.add({name, geometry:'textbox', position:{left:x,top:y,width:w,height:h},
    fill:'none', line:{style:'solid',fill:'none',width:0}});
  box.text = value;
  box.text.style = { typeface:'Arial', fontSize:`${size}pt`, color, bold, verticalAlignment:'middle' };
  return box;
}
function block(slide, name, x, y, w, h, color) {
  return slide.shapes.add({name, geometry:'rect', position:{left:x,top:y,width:w,height:h},
    fill:color, line:{style:'solid',fill:'none',width:0}});
}
function arrow(slide, name, x, y, w) {
  return slide.shapes.add({name, geometry:'rightArrow', position:{left:x,top:y,width:w,height:26},
    fill:'#75A6A1', line:{style:'solid',fill:'none',width:0}});
}
async function image(slide, file, alt, x, y, w, h, fit='contain') {
  const bytes = await fs.readFile(path.join(build,file));
  slide.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:'image/png',alt,fit,position:{left:x,top:y,width:w,height:h}});
}
function body(title, sub, source) {
  const slide = deck.slides.add();
  slide.background.fill = light;
  text(slide,'Title',title,62,32,1160,64,32,ink,true);
  text(slide,'Subtitle',sub,64,100,1150,55,18,quiet);
  text(slide,'Source',source,64,672,1140,25,10.5,quiet);
  return slide;
}
function cue(slide, title, cues, sources) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({cues,sources});
  notes.push({title,cues,sources});
}
function callout(slide, prefix, figure, label, x, w) {
  text(slide,`${prefix} value`,figure,x,212,w,80,47,teal,true);
  text(slide,`${prefix} label`,label,x,304,w,96,21,ink,true);
}

{
  const slide = deck.slides.add();
  slide.background.fill = ink;
  await image(slide,'cover-primary.png','Historical GeoReuse research capture from the primary camera',640,0,640,720,'cover');
  block(slide,'Cover panel',0,0,640,720,ink);
  text(slide,'Title','Geometry-aware KV reuse',62,140,538,145,44,'#FFFFFF',true);
  text(slide,'Subtitle','RTX 2080 Ti study and comparisons with published baselines',64,322,522,88,22,'#96E4D9');
  text(slide,'Author and date','Satyam Mishra\n2 December 2026',64,526,495,74,17,'#F2F7FA');
  cue(slide,'Geometry-aware KV reuse',[
    'Open with the question. Can geometry guide cache reuse while preserving the decisions that drive a robot policy?',
    'The RTX 2080 Ti experiments exercise saved inputs. The new comparison uses published VLA-Cache and DIS-FAST at two component boundaries.',
  ],[replayPath,rawPath]);
}
{
  const slide = body('Copy speed improves with decoder depth',
    'GeoReuse component replay and RTX 2080 Ti scaling study',raw);
  callout(slide,'Geometry','18/18','Exact geometry selection and risk decisions',64,335);
  callout(slide,'Synthetic','26/26','Scaling configurations with exact cache bytes',422,335);
  callout(slide,'Captured','2.82×','Copy speedup at 30 active layers and 27 moves',780,410);
  block(slide,'Takeaway band',64,486,1150,92,pale);
  text(slide,'Takeaway','Wrist transport improved 17 of 27 values in one saved query.',88,498,1098,66,25,ink,true);
  cue(slide,'Copy speed improves with decoder depth',[
    'Start with the hypothesis. Batching removes per-layer launch overhead, so its advantage should grow with decoder depth.',
    'The 18 decisions come from a saved geometry replay. The 26 scaling rows use profile-matched synthetic caches, with 64 paired timings per row.',
    'The speedup describes one copy configuration. The saved-query fidelity check asks a separate question about the contents that were moved.',
  ],[rawPath,scalingPath,shadowPath]);
}
{
  const slide = body('How geometry guides reuse',
    'Keep each camera record aligned with its query and cache epoch',
    'GeoReuse geometry audit and saved-query replay');
  const steps = [
    ['Capture','Primary and wrist RGB, metric depth, intrinsics and pose'],
    ['Project','Use depth and poses to align patches, then map into model token coordinates'],
    ['Choose','Reuse aligned cache slots, transport eligible slots, or use the established fallback'],
  ];
  steps.forEach(([label,desc],i)=>{
    const x=64+i*397, tag=`Step${i+1}`;
    block(slide,tag+' rule',x,224,335,6,i===2?teal:'#75A6A1');
    text(slide,tag+' title',label,x,245,335,52,26,ink,true);
    text(slide,tag+' description',desc,x,308,340,125,19,quiet);
    if(i<2) arrow(slide,`Arrow${i+1}`,x+347,275,38);
  });
  block(slide,'Fallback band',64,489,1150,104,pale);
  text(slide,'Fallback note','Keep the current frame for the next query. Defer correspondence until selection requests it.',85,500,1105,82,22,ink,true);
  cue(slide,'How geometry guides reuse',[
    'Advance through capture, projection and selection. Explain why a moving camera cannot give a reliable same-pixel correspondence by itself.',
    'The forced refresh preserves verified geometry lineage. If capture or visibility cannot support reuse, keep the established fallback.',
    'Deferral changes when correspondence is computed. Frame capture and retention still happen at the original query boundary.',
  ],['analysis/georeuse_geometry_handoff_20261201.md',rawPath]);
}
{
  const slide = body('Two cameras observe the same task',
    'Historical replay from LIBERO-Spatial task 0, seed 7', recording);
  await image(slide,'query-2-poster.png','Embedded replay poster with side-by-side camera views',64,183,775,436);
  text(slide,'Replay title','Ten saved queries',876,217,326,56,24,ink,true);
  text(slide,'Replay instructions','Click the video to play. Watch the wrist view shift as the arm moves.',876,285,327,122,20,quiet);
  text(slide,'Replay scope','VLA-Cache enabled\nGeoReuse off\nCache-epoch mode',876,429,330,125,18,teal,true);
  cue(slide,'Two cameras observe the same task',[
    'Play the embedded eight-second replay. Point out that the views are 256-by-256 geometry captures and each saved query appears once in order.',
    'The equal hold times are for presentation. They do not imply the simulator or robot moved at the playback cadence.',
  ],[replayPath]);
}
{
  const slide = body('Two kernels preserve the copy snapshot',
    'Captured BF16 tensors from a three-layer decoder prefix',raw);
  const stages = [
    ['Source slots','27 geometry-derived moves'],
    ['Gather','Snapshot the source words before any destination write'],
    ['Scatter','Write each snapshot to its mapped target slot'],
  ];
  stages.forEach(([label,desc],i)=>{
    const x=64+i*397, tag=`KV${i+1}`;
    block(slide,tag+' band',x,239,337,72,i===1?teal:ink);
    text(slide,tag+' title',label,x+15,247,300,53,23,'#FFFFFF',true);
    text(slide,tag+' description',desc,x,336,343,92,19,quiet);
    if(i<2) arrow(slide,`KVArrow${i+1}`,x+347,259,38);
  });
  text(slide,'Layer rule','Layer 2 receives the moves. Layers 0 and 1 stay byte-identical.',64,500,1145,82,23,teal,true);
  cue(slide,'Two kernels preserve the copy snapshot',[
    'Reveal gather before scatter. A separate scratch snapshot preserves sources in cycles and repeated-source moves.',
    'The captured-cache parity check counts all six key and value tensors. Integer word transport preserves BF16 bits on Turing.',
  ],[rawPath,'analysis/kv_batched_copy_probe.py']);
}
{
  const slide = body('The one-layer check showed no median gain',
    'Twelve alternating-order pairs per measurement after six warmup pairs',raw);
  await image(slide,'local-median-timings.png','Two annotated bar charts comparing measured local medians',65,177,1140,355);
  text(slide,'Geometry delta','Geometry  +0.0094 ms/query paired median',69,543,555,43,18,ink,true);
  text(slide,'Copy delta','GPU copy  +0.0010 ms/op paired median',649,543,555,43,18,ink,true);
  text(slide,'Shared GPU scope','Copy timing includes allocations and synchronization. RustDesk shared the GPU.',69,599,1147,35,16,quiet);
  cue(slide,'The one-layer check showed no median gain',[
    'The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.',
    'Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.',
    'Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.',
  ],[rawPath]);
}
{
  const slide = body('The copy advantage grows with active layers',
    'Contiguous BF16 cache, 27 moves per operation, 64 timed pairs per configuration',
    'RTX 2080 Ti synthetic caches matching the saved decoder tensor shape');
  await image(slide,'scaling.png','Paired GPU copy timing by active layer count, showing medians',70,172,1135,348);
  text(slide,'Scaling comparison','30 active layers   0.547 → 0.194 ms/op   •   63 of 64 pairs favored batching',69,538,1147,42,21,ink,true);
  text(slide,'Scaling qualification','At one active layer, batching was slower. Across the full grid, 24 of 26 medians improved.',69,591,1147,46,17,quiet);
  cue(slide,'The copy advantage grows with active layers',[
    'The figure isolates 27 moves and contiguous BF16. Timing includes staging, scratch allocation, both copies and GPU synchronization.',
    'At 30 layers the paired median delta was −0.354 ms/op. The descriptive block-bootstrap interval was −0.356 to −0.350 ms/op.',
    'Across all 26 cells, every byte matched. That includes repeated sources, cycles, BF16, FP32, both layouts, and two untouched layers.',
    'The full sweep tested 1 to 128 moves. GPU allocator peaks across the sweep were 1,368 MiB allocated and 1,470 MiB reserved.',
  ],[scalingPath,'analysis/georeuse_local_2080_scaling.py']);
}
{
  const slide = body('Moving wrist values helps some slots',
    'Historical LIBERO-Spatial task 0, query 2, layer 2 V vectors at 27 staged target slots',
    'Saved same-run decoder prefix and geometry, 4 October 2026');
  await image(slide,'wrist-error.png','All 27 paired relative L2 differences versus the fresh V reference',64,166,1148,350);
  text(slide,'Shadow result','17 improved, 10 worsened   •   Mean relative L2 error  0.939 → 0.896',69,536,1147,45,22,ink,true);
  text(slide,'Shadow qualification','Worst paired increase +0.575. All 27 slots came from one query.',69,593,1147,43,18,quiet);
  cue(slide,'Moving wrist values helps some slots',[
    'The comparison uses the same saved fresh V vector for both errors. Compare the previous value at the target slot with the previous value at the geometry-selected source.',
    'Negative bars favor transport. The mean paired change was −0.0437, but p95 error changed from 1.232 to 1.237. The largest paired increase was source slot 348 to target 299.',
    'The selected slots share one query. This measures V-vector fidelity and cannot establish action agreement, physical correctness, or success rates.',
  ],[shadowPath,'analysis/georeuse_wrist_value_shadow_20261202.md']);
}
{
  const slide = body('The trace left little room for copy savings',
    'Historical move frequency weighted by local 30-layer BF16 paired savings',
    'Instrumented historical GeoReuse trace and separate RTX 2080 Ti component sweep');
  callout(slide,'Demand','24/258','Warmed historical queries with staged moves',64,335);
  callout(slide,'Scenario','0.031','ms/query of modeled copy savings',422,335);
  callout(slide,'Break-even','25.72','ms per positive query to close the gap by copy alone',780,410);
  block(slide,'Budget band',64,485,1150,98,pale);
  text(slide,'Budget context','The historical mean gap was +2.39 ms/query. The scenario covers about 1.3%.',86,503,1108,61,22,ink,true);
  cue(slide,'The trace left little room for copy savings',[
    'The trace contained 234 queries without staged moves, six with 24 moves, six with 32, and 12 with 36. A staged move count does not guarantee a copy was applied.',
    'Weight the local median of the paired time savings at each positive move count by its historical frequency. The resulting 0.031 ms/query is a cross-run scenario.',
    'The gap divided by 24/258 gives 25.72 ms of savings required per positive query. Capture and correspondence join are timing targets for a matched follow-up.',
  ],[scalingPath,'analysis/stage1_paired_overhead_breakdown_20261003.md',oldPath]);
}
{
  const slide = body('Fresher cache wins at the same reuse budget',
    'One LIBERO-Spatial episode, 603 primary layer-2 slots per arm across nine queries',
    'Published VLA-Cache revision a490988 and the archived full-fresh decoder prefix');
  await image(slide,'equal-budget.png','Per-query value fidelity of observed VLA-Cache and both freshness arms',68,166,1144,350);
  text(slide,'Primary values','Mean V error  0.513 → 0.358   •   30.2% lower',70,528,1130,46,22,ink,true);
  text(slide,'Primary qualification','Mean K error fell 31.2%. Geometry and age-only chose the same slots.',70,584,1145,49,18,quiet);
  cue(slide,'Fresher cache wins at the same reuse budget',[
    'Start from the official model’s actual unforwarded layer-2 slots. Give both new rankings exactly the same per-query retention count and static-minus-attention pool.',
    'Every source has known reset and query lineage and exact native cache bytes. The full-fresh target is used only after ranking.',
    'The mean is an equal-weight average over the nine query means. Value error fell in eight queries and tied in the first, when all candidates had the same age.',
    'All 1,010 eligible official-pool observations retained their original patch under the geometry check. The gain here comes from source freshness. The candidate never changes the actual rollout.',
  ],[equalBudgetPath,'https://arxiv.org/abs/2502.02175']);
}
{
  const slide = body('Wrist geometry was faster than DIS-FAST',
    'Nine wrist query pairs, 2,304 identical destinations per method',
    'OpenCV 5.0.0 DIS-FAST and calibrated depth mapping on one saved episode');
  await image(slide,'dis-comparison.png','Wrist value error and warmed single-thread CPU mapping median',60,158,1155,345);
  text(slide,'Wrist speed','0.920 vs 1.384 ms/query   •   1.50× faster mapping',71,518,1135,49,22,ink,true);
  text(slide,'Wrist tradeoff','DIS had lower mean error (0.853 vs 0.863) and fell back less often.',71,582,1135,52,18,quiet);
  cue(slide,'Wrist geometry was faster than DIS-FAST',[
    'DIS is published RGB optical flow. Geometry uses the recorded metric depth and pose. Both map backward, into the same previous cache, with same-position fallback.',
    'Every method is scored on all 2,304 target slots against fresh layer-2 values. DIS moved 1,432 values, geometry moved 834. The geometry p95 was 1.304 and DIS was 1.301.',
    'The timing begins with captured, calibrated inputs and includes assignment. DIS timing includes grayscale conversion and optical flow. There were 288 paired timings.',
    'Geometry had lower error in three of nine queries. A geometry speed win is supported on this component. DIS won on mean fidelity.',
  ],[wristDisPath,'https://arxiv.org/abs/1603.03590']);
}
{
  const slide = body('The historical policy gap remains open',
    'Official VLA-Cache and GeoReuse each succeeded in 24 of 24 historical episodes',historical);
  const cols = [['Official VLA-Cache','205.97'],['GeoReuse','208.36']];
  cols.forEach(([label,value],i)=>{
    const x=70+i*340;
    text(slide,`Historical label ${i}`,label,x,214,315,43,19,quiet,true);
    text(slide,`Historical time ${i}`,value,x,260,315,72,39,teal,true);
    text(slide,`Historical unit ${i}`,'ms per warmed query¹',x,342,315,40,17,quiet);
  });
  block(slide,'Scope background',763,208,436,208,pale);
  text(slide,'Scope heading','+2.39 ms/query',787,224,400,62,29,ink,true);
  text(slide,'Scope detail','GeoReuse minus official VLA-Cache. Four tasks across three seed blocks.',787,304,388,95,18,quiet);
  text(slide,'Pending status','The local replay measured components. Live observer checks and the matched policy run remain pending.',70,462,1125,97,22,ink,true);
  text(slide,'Aggregation note','¹ Mean of warmed episode query times. Deterministic repeats were timing repeats.',70,590,1125,46,14,quiet);
  cue(slide,'The historical policy gap remains open',[
    'Historical policy evidence and local component evidence answer different questions. The historical study used the cache-epoch protocol and recorded 252 and 258 warmed queries.',
    'The three planned policy conditions are full inference, faithful official VLA-Cache, and optimized GeoReuse.',
    'Five of eight engineering gates have passed. The live observer control, resource duration, and frozen matched protocol still need verification before that benchmark.',
  ],[oldPath,'analysis/stage1_gate_ledger_20261201T1225Z.json']);
}

const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(path.join(build,'base.pptx'));
const md = ['# GeoReuse VLA published-baseline comparison', '', 'Speaker notes for the final exam presentation', ''];
for (const [i, entry] of notes.entries()) {
  md.push(`## ${i+1}. ${entry.title}`,'',...entry.cues.map(s=>`- ${s}`),'','**Evidence**','',...entry.sources.map(s=>`- \`${s}\``),'');
}
await fs.writeFile(path.join(workspace,'output/.georeuse-comparator-build/speaker-notes.md'),md.join("\n"));
