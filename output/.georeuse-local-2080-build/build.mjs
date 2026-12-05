import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const workspace = '/home/satyam/Documents/AI.703';
const build = path.join(workspace, 'output/.georeuse-local-2080-build');
const skill = '/home/satyam/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations';
const { makeSpeakerNotesParagraphs } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const ink = '#10283B', quiet = '#425769', teal = '#007A70', pale = '#E4F4F2', light = '#F8FBFF';
const notes = [];
const raw = 'Local RTX 2080 Ti run, 2 December 2026';
const rawPath = 'runs/georeuse-local-2080ti-20261202T122126Z/result.json';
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
  text(slide,'Subtitle','A local RTX 2080 Ti component study',64,322,522,88,22,'#96E4D9');
  text(slide,'Author and date','Satyam Mishra\n2 December 2026',64,526,495,74,17,'#F2F7FA');
  cue(slide,'Geometry-aware KV reuse',[
    'Open with the question. Can geometry guide cache reuse while preserving the decisions that drive a robot policy?',
    'The final local run exercises saved inputs. The cover shows a real historical frame from the simulator.',
  ],[replayPath,rawPath]);
}
{
  const slide = body('The local replay preserved decisions and bytes',
    'The CPU geometry replay and GPU copy check used saved inputs',raw);
  callout(slide,'Geometry','18/18','Selection and risk outputs matched',64,335);
  callout(slide,'Synthetic','48/48','Synthetic GPU parity cases passed',422,335);
  callout(slide,'Captured','27','Moves matched the CPU reference on a captured cache',780,410);
  block(slide,'Takeaway band',64,486,1150,92,pale);
  text(slide,'Takeaway','Both median timings were slightly higher with the proposed paths.',88,498,1098,66,25,ink,true);
  cue(slide,'The local replay preserved decisions and bytes',[
    'Separate correctness from speed. The run preserves decisions and bytes, and the medians do not establish a latency win.',
    'The real-cache check touched one layer of a captured three-layer cache. All other cache bytes also match the CPU reference.',
  ],[rawPath]);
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
  const slide = body('Neither local component improved median time',
    'Twelve alternating-order pairs per measurement after six warmup pairs',raw);
  await image(slide,'local-median-timings.png','Two annotated bar charts comparing measured local medians',65,177,1140,355);
  text(slide,'Geometry delta','Geometry  +0.0094 ms/query paired median',69,543,555,43,18,ink,true);
  text(slide,'Copy delta','GPU copy  +0.0010 ms/op paired median',649,543,555,43,18,ink,true);
  text(slide,'Shared GPU scope','Copy timing includes allocations and synchronization. RustDesk shared the GPU.',69,599,1147,35,16,quiet);
  cue(slide,'Neither local component improved median time',[
    'The left and right panels use different units and scales. Do not sum them into an end-to-end latency estimate.',
    'Read the paired deltas as candidate minus reference. The shared-GPU copy p95 was 1.7932 ms for PyTorch and 0.0900 ms for the candidate, equal to the maximum with 12 samples.',
    'Peak PyTorch GPU allocation was 57.1 MiB and peak reservation was 62.0 MiB across the smoke run.',
  ],[rawPath]);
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
const md = ['# GeoReuse VLA on the RTX 2080 Ti', '', 'Speaker notes for the final exam presentation', ''];
for (const [i, entry] of notes.entries()) {
  md.push(`## ${i+1}. ${entry.title}`,'',...entry.cues.map(s=>`- ${s}`),'','**Evidence**','',...entry.sources.map(s=>`- \`${s}\``),'');
}
await fs.writeFile(path.join(workspace,'output/final_exam/GeoReuse_VLA_Local_2080Ti_Speaker_Notes.md'),md.join('\n'),{flag:'wx'});
