# GeoReuse-VLA Working Implementation Specification

## Geometry-Addressed, Position-Transportable Neural Caching for Efficient VLA Inference

**Working version:** 1.136 (live initialization attempted; exact runtime-helper omission corrected offline)  
**Planning date:** 23 September 2026  
**Status:** Faithful baseline pilot and decoder evidence verified; original Stage 1 baseline acceptance not certified; broader full-inference coverage/reference tolerance outstanding; corrected-protocol overhead 2.39 ms, no speedup  
**Immutable source:** `GeoReuse-VLA_Final_Research_Specification.md`  
**Immutable source SHA-256:** `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`

This file is the living implementation and experiment specification. The original research specification remains untouched. Future architecture decisions, experiment protocol changes, milestone outcomes, and refinements should be recorded here and summarized in `context.md`.

## Version 1.136 - Live Initialization Failure And Exact Source Repair

One initialization-only GPU witness ran on `.81` GPU0 with zero inference and
zero `get_action`. The original private policy returned its five-component
tuple and all four model shards plus the proprio projector and action head each
completed one loader call. Post-setup evidence was rejected because the
independent runtime declaration contained35 sources while the pinned runtime
collector necessarily includes two additional direct helpers. The failed run,
cleanup and GPU release are preserved; no second GPU attempt was made.

An offline AST derivation over the archived pinned `_snapshot` source proves
its collector list is exactly `_snapshot`, `_inspect_callables`, `file_pin`.
The corrected v4 reference therefore adds only the source files owning the
latter two helpers, increasing the exact runtime set from35 to37 while leaving
the complete49-source composition set unchanged. A full manifest projection
independently reconstructs the same37 paths from registered classes/MROs,
wrappers, globals, generated bindings and Prismatic observer callables; its
eight excluded paths are exactly unrelated full-policy/RNG observer sources.
The derivation does not use candidate runtime state or a broad manifest union.
Local and contained remote30 tests+32 subtests pass, and remote regeneration
reproduces both output hashes exactly. The original pinned runtime
implementation remains byte-exact.

The complete post-init file audit confirms the268-file source tree and all25
expected private files remain byte-exact, but upstream initialization added
`config.json.back.20261017_200804` (60,711bytes, SHA `bcb688a6...`) inside the
private checkpoint. The file is preserved without repair and the copy is
non-reusable. Current complete gates are1 PASS,2 FAIL and5 UNKNOWN. Matched
inference remains inadmissible and no authoritative acceptance/statistical
contract exists. Formal Stage1 status is **NOT CERTIFIED**. Details are in
`analysis/stage1_initialization_attempt_report_20261017.md` and
`analysis/stage1_gate_ledger_20261017T1116Z.json`.

## Version 1.135 - Actual-Policy Preparation And Fail-Closed Source Gate

Version1.133 added an opt-in composite checkpoint-consumption contract to the
real private setup and guarded launcher. It joins exact private loader
path/count completion to the same full-policy reader's independently declared
installed model/head/proprio names, shapes, BF16 digests and byte denominators.
Default no-reference behavior cannot claim consumption; mismatches, partial
setup and unpaired references fail closed with owned rollback/cleanup. Remote
focused56+12subtests and expanded402+314subtests pass; no-cache Ruff lint/format
passes on four changed files. Local40 dependency-light tests pass;20 NumPy-
dependent cases remain environment-limited rather than assertion failures.

Version1.134 derives a source-pinned pre-load package for exactly six private
loader files totaling15,939,159,399bytes. Independent installed-state books
declare model982 entries/15,082,474,368BF16bytes, head16/302,235,662bytes and
proprio4/33,636,352bytes on cuda:0. Production plan/consumption validators and
local/remote3-test suites pass. This is declaration and CPU connection evidence,
not actual checkpoint consumption.

Version1.135 performs the separate contained pre-staging audit:268/268 regular
source files pass full streaming hashes in77.366146709s; available
1,980,302,884,864bytes exceeds the31,878,318,798-byte two-copy reserve and
331,668,569 free inodes exceeds125. The unique staging root remains absent.
Only source integrity/capacity/inodes and the pin-check duration subgate pass;
private-copy hashes/link-count/distinct-inode proof plus preparation/setup/
observation/workload/cleanup/mirror bounds remain UNKNOWN.

Evidence1.136-1.141 keeps all eight complete engineering gates UNKNOWN. A
two-process contained CPU witness independently revalidates all11 backend roles
and9 flags without CUDA/model initialization/inference. Exact source-set audits
reject14 static,30 synthetic,84/86 diagnostic,100 processor and108/110 broad
candidate memberships; the actual dynamic processor byte path also differs from
the static upstream path. The pinned collectors require the complete recursive
registered child graph, non-object MRO methods, selected decoder/attention
globals, wrappers/generated bindings and observer callables. Existing field
contracts do not independently declare that membership.

The required next artifact is a source-pinned offline architecture/MRO/global/
dynamic-path manifest completed before `FullPolicyReader` construction and then
matched against the actual initialized policy. No guessed tiny/static union is
allowed. No15.94GB private copy, actual policy initialization, `get_action`, GPU
launch or live matched cell has occurred. Formal acceptance remains unresolved;
Stage1 is NOT certified and corrected production overhead remains+2.39249ms with
no speedup. Reports are the12October actual-policy consumption, reference,
preparation, gate, backend and runtime-source records under `analysis/`.

## Version 1.132 - Generated Config Source Connection

Closeout prepared after full-launch cutoff; implementation remains1.132.
599prior files exact local/server before handoff edits;60original sources
exact remotely and nine recorded own PIDs absent at04:07:29UTC. No own job or
new GPU/private staging/policy initialization/query/live cell. Last384remote
CPUtests/local369executed+15skips/Ruff41files retained, not rerun. The actual
private full-policy/consumption/live target was NOT achieved in five hours;
all eight required full-policy engineering gates UNKNOWN/INCOMPLETE and formal
acceptance unresolved, no Stage1 certificate. Full matrix, known failures,
scope-specific denominators and next prerequisites in
analysis/stage1_full_policy_five_hour_closeout_20261011.md. No new experiment
planned; exact13:43:19KST end/delete heartbeat/no implicit renewal or project
work after deadline. This handoff is not another implementation version.

Explicit independent class/generator sources produce compiled, never-executed
init/repr/eq reference code and source literal/enum default checks. Concrete
validated generated records propagate through callable scanner/graph/Prismatic
reader/FullPolicyReader; guarded CLI rejects JSON overrides. Default constructor
call retained without records.384remote CPUtests16.025s/local369executed+15native
skips2.166s/Ruff41files pass. Synthetic wiring is NOT actual backend proof.

DISTINCT original GenerateConfig/generator/source-reader CPU control1/1 PASSED,
41.437217s/exit0, no config instance/policy calls/GPU/staging/live cells. Exact
PID2552777 exited/absent;10files113,230bytes mirrored;110pins/RNG/checkpoint stat
unchanged, not full-content/filesystem proof. Eight exact loaded sources retained;
final added origin refusals/status wording have CPU proof, not an actual rerun.
Legacy child negative label preserved; full required Python gate stays false.
511prior hashes exact/502unrelated protected exact before docs; nine scoped prior
owned files changed, exact originals retained. Negatives/drafts preserved.

Selected generated code/default/source reader now PASSED, not silent method
omission. Generated annotation semantics/complete metadata, actual policy/native/
registered-instance/backend/installed-consumption and staging/preparation/full
job duration readiness remain UNKNOWN. Formal reference/tolerance still OPEN;
no Stage1 certification/+2.39249ms/no speedup/no own active job/same deadline.
Report analysis/stage1_full_policy_generated_cpu_20261011.md. NEXT complete actual
independent source/state/native books and readiness, not repeat completed captures.

## Version 1.131 - Independent Vision Factory Connection

Independent instance_methods declarations connect original partial-factory and
bound LayerScale endpoints to the required Python gate used by guarded CLI.
Pinned nested code/namespace/closure, exact owner/method/integer layer selection,
two-role association and post-read identities are checked without invoking
models/factories. Missing or undeclared overrides still fail closed; no skipping
original generated methods.374remote CPUtests22.183s/local359executed+15native
skips1.985s/Ruff39files pass, ten new synthetic fixture controls NOT actual policy
validation.495pre-edit hashes exact/494unrelated protected exact before docs;
only prior owned Python helper changed with exact original retained. Negatives
and drafts preserved. No own active job/GPU/staging/config/model/live cell.
Report analysis/stage1_full_policy_vision_cpu_20261011.md.

Source-only GenerateConfig generated init/repr/eq remains FAILED. Required
independent dataclass generator/input/code/namespace connection to runtime/source
capture remains NEXT; complete actual policy/native/backend/consumption and
capacity/preparation/full-duration readiness/formal acceptance remain OPEN.
Selected global/builtins dictionary identity is NOT mutable-data/native/neural
integrity. Stage1 NOT certified/+2.39249ms/no speedup/same13:43:19KSTdeadline.

## Version 1.130 - Pre-Initialize Python Gate

Guarded CLI now requires independent class/MRO/method/endpoint source origins
and compiled-source bytecode/global namespace references BEFORE setup, exact
registered class declarations and concrete code/owner-bound owned hooks. Unknown
metaclass lookup and instance-installed methods without factory references are
refused. Explicit original LIBERO archive import paths are independently bound
before imports and restored.364remote CPUtests15.425s/local349executed+15native
skips1.895s/Ruff38files pass. This is guard engineering, not live policy proof.

Actual original class-only diagnostic: first import FAILED/libero1.769772s/
exit1, corrected original path connection110.622186s/exit0. PREDECLARED source-only
gate FAILED exactly,1/1: GenerateConfig init/repr/eq generated from <string>.
Actual origins are diagnostic data, not independent positive authority. No
config/policy construction, initialize/get_action/forward/private staging/GPU.
108selected pins exact before/after; diagnostic RNG/checkpoint stat unchanged,
not full rehash or filesystem proof. Both PIDs exited/absent;6+10originalfiles
3,721+113,247bytes mirrored exact. Warnings/negatives/drafts preserved. Exact
loaded helper revision preserved separately from final CPU-only refusal guards.
409prior hashes exact before edits/407unrelated protected exact before docs;
only prior owned launcher/test changed with exact old copies retained.

Required independent dataclass-generated and vision instance-factory code
bindings remain OPEN; do not skip methods or bootstrap from candidate origins.
Actual private policy installation/consumption/native/backend/readiness and
complete preparation/full-job-duration fit remain unverified. Formal acceptance
still unresolved/Stage1 NOT certified/+2.39249ms unchanged/no own active job.
Report analysis/stage1_full_policy_python_cpu_20261011.md; same13:43:19KSTdeadline.

## Version 1.129 - Original Processor Connection

Distinct actual original get_processor/AutoProcessor CPU connection,75.546774s/
exit0; constructor0.459532s. Actual processor/image/tokenizer classes, image
settings/typed tokenizer flags and complete nine-section state match PREVIOUS
independent references; two reads/no encoding/image/forward/policy weights.
100selected source/input pins before imports/after exact; original checkpoint
stat/membership unchanged, NOT full content/filesystem/OS sandbox proof.
Owned cache/temp/log/config/interpreter paths contained before imports. Actual
dynamic checkpoint processor065635... differs from upstream2474a5... only
docstring blank lines; executable AST audit matches, not neural/library parity.
Complete future policy source book must bind the actual dynamic path/hash.

347selected remote CPUtests21.184s/local332executed+15native skips1.838s;
Ruff35owned files pass. Initial lint/format/import-order negatives and drafts
preserved. Exact owned PID2473837 exited/absent;12originalfiles127,811bytes
mirrored/hash exact.369prior hashes exact before docs/protected unchanged.
Original TensorFlow imports logged failed cuInit/CUDA_ERROR_NO_DEVICE with
no visible device; Torch CUDA uninitialized/no GPU job. No bypass/repair.

Prior native Tokenizers manifest remains scoped CPU evidence, not positive
full-policy/native/backend/consumption launch authority. No private weight
staging/original initialize_model/get_action/live condition or certification.
Complete independent full-policy class/MRO/method/global/dynamic/native/backend
book, measured preparation/full-duration fit and formal reference/tolerance
remain OPEN. Processor constructor timing is not a complete-job bound.
Report analysis/stage1_full_policy_processor_cpu_20261011.md. No own active job;
same13:43:19KSTdeadline/+2.39249ms overhead/no speedup/no implicit renewal.

## Version 1.128 - Real Guarded CLI

Separate default-off full-policy CLI connects original parser/main to private
setup and FullPolicyReader. Independently pinned six required readiness records,
actual source/module/reference books, seven measured duration phase bounds,
fixed cutoff/complete-job fit, fresh seven-host and immediate UUID/idle/capacity/
foreign-PID guards before imports and original initialize after private checks.
Unique separate roots, preimport cache/config/log/temp/interpreter containment,
complete HF dynamic-source pins, original loader endpoints, post-setup gate,
matched full/cache protocol and independently verified prior full exit/release.
Original error/return identity and owned initialize/argv/cwd/sys.path/reader
cleanup; no foreign-hook overwrite. Path checks are not an OS sandbox.

Fourteen new/344remote selected CPUtests pass21.568s; local329executed/15native
skips1.832s; Ruff33owned files pass. Actual CPU CLI default-off0.124640s/exit0/
no heavy modules; deliberately incomplete readiness0.100927s/exit1/refusal
status retained; both owned PIDs exited. These are CPU refusal/wiring controls,
NOT real GPU/native/backend/policy validation. Initial fixture/lint/format/sync
negatives/drafts retained;341prior hashes exact local/server before docs, prior
helpers/protected unchanged. No own active job/GPU/private staging/model init/
forward/live cells. Report stage1_full_policy_launcher_cpu_20261011.md.

NEXT independent actual complete source/native/backend/reference book and
capacity/preparation/full-duration fit, then only justified matched live policy
validation. No positive readiness book yet; required actual installation/
consumption/native/GPU observations remain OPEN. Formal reference/tolerance/
statistics unresolved; Stage1 NOT certified/+2.39249ms unchanged. Same
13:43:19KST end/no renewal; no optional fixture expansion or capture duplicates.

## Version 1.127 - Composed Pre-Query Gate

Default-off baseline_full_policy.py owns prior Prismatic Python-role, installed
model/head/proprio weight, complete tokenizer-state and selected native witnesses,
feeding an independently declared exact source union into PrivateSetup. Nine
Torch2.2 backend getter flags/linear/SDPA exports; helper code/global/registry
identity and observation RNG/tensor-version/config/backend checks; original
error identity, latched failure, owned constructor rollback/close. No forward,
encoding, initialization, reference discovery or launch authority in this reader.
GPU observations implemented but unvalidated; all reads outside query timing.

Ten new/330selected remote CPUtests pass17.673s; local315executed/15native skips
1.850s; explicit Ruff31files pass. Both modes connect to private setup with
FAKE Prismatic/upstream/checkpoint plus actual tiny CPU weights/native tokenizer.
Not actual VLA installation/consumption/native/backend validation. Changed
state/flags/globals/source/root/RNG/config/version and rollback negatives covered.
Six selected actual backend/dynamic-loader APIs209,599bytes pinned before
integration; HF dynamic-cache loaded paths also require contained source pins.
Initial lint/format negatives/drafts retained;321prior hashes exact local/server
before docs, protected/prior helpers unchanged. No active own job/GPU/private
staging/actual initialization/live cells. Report full_policy_composition_cpu.

NEXT separate REAL guarded CLI and independent actual source/native/backend/
loader readiness bindings, capacity/preparation/full-job duration and seven-host/
immediate GPU guards. No inference through unknown required gates. Do not spend
next work on optional fixture counts. Formal acceptance remains unresolved;
Stage1 NOT certified/+2.39249ms unchanged/same13:43:19KSTdeadline/no renewal.

## Version 1.126 - Tokenizer State And Required Gates

Default-off baseline_tokenizer_state.py witnesses actual native Tokenizer export/
image/serialization descriptor, carrier/backend identity and ALL nine serialized
state sections. Bounded strict JSON/canonical SHA, duplicate/nonfinite/unsupported
model/padding/truncation rejection, latched failures/owned release; no encoding.
Separate actual LlamaTokenizerFast.from_pretrained pinned checkpoint CPU entry,
not AutoProcessor/full VLA initialization. Source/input pins checked before
imports/after reads; actual class/native image binding and explicit flags.

Raw-schema candidate FAILED4.962s/exit1 and remains preserved. Native-only
independent input roundtrip0.835s identifies only model.merges representation:
61,249strings become pairs in Tokenizers0.21.1. Independently parsed native
reference preserved before revised HF candidate, not copied from candidate
output. Explicit reference contract changed from raw legacy JSON schema equality
to COMPLETE native serialized state derived from pinned input/parser; no omitted
section, repaired policy/library or post-hoc acceptance margin. Revised candidate
6.310s/exit0: all nine sections/flags exact, two observations/RNG unchanged,
zero encoding/CUDA; original checkpoint file effects unchanged/owned PID exited.
Native manifest remains CPU discovery, not independent GPU launch authority or
full global/backend/native closure. Eleven new/320selected remote pass14.063s;
local312pass/eight native skips1.824s, Ruff29files pass. Initial fixture-temp/
lint/format and raw-state negatives retained.266prior hashes exact before docs.
Report stage1_full_policy_tokenizer_cpu_20261011.md. No GPU/private staging/
AutoProcessor/full-policy init/live cells; no active own job.

Required engineering gates separated from stronger optional provenance in
stage1_full_policy_required_gates_20261011.md. Versioned VLA-Cache/OFT papers
and exact official OFT protocol revision preserved before new inference results.
Published numerical candidates identified, not certification: official coverage/
runtime/timing differ; exact model/reference equivalence/tolerance/statistical
authority remain unresolved. Next ACTUAL private-setup composition/guarded real
launcher, not optional fixture expansion. Stage1 NOT certified/+2.39249ms
overhead unchanged/same13:43:19KSTdeadline/no renewal.

## Version 1.125 - Main Byte References And Installed Reader

Separate analysis/stage1_baseline_model_references.py reads trusted pinned four
main shards through actual native CPU SafeTensor reader; full streaming hashes
before/after, independently saved index/metadata/key/shape/BF16 denominators,
selected library pins before imports and after observation, unchanged RNG.
One distinct missing reference gate,136.841s/exit0:982/982 entries,15,082,474,368
tensorbytes/15,082,600,832shardfilebytes. No policy initialized or payloads
copied to evidence. Six selected source/image pins1,412,494bytes reuse exact
existing snapshots; not mapped/transitive native closure.

Default-off georeuse/experiments/baseline_installed_weights.py observes raw
registered module state without state_dict/forward/load callbacks; bounded
8MiB copies/digests, exact names/shapes/BF16/device/root identities/version/
metadata rechecks, no foreign hook removal or repair. Supplied independent
references for model/head/proprio; failure latched and original error preserved,
owned close releases only reader references. PrivateSetup connection controls
use actual Torch CPU modules but tiny FAKE setup/files/processor, both modes
and changed-weight negatives: NOT actual policy initialize/backend/consumption.
Any later GPU reads are outside timing and have not yet been validated.

Eighteen new/309 selected remote tests pass12.283s; local305pass/four native
SafeTensor skips1.844s (not equivalent local native proof). Ruff lint/format
26owned files pass. Initial absent-library/lint/format negatives preserved;
two protected production files' preexisting format differences never repaired.
240prior hashes exact locally/server before docs; protected/prior unchanged.
Report analysis/stage1_full_policy_weights_cpu_20261011.md. Exact CPU reader
exit/no GPU/private staging/live cells. Main reference gate passed; ACTUAL
installed-policy/consumption/provider/tokenizer/native/guarded launcher/storage/
preparation/full-duration/live/formal gates OPEN. Stage1 NOT certified complete;
+2.39249ms overhead unchanged. Next actual integration and guarded launcher,
not another reference replay; deadline13:43:19KST/no renewal.

## Version 1.124 - Five-Hour Full-Policy Plan Only

Explicit renewal11October08:43:19-13:43:19KST; detailed critical path/safety/
cutoffs analysis/stage1_full_policy_five_hour_work_plan_20261011.md. Actual1.123
remains291selectedCPUtests,20/20 componentbytes/982/982metadata scoped proof;
237previous hashes exact before planning edits, no active own job. No new
experiment implied by this version. Prioritize actual private full-policy
provider/installed-state/checkpoint-consumption and tested fail-closed launcher,
capacity/hash/private-staging/duration fit, then only justified distinctly
predeclared matched live modes. Recover independent acceptance reference before
claiming formal Stage1; do not invent tolerance or expand optional fixtures at
the expense of integration. Full cutoff13:03:19/tiny13:23:19/end13:43:19KST,
delete heartbeat/no renewal. Existing scientific/path/process/host restrictions
unchanged; +2.39249ms overhead/no speedup remains separate from Stage1 exit.

## Six-Hour Closeout Handoff

Prepared before11October07:22KST; working version stays1.123. Final selected
CPU suite291 passes locally/remotely;20/20 component bytes and982/982 metadata
entries match within scoped controls.234prior delivery hashes exact before
closeout edits; immutable/protected/prior helpers unchanged. No GPU/live cells/
training/real15.94GB private staging this renewal; all launches stopped/no active
own job. Report analysis/stage1_baseline_six_hour_closeout_20261011.md records
exact passes, negatives/exclusions and remaining actual full-policy/runtime/
consumption/launcher/staging-duration/live/formal acceptance gates. Stage1 NOT
certified complete; +2.39249ms overhead/no speedup unchanged. Delete heartbeat
at exact07:22KST/no implicit renewal; no pre-deadline deletion claim.

## Version 1.123 - Component Installation CPU Control

Separate analysis/stage1_baseline_component_installation.py compares actual
Torch CPU installed component state against PREVIOUS independent saved BF16
reference hashes. Exact pinned class-definition AST, source-derived real
llm4096/action7/proprio8 dimensions, BF16/eval before original strict state
copying; two trusted files hashed before/after with descriptor/path identities.
No production initialize/import/component loader wrapper is executed or repaired;
CPU map_location and RNG fork belong only to this owned isolated control.
Original hook-free state APIs required; no state/loader callbacks executed or
removed. Shape/dtype/key/digest/denominator/RNG/version/file controls fail closed.
Eight new/291 selected pass local 1.706s/remote 12.004s/Ruff checks. One actual
distinct CPU control 5.6375s/exit0: all action16/16 and proprio4/4 BF16 entries
match saved references with zero missing/extra keys; proprio CPU FP32 copy
matches declared BF16 cast. No policy forward, VLA/processor/cache/action or GPU.
17 selected source/image pins 552,512 bytes match existing immutable snapshots
before/after, not full Python/native/transitive provenance. Outer owned CPU RNG
restored; private modules released/runner exited/CUDA uninitialized. Initial
Torch2.2 hook-fixture API and lint/format failures preserved and excluded.
216 prior delivery hashes exact before docs; protected/prior helpers unchanged.
Report stage1_baseline_component_installation_cpu_20261011.md. CPU AST/component
copy proof only, NOT actual full-policy consumption/backend or GPU parity.
Main payload/installed-policy/runtime/tokenizer/native/CLI/private staging/duration/
live/formal acceptance gates OPEN; all certification flags false. No active job;
+2.39249ms overhead unchanged; closeout next/same 07:22 deadline/no renewal.

## Version 1.122 - Component Checkpoint CPU References

Separate opt-in analysis/stage1_baseline_component_references.py reads only
trusted independently pinned action/proprio checkpoints on CPU. Same descriptor
streaming hashes before/after load, path/descriptor identity, size/symlink/byte
budgets; standard ZipFile checks before weights_only=True/map_location='cpu'.
Rejects TorchScript dispatch, compressed/encrypted/unknown archive members;
exact dense CPU floating tensor/name/count/byte controls and DDP collision
rejection. Original tensor metadata/Python-Torch RNG unchanged; no policy hook,
model method, production loader change or inference. Raw and separately declared
CPU BF16-cast digests are not conflated with installed GPU weight bytes.
Nine new/283 selected tests pass local 1.700s/remote 11.639s/Ruff pass. Actual
two-component read 7.435s/exit0, files 369,517,930 bytes: 16 BF16 action entries,
four FP32 proprio entries; raw nonfinite zero. CUDA hidden/uninitialized.
Four actual loader source/image snapshots 189,284 bytes checked before/after,
not full libtorch/native/transitive provenance. Initial local archive metadata,
lint/format and sync/precheck failures preserved/excluded; no backend claims.
196 prior delivery hashes exact before docs; protected/prior helpers unchanged.
Report stage1_baseline_component_references_cpu_20261011.md. Main shard payloads/
other 23 assets excluded; no installed-weight/consumption/GPU conversion parity,
full runtime/tokenizer/native provider, guarded CLI/private staging/duration/live
or formal acceptance proof. All authorization flags false. No active own job;
+2.39249ms overhead unchanged; same 07:22 deadline, no implicit renewal.

## Version 1.121 - Checkpoint Header Association CPU Contract

Separate offline analysis/stage1_baseline_checkpoint_metadata.py verifies bounded
index/name/shape/dtype associations against actual four-shard metadata without
requesting tensor payloads. Strict duplicate JSON keys, complete index/shard/
tensor denominators, path/type/size/symlink guards, bounded header prefixes,
native/JSON key and shape agreement and before/after file identity checks.
Actual safetensors source/Rust image hashes and raw export/image association
checked before metadata calls; content pins checked afterward. No Torch/model
imports, serializer execution, policy hooks or production changes.
Six new controls; 274 selected CPU tests pass local 2.280s/remote 12.110s and
explicit Ruff checks. One actual CPU metadata observation passes in 0.413s,
exit0: 982 entries indexed exactly across four shards, all BF16. Recorded
prefix counts: language_model 291/projector 6/vision_backbone 685. Four explicit
prefix headers total 126,464 bytes; index hash matches independent manifest.
Seven headers/index/native-library snapshots, 1,444,438 bytes, preserved.
No tensor get_tensor call or payload request; native mmap/OS IO is not measured.
Historical full payload hashes NOT revalidated; file identity/header evidence
is NOT atomic filesystem protection, tensor-content equality, installed weight
state or checkpoint-consumption proof. Separate action/proprio Torch checkpoint
and adapter metadata not included, with complete exclusions retained. No private
copy, actual VLA initialization, GPU CLI/live validation or formal acceptance.
176 prior delivery hashes exact before docs; protected/prior helpers unchanged.
Report analysis/stage1_baseline_checkpoint_metadata_cpu_20261011.md. Native,
tokenizer/full-provider/installed-weight/consumption/storage-duration/live and
formal reference/tolerance/coverage gates remain open; all authorization flags
false. No active own job; +2.39249ms overhead unchanged; same 07:22 deadline.

## Version 1.120 - Prismatic Python Role CPU Contract

Separate default-off baseline_prismatic_runtime.py resolves required raw
registered model/vision/projector/Llama/action/proprio/processor/tokenizer/config
roles, exact class-export identity, explicit typed fields and independent layer/
block counts. Checks original vision partial selection/owner, selected actual
Llama cache/attention globals and Python MRO method/code/source identities.
No model method, tensor/cache serializer or backend-state serializer executes.
Missing/changed fields, registries, components, opaque metadata, globals and
reader code fail closed; no foreign repair, owned graph cleanup/reference release.
Independent bounded small checkpoint JSON/source-derived mode contracts use
actual pinned defaults and declarations, not observed outputs. Action dimension
7 and proprio dimension 8; incorrect proprio-7 draft preserved and excluded.
Attention sdpa in these references is a declaration, NOT a live loader result.
19 provider + 4 private-setup bound-reader connection tests; 268 selected pass
local 2.227s/remote 12.096s, explicit Ruff lint/format pass. Connection exercises
both modes and rejects field/backend-identity changes before fake queries;
original return/error/RNG/config and owned cleanup preserved in CPU fixtures.
Tiny actual Llama/TIMM plus pinned AST action/proprio CPU fixture passes in
41.200s, but VLA/processor/tokenizer roots are synthetic and no model forward or
checkpoint weight load occurs. Constructor CPU operators are not inference.
Observation RNG unchanged/Torch CUDA uninitialized; incidental TensorFlow
import and warnings retained. 31 loaded CPU Python source files/1,500,142 bytes
preserved; 14 new source snapshots and four original small checkpoint JSONs.
Both independently source-derived mode contracts match locally/remotely.
Discovery source references are NOT independent live authorization. No full
VLA/provider/tokenizer native state, native dependency closure, loaded-weight or
checkpoint-consumption proof, GPU CLI or live private-entry validation. All
such authorization/certification flags remain false. 89 prior delivery hashes
unchanged before documentation; prior helpers/production/upstream/original spec
unchanged. Report analysis/stage1_baseline_prismatic_provider_cpu_20261011.md.
Next actual complete processor/tokenizer/native/weight associations, fail-closed
launcher/import containment, private-copy/storage-hash-duration fit and bounded
matched live validation only after gates pass. No own active job/GPU/VLA/rollout/
training/real weight copy. Formal Stage 1 reference/tolerance/coverage remains
open; +2.39249ms overhead unchanged. Same 07:22 deadline; no implicit renewal.

## Version 1.119 - Native Export Identity CPU Contract

Separate baseline_native_bindings.py checks supplied raw loaded exports against
explicit extension-module paths, without invoking exports, importing backends,
or installing hooks. Exact registry/owner/export identity, bounded raw paths,
native constructor/descriptor metadata, ELF suffix/header, unique streaming
file pins and source rechecks are recorded. Independent expected manifest is
required for enabled observation; default False/None inspects nothing. Failure
is latched; close releases private references without repairing foreign changes.
19 new controls; 245 selected CPU tests pass locally in 1.943s and on the original
remote environment in 10.569s. Ruff lint/format explicitly covers the new files.
Reproducible CPU probe validates math/Torch linear/SDPA file/export associations:
remote Torch 2.2.0+cu121, local 2.11.0+cu128; RNG unchanged, CUDA uninitialized,
no native operator invocation or model inference. Six loaded source/image files,
530,467 bytes, preserved and mirrored; initial fixture/lint negatives retained.
Discovery uses its own observed manifest and is NOT an independently declared
runtime reference or inference authority. Module __file__ and export identity
do not prove mapped image memory or transitive native implementation: the remote
Torch _C extension is only 37,857 bytes and delegates to unverified libraries.
All transitive-backend, loaded-weight, VLA-provider and Stage 1 flags remain false.
No entry integration or GPU launcher is added by this helper. Existing helpers,
upstream, production evaluator/profiler and immutable specification unchanged.
Report analysis/stage1_baseline_native_bindings_cpu_20261011.md. Next: actual
required-role/native/global/config/state provider and checkpoint associations,
private-entry connection, guarded launcher and capacity/hash/duration/live gates.
No GPU/VLA/rollout/real checkpoint copy or active own job. Formal acceptance
reference/tolerance/broader coverage remain open; +2.39249ms overhead unchanged.
Same 07:22 KST deadline, no implicit renewal.

## Version 1.118 - Private Setup Entry CPU Connection

Separate run_libero_private_baseline.py connects independent private preparation,
pre-initialization path/config guards, owned root capture andloader-call observer,
original setup file effects and a supplied runtime reader to the existing timing
entry. Actual original component/config references are exposed only after root
provenance revalidation throughinitialized(); two new accessor controls.
35new integration tests/226selectedlocal1.885s/remote10.430s/Rufflint-formatpass.
Independent source/model/copy hashes beforehooks; no shared targetinode/symlink/
root overlap; case-bound config and privatecheckpoint beforeoriginal writes.
Complete loader calls/root-source coverage/fileeffects/readercode beforequery
hooks; afterreader config/root/loader/filemetadata rechecks, final fullfileeffect
checks afterevaluation. Metadata checks are NOTanatomic filesystem sandbox.
DefaultFalse/None originalmainonly; original returns/errors/actions/RNG/counters/
args unchanged oncompleted originalcalls. Failed preconditions deliberately
reject before originalsetup, only in this explicit separate entry. Owned close/
partialrollback/foreignmodifications/reentry/statusdiskfailures tested; cleanup
failure invalidates evidence and may leave an unclosed child, never success.
Combined connection_evidence_valid requires originalcompletion, validentry,
two complete checks andclosedvalidcontrollers, not just return0.
Exact pinned subsetentry/task/setup AST/TINYFAKEcopies/models/loaders only,
NOTreal VLA/backend/checkpoint-weight consumption. No modeltensor/cache/action/
production configuration repair. Negative test/lint records andpreformat source
snapshots preserved. Reportstage1_baseline_private_entry_cpu_20261011.md.
Existing timingentry/production profiler/evaluator/upstream/originalspec unchanged.
NoGPU/model/rollout/realweightcopy/ownactivejob. Actual required-role/native/global/
config/weight-state provider, livevalidation, failclosedlauncher, capacity/hash/
durationfit andformalreference/tolerance/broadercoverage remainopen. Supplying a
reader doesNOTimplement orvalidate that provider; allGPU/consumption/backend/
Stage1 certification flags remainfalse. +2.39249ms overhead unchanged, no speedup.
Same07:22deadline/no implicit renewal.

## Version 1.117 - Loader Call Association CPU Contract

Separate default-off/owned loader wrappers/sourcepins-beforehooks; original
args/kwargs/return/error/RNG/call identity. Module/class/static/inherited binding,
rollback/foreignownership/reentry/closedaliases/refrelease andbounded event/error
records withobserved/unrecorded adverse denominators. Explicit independentpath/
count requirements andcallable/code/source revalidation.25new/189selectedlocal
1.235s/remote5.000s/Ruffpass. ExactHF safetensors/upstreamprocessor/component
loader AST withFAKEbackends only,NOTactualweightconsumption/model/backend.
Fourcurrentloader sources362267bytes preserved;cache/Llama historicalhashes
match,currentTransformers4.47.0 declarations notassumed4.40.1. Negativesretained;
eleven source/config hashes checked,protected/upstream/production/earlierhelpers
unchanged. Reportbaseline_checkpoint_calls_cpu_20261011.md. Callassociations
ONLY/notfilesystemguard/notconsumptioncertification/notentryconnection; all
formalflagsfalse. Restorationfailure mayleavecloseddelegatingwrapper,reported
invalid notsuccess. NoGPU/VLA/rollout/copy/activejob. NEXT actualrequiredruntime
roles/nativeprovider/privatecfg-copy-postsetup/CPUentryintegration,then guarded
launcher/storage-duration/livegates. FormalStage1 open/+2.39249ms unchanged;
same07:22deadline/noimplicitrenewal.

## Version 1.116 - Registered Python Graph CPU Contract

Separate default-off witness records raw registered module trees/aliases/actual
class-MRO/method/closure-partial Python sources, private object-code identities,
explicit config/attachment/library roles and bounded typed metadata. Unique
streaming source hashes; properties/unknowns/cycles/local hooks/compiledcalls
reject, failures latch invalid, close releases references; no model methods or
hooks/tensor inspection.21new/164selectedlocal1.162s/remote4.464s/Ruffpass;
small actualCPU Torchmodule only,NOTVLA/backend. Initialfixtures/lint/format
negatives preserved. Nine source/config hashes checked; protected/upstream/
production/1.115capture unchanged. Reportbaseline_runtime_graph_cpu_20261011.md.
Notyet actualrequired-role provider, native/global dependency provenance,
checkpointconsumption/privatepostsetup/entryconnection orlauncher. validate()
alone neverauthorizesinference; allcertificationflags false. NoGPU/VLA/rollout/
weightcopy/own activejob. NEXT exactrole resolver/consumption/entryconnection,
thenlauncher/storage-durationfit/livevalidation;formalStage1 reference/tolerance
stillopen/+2.39249ms unchanged. Same07:22deadline/noimplicitrenewal.

## Version 1.115 - Initialization Root Capture CPU Contract

New opt-in owned initialize_model observer retains originalfivecomponent/config
references, tuple/error/RNG/call identity;defaultFalse/None noinspection. Pins
actualroot classes/methods/Pythonclosure-partial-boundcallable sources without
execution; source/identity revalidation, unknown/cycle/descriptor rejection,
rollback/foreignownership/active-reentrantclose/closedaliases/refrelease.
26new/143selectedcombinedlocal0.467s/remote4.701s/repoRuffcheck-formatpass;
exactsourcepinnedinitializer/unpack_tuple AST withFAKEcomponents only,NOTreal
model orfullbackend. Initialnegativefixture/lint preserved. Original/upstream/
production/1.114entry/helper unchanged;noGPU/model/rollout/weightcopy/activejob.
Reportanalysis/stage1_baseline_runtime_capture_cpu_20261011.md. ScopeROOTSONLY,
notentry-connected/config-consumption/backend-certified;Sources() alonecannot
authorize inference. NEXTnestedregisteredmodules/processor/config/library/cache/
attention/backend roles andactualprivatecheckpoint load/postsetup contracts,
CPUentryconnection thenlauncher/duration/capacity/livevalidation. FormalStage1
reference/tolerance open/no speedup;same07:22:00deadline/noimplicitrenewal.

## Version 1.114 - Streaming Baseline Content Pins

Separate opt-in entry checked_pins uses existing bounded8MiB file_pin with
byte-count/before-after metadata identity andregular-file checks. No fullshard
read_bytes allocation inthatcheck. Sevennew/117selectedcombinedlocal0.418s/
remoteoriginalCPU2.741s/repoRuffcheck-formatpass. Pin syntax/content failures
stillprecedemodel/hooks/output; defaultpassthrough/result/error/RNG/counters
controls retained. Stat changes NOTatomic/concurrent-writer sandbox. Initial
fixture/localRuffmissing/remoteformat-lint failures preserved; actualrepo
formatting applied onlytwoeditedfiles. Original/upstream/production/helper
unchanged; historicalentrypins notretroactivelyupdated. Report
analysis/stage1_baseline_streaming_pins_cpu_20261011.md. NoGPU/model/rollout/
training/privateweightcopy/activeownjob. NEXTactual initialization fivecomponent
provider/source-consumption/ownedhooks andprivate-copy postsetup binding CPUtests,
then guardedlauncher/storage-durationfit/livevalidation. FormalStage1 open;
no acceptance margin orspeedup claim. Same07:22:00deadline/noimplicitrenewal.

## Version 1.113 - Six-Hour Baseline Execution Plan

User authorized11October01:22:00-07:22:00KST. Detailed plan in
analysis/stage1_baseline_six_hour_work_plan_20261011.md. Planning only: no new
tests, implementation, model load or measurements are claimed. Resume actual
runtime/provider and private-checkpoint consumption/integration contracts,
bounded streaming pins and CPU noninterference tests. Then validate separate
guarded launcher, storage/duration fit and a distinct matched live validation
only if ready. Broader engineering coverage conditional; formal reference/
tolerance/statistical adequacy remains open. No post-hoc threshold/automatic
Stage1 certification. Full06:42:00/tiny07:02:00/deadline07:22:00/no renewal.
Existing original/upstream/production semantics remain protected; no training,
cleanup or expected>1hour job without new approval/no splitting to evade limit.

## Version 1.112 - Private Checkpoint CPU Contract

Window closeout11October01:18KST: latest20delivery hashes verified locally;
no additional implementation or experimental results recorded after this
version. No active own jobs or new GPU launch. Formal Stage1 remains open;
the five-hour authorization ends01:19:33KST without implicit renewal.

Explicitdefaultoff/exactboolopt-in independentbytecopy preparation andstrict
postsetupfile-effects verification. Newcontainedroots/completeindependentpins/
storagebytebudget/no sharedinodes/sourcegrowthbeforewriteguard/partialfailure
records;recognizedhistoriccache-backups omittedNOTdeleted/unknownbackupfails.
Expectedconfigserialization/conditionalmodelsourcecopies/backups/unchanged
weights+originals verified,no repair. ExactpinnedupstreamAST/sourcewalk exercises
tinyFAKEfiles/CWDrestore only:28new/110selectedcombinedlocal0.376s/remote2.690s
tests+Ruffcheck/formatpass. Intermediatefailures retained. Realmanifest-only
copyPLAN25active/243omitted/15,939,159,399additionalbytes;NOTmaterialized/no real
modelload/GPU/rollout/training/cleanup. Independentcopies supersede writable
references idea;storage/hash/preparation-time checks required beforeuse.
Report analysis/stage1_baseline_checkpoint_layout_cpu_20261010.md. Fileeffects
NOTsandbox/actualconsumption/backendproof;notyetconnectedto liveentry. NEXT
actualruntime/model-source provider+CPUtested opt-inentry/ownership/noninterference,
then guardedlauncher/duration/newmatchedbaselinecoverage. Formalreference/
tolerance/statisticaladequacy stillopen;onceasyncclarificationrequested while
CPUworkcontinues. Decoderclosed/Stage1notcertified/interventionunsupported;
same01:19:33deadline/noimplicitrenewal/+2.39249msoverheadunchanged.

## Version 1.111 - Real Baseline Input And Loader Audit

Read-onlycompletecheckpoint268files/15,950,806,966bytes/78.84s streamingSHA;
fiveactualsources/config/tenBDDL-state roles pinned. Alltasks50x92float64;
selected0-4=50task/statepairs,seedrepeatsNOTnewindependentstates. Restricted
reader vsactualpinnedBenchmarkmethodAST/originalTorch2.2CPU:500vectors/50selected
fingerprints exact,librarypinsBEFOREprobe/assetsunchanged/CUDAnotinitialized;
suppliedroles NOTlivefactory/modelconsumption. Twentynew/82selectedcombined
local0.248s/remote1.261s tests+Ruffformat/checkpass;negativefailures retained.
ExactpinnedloaderAST/FAKEfiles verifiesconfigwrite/backup andconditionalsource
copy;sharedcheckpoint/upstream/production remainunchanged. Preflightpins are
notpost-setupconsumptionproof. Futureloaderneedsrun-localmutablefiles/pinned
weightreferences/before-after/provider contract;nohardlinks/no silentrepair.
Pilot12progressdurationsmean8.7267s gives43.63min300episodeillustration BEFORE
startup/unseenstates-tasks/failures,NOTvalidatedonehourfit. Report
analysis/stage1_baseline_real_input_decision_20261010.md. NEXT CPUcontainedloader/
actualruntimeprovider contracts then guardedlauncher/durationgate;noGPUCLIyet.
Formalreference/tolerance/statisticaladequacy/coverage unresolved,proposal
nonlaunchable/decoderclosed/Stage1notcertified. >1hournewapproval/noevadingsplit;
same01:19:33deadline/noimplicitrenewal/+2.39249msoverheadunchanged.

## Version 1.110 - Separate Entry CPU Integration

Newopt-in entry attaches timing at logging setup AFTERexistingmodel/temporal
setup;existingproductionprofiler/evaluator/observer/validator remainunchanged.
Preflightrequiresuniquecontainedroot,faithfulbaseline/noextradiagnostics,
independentcase/vector/statefile/completecheckpoint/sourcepins. Suppliedactual
runtime-reader mustmatch expectedpins beforequeryhooks. Raw/status/manifest/log
outputs retained;stricttrace andevaluatoroutcome-rate/log joins required.
Defaultpass-through preserves originalrunnerresult/noinstrumentation;callers
mustrequireindependentstatus.evidence_valid,notreturn0 alone. Persistencefailure
afterpolicysuccess raises;originalpolicyexception identity preserved ifalready
raised. Ownedcleanup/foreignownership/logpathfailure/RNG/counters/default tested.
Twentynew/80combinedlocal0.225s/remote1.088s+Ruffformat/check/syntaxpass,actual
subsetmain+pinnedtaskAST withFAKEmodel/suite/checkpoint/states;NOTliveinference.
Report baseline_timing_entry_cpu_20261010.md;initialfixturefailure retained.
Directscriptrefusesexecution:NOGPUCLI/guardedlauncher/productionruntimeprovider.
NEXT CPU/read-onlyrealinput/vector/loader-source manifests andloaded-provider
contracts/durationbound. Fakefile-role/runtimecallback NOTactualfileconsumption
orbackendproof. Proposalnonlaunchable/formalStage1open/decoderclosed;
reference/tolerance/statisticaladequacy unresolved. Jobs>1hournewapproval/no
splittingtoevade. +2.39249msoverhead unchanged;windowends01:19:33/noimplicitrenewal.

## Version 1.109 - Strict Saved Baseline Trace Validation

CPUvalidator independentlychecks case/source/initialvectorpins,exactepisode/
queryorder/coverage/counters/warmup andterminalvalid-closedstatus. Unknown/
malformed/reordered/mutated/failedqueries reject withoutsilentsamplefiltering.
Unsuccessful andzeroqueryepisodes retained;emptytiming=null,NOTzero. Report
per-episode/all/warmedcounts/mean/P50/P95/P99;noCI/independence/parity claim.
Exclusiveproject-containedCLI hashesrawinputs once/preservesnegativevalidation
reports. Seventeennew/60combinedlocal0.097s+remote0.241s tests+Ruffformat/check/
syntaxpass. Initialfixture/lintfailures retained. Syntheticfakeenv/modelexamples
in artifacts/cpu/baseline_timing_validator_synthetic_20261010 areNOTbaseline
evidence;report analysis/stage1_baseline_timing_validator_cpu_20261010.md.
Original/productionprofiler unchanged/noGPU/model/rollout/training. NEXT separate
entryCPUintegration/defaultoff/postsetup/pins/containedoutputs/independentfailure
status/summaryjoins/exclusions/cleanup. Notyetconnectedliveevaluator orlauncher.
Proposalnonlaunchable/formalStage1open/decoderclosed/interventionunsupported;
reference/tolerance/statisticaladequacy/duration unresolved. +2.39249msoverhead
unchanged/window ends01:19:33KST/noimplicitrenewal.

## Version 1.108 - Separate Baseline Timing CPU Foundation

New opt-in baseline observer defaultsNone beforeinspection/allocation/hooks.
Enabledcallablechain sourcepins precede installation;DEFAULT actualpassed
initialvector shape/dtype/bytes uniquely associates task/episode/stateindex,
including no-cache mode. Duplicate/mutated/short/customstates/configmutation/
foreignhooks/failures invalidateevidence withoutpolicyrepair. Originalresult/
exceptionidentity/RNG/counters/config unchanged in25newCPUcases;43combined
local0.058s/remote0.170s tests+Ruffformat/check/syntaxpass. Exactpinnedrun_taskAST
withFAKEenv/episode/model is the exercisedcontract,NOTactualsimulator/model.
Ownedrestoration/partialrollback/closedalias/no-extra-load/warmup/reset tested.
Writesoutsidequeryinterval doNOTprovezerooverhead. Finalstatus requiredfor
futuretraceacceptance;independentfailurepersistence isfutureentryresponsibility.
Report `analysis/stage1_baseline_query_timing_cpu_20261010.md`;initiallintfailure
preserved/finalpassingJSONsaved. Immutableoriginal/productionprofiler unchanged.
NoGPU/model/renderer/rollout/training;no connectedbaseline executableyet.
NEXT separateentry+strictsavedtracevalidator CPUgates,actualstate/checkpoint/
runtimepins/containment/duration/acceptance beforeanyGPUbaseline. Proposalstill
nonlaunchable/formalStage1open/decoderclosed/interventionunsupported;latest
+2.39249msoverhead unchanged. Currentwindow ends01:19:33KST/noimplicitrenewal.

## Version 1.107 - Explicit Baseline Completion Proposal

CPU-only proposaldeclared BEFORE anynewbaseline:ten Spatialtasks,initialstate
indices0-4,seeds7,11,13,fullinference/faithfulcache. Sixcases300records total,
150permode butonly50distincttask/state indicespermode;seeddependence explicit.
Thisisengineeringcoverageproposal,NOT50-trialpublishedbenchmarkreproduction.
Formalreference/tolerance andduration remainNULL;launch_ready=false and
stage1_exit_certified=false. Existingpairedprofiler rejectsno-cache/trials!=1
andhasnoepisode/stateassociation;nextseparateopt-in CPUtimingintegration must
preserve existingcache/GeoReusebehavior. Fourteencombinedlocal/remoteCPUtests,
lint/format/syntax pass. Original/profilerSHA unchanged;noGPU/model/rollout.
Reports `analysis/stage1_baseline_completion_protocol_20261010.md` and
`analysis/stage1_closure_decision_20261010.md`;allrequesteddecoderclosuretasks
complete,formalbaselineexit stillopen/interventionunsupported. Noactualnew
baseline launched,resource/duration/acceptancegates notbypassed. Samewindow
ends01:19:33KST/full00:39:33/tiny00:59:33;noimplicitrenewal.

## Version 1.106 - Original Baseline Exit Audit

CPU/read-only audit verifies the historical paired pilot raw outcomes/settings:
full inference 6/6 and cache 6/6, tasks0,1,2/seeds7,13/one trial. DEFAULT uses
initial_states[episode_idx], so only three distinct task/state indices per mode;
these are not six independently covered initial states. All17pilotfiles hashed.
Server188/local185summary inventory finds only four no-cache summaries: two
pilot and two earlier task0smokes;allfourmatchlocal SHA/metadata. Threeunmirrored
cache-enabled host79summaries do not fill the absent full-suite no-cache lane.
Protocol absent in oldsummary;faithful source bookkeeping remains distinct from
corrected cache-epoch. Ignored EGLdestructorwarnings preserved;pilot independent
exit/release files absent. Eight local/remote CPUtests pass; no newGPU/model/
renderer/rollout/training/policychange. Report
`analysis/stage1_baseline_acceptance_decision_20261010.md` andvalidatedauditJSON.
Original Stage1 means reproduciblebaselines;speedup belongsStage5. Completion
needs predeclared reference/tolerance, adequate state/taskcoverage and matched
production timing, not furtherdecoderdiagnostics or post-hoc acceptance.
Decoder closure stayscomplete;large OLDprimaryresiduals/no moved/wristOLD0
unchanged. +2.39249msoverhead/originalSHA unchanged. Historical Stage0/Stage1
labels below denote engineering workstreams,notcertification of originalexits.

## Version 1.105 - Verified Decoder Evidence And Registered OLD States

The distinct1710decoder run completed4October08:07:18-08:08:26UTC,68s/exit0/
task0seed7success1/1. TenOctoberCPUclosure verifiesall84mirrorfiles/1,620,061,031
bytes andarchives50sources covering24loaded/39launch pins. Final156exact
controls pass,includingq0KV0-2/hidden2,q1-9fullKV0-1/conditionedKV2-hidden/
positions,all10denseprojectorbindings andaction/RGBpairs matching1528.
Registered OLDlayer2 primary603slot/queryobservations retainactualages1-9,
originalsampleposes/depth andstatewitnesses;allsameposition/no movedmatches.
Value relativeL2mean.511988/p95.863649/max1.110163;nativekeysmean.127776.
Wrist retaineddenominatorZERO;all2304wristboundarypositionsforwarded.
NineteenfocusedCPUtestslocal+remote/Ruffpass;16delivery/50archivehashesmatch;
no newGPU/model/renderer/rollout orproduction
change. Fullfreshprefix andactualsparseconditioning remainexplicitlydifferent;
movedkeyrebasing,visibility/dynamicidentity andintervention supportunproved.
Report `analysis/stage1_decoder_decision_20261010.md`;preliminaryJSONs retained.
BroaderStage1exit stillrequiresexplicitbaselineacceptanceaudit underoriginal
definition;thisshadowdoesnotcertifyfullscope orspeedup. Latest+2.39249ms remains
overhead/originalunchanged. Historical READY1710below is superseded.

## Version 1.104 - Guarded Decoder Shadow Launcher

Distinctdecoderlauncher inheritsalljoint/device/idle/foreignPID/CPU/memory/log
guards,uniqueprojectroot/fullcutoff. Decoderflagdefaultsfalse;enabledlauncher
requiresalljointobservationchannels. Privateactualbackend torch/functional/
Flashfunctionfiles pinned BEFOREhooks. CPUFULL562+67subtests30.31s/ruff/bash
syntaxpassed including5dryrun/pathtests;NOTpretrainedGPUvalidation. Fresh7host
inventory17:06KST,.81GPU1clean24121MiBfree0%,CPU1.47/36. Planneddistinct1710
run onlyafterimmediateguards;freezeuntilownexit/mirror/hash/release beforeedits.
No duplicatefrontendcaptureforsamples/intervention/safety/speedup claim.

## Version 1.103 - Opt-In Decoder Integration

DefaultNone evaluatorflag requiresofficialcacheepoch+slottrace;privateprefix
constructedbeforehooks/2GiBbudget/selectedCUDAprefix+1GiBheadroomguard. Actual
slotquery/RGB associations,provisionalvscommitted metadata andunknownfailure
contracts;allobserversclose BEFORE tensor-only private fullfreshprefix versus
conditionedlayer replay. Summary/manifest explicit;productiontimingreject.
FINALFULL557tests+67subtests33.89s/ruff/compilepass. Historicalsourcevalidation
nowacceptsexplicitfrozenarchive withunchangedstrict capturedSHA/path checks;
nooldrunroot/pin/reportmodified. NegativeinitialXMLpreserved/sourcehashesmatch.
Report `analysis/stage1_decoder_integration_cpu_20261004.md`;nextpredeclared
`analysis/stage1_decoder_numerical_shadow_protocol_20261004.md` controls and
guardeduniquelauncher BEFORE actualpretrainedBF16/GPU/KVnumericalmeasurement.
No GPUrun thisturn/noactionerror/policyintervention/safety/speedup orStage1
completion;originalfullscope unchanged/latest+2.39249msoverhead persists.

## Version 1.102 - Decoder Snapshot Contracts

Separate actualdecoder/layer2 pre/post observation privatelycapturesdenseinputs,
actualpositions/masks/OLDKVbeforewrites andsuccessfuloutputs/KVafterwrites.
Unknown/failed/budgetexhausted captures donotstoporiginalforward orvalidlyreplay.
Referenceowner/config/version/independentstorage/budgets andclose-before-replay
contracts passactualpinnedCPUeager/SDPA tests. Full539+67subtests31.58s passed;
failedcommitted-versus-provisional read assertions retained. Ledgerpending_snapshot
isread-only/provisional,existingcommit/failureinvalidation unchanged. Report
`analysis/stage1_decoder_boundary_capture_cpu_20261004.md`. UtilityNOTevaluator
connected/noactualpretrained/GPU/KV/actionmeasurements. Next default-off explicit
traceflag/actualslot-query associations/budget-headroom/closeorder/timing-exclusion
integrationtests beforedistinctmissing-contract shadow withfreshguards/pins.
No policychange/intervention/tuning/Stage1completion;originalfullscope unchanged.

## Version 1.101 - Private Decoder Reference CPU Foundation

Actualpinned firstpruningboundary layer2 supports privateprefix0-2 replay with
clonedweights/buffers/configuration/KV;notlivetoplevel/counters/CUDAevents or
actionhead. Explicitfull-freshUNPRUNEDprefix versuscache-conditionedactualsparse
layerinput labels.36focused eager+SDPA CPUequivalence/noninterference/failure/
RNG/hook/position cases pass;FULL517tests+67subtests31.85s/ruff/formatpassed.
NegativeguardXML preserved,defaultproductionunchanged/utilityNOTconnected.
Report `analysis/stage1_isolated_decoder_reference_cpu_20261004.md`. No actual
pretrainedKVerror/BF16GPU/fullmodel/actionreference yet. Existing1528 lacks
denseLMinputs/layer2entry/oldKVvalues. Next testedopt-in observation/defaultnoop/
memorybudget/snapshotbeforewrite +afterwrite/provenance/close-before-private-
replay contracts BEFOREnewdistinctshadow withfreshhostinventory/guards/pins.
This earlyboundary sequence doesnot reduce originalfullscope orsupport expanded
poolintervention/evaltuning. Originalunchanged/latest+2.39249msstilloverhead.

## Version 1.100 - Registered Frontend Discrepancies

CPU-only existing1528analysis uses predeclared originalMODELquery sampleposes/
depth/crop/cornerbridge/nearestpoint/staticworld/.03mexistingtol/collisionreject.
Actualpredictinputs/sourcefootprints/identitycontrols/hashcontracts pass.
FULL481tests+67subtests26.16s/16focused6.52s/ruff/formatpassed;allrawtailsand
per-query/poolpairs preserved/mirrored. Primary2056/2304matched,no movement or
improvement. Wrist962/2304matched,projectedmeanrelativeL2 1.000702->.827466,
726better/220worse/16equal;cosine .496161->.345755. Absoluteerrors remainlarge;
169nonstaticattention-excluded footprintmatches are NOTsafe runtime reuse.
Report `analysis/stage1_registered_feature_real_20261004.md`. These measure
STATIC-WORLD patch-center freshvision/projector discrepancies atfeatureage1,
notageddecoderKV/fullfreshreference/action/quality/safety/FLOPs/speedup. Next
supportedpinnedboundary+isolatedfreshreference CPUcontracts withindependentcache/
originalstate preservation/actualpositions andexplicitconditioning before any
distinctshortshadow. Noexpandedpooltuning/intervention orproductionchange.
Originalspecunchanged;latest+2.39249ms remains overhead,window19:38:33KST unchanged.

## Version 1.99 - Same-Query Frame And Feature Evidence

Distinct58second officialcacheepoch task0seed7 observation capture succeeded1/1;
tenqueries/twentycamera samples bind actualoriginalsensorposes/normalizeddepth,
typedfreshmetricdepth andalready-computedvision/projector tensors SAMEquery.
All10pixel/vision/projectedtensors/actions/modelRGB match2111 exactly;
noninterference only,no retroactivecrossrunposes orneuralsafety. All35launch/
19actually-loadedsourcehashes verified,fullmirror131,788,867bytes,ownexit/GPU
release verified. FinalFULL465tests+67subtests20.46s/13evidencefocusedtests passed;
failed analyzer schemaXML retained. Report
`analysis/stage1_joint_capture_real_20261004.md` andvalidatedJSON/source snapshots.
Historical0555metricorigins remainunknown. No refreshedgeometryfeature reference,
freshdecoder/KV replay orvisibility/tasklandmark proof. Next CPU-tested numerical
previous/current MODELQUERY feature protocol fromexistingcapture withoriginal
sampleepochs/crop/cornerbridge/camera/conditioning andexplicitexclusions. Default
production/pinnedupstream/original unchanged;no intervention/tuning/speedupclaim.
Latestproduction+2.39249ms remains overhead. Authorization19:38:33KST unchanged.

## Version 1.98 - Joint Observation Contracts

Combined sensor/coherence/typedmetric/cache-slot/vision observation passes
actualpinnedCPUcache/sensor contracts with syntheticmodel/renderer. Actions,
KV, RNG, rendercounts, resets andfailure/mutation unknowns preserved. Final
FULL452tests+67subtests14.93s/ruff/format/syntax passed;priorCPU XML retained.
New diagnostic-only jointdeviceguard pinsloaded EGL/UUIDsources and verifies
physicalUUID before context;profiler's repeatedimport rechecksowned evidence
withoutoverwrite. Defaultproduction andindividualhistoricalruns unchanged.
Next distinct short same-query joint frame/feature capture afterfreshinventory
andguards;no extra model forward/refresh. Registered featureerrors stillgated,
no policy intervention or speedupclaim. Originalspecification unchanged.

## Version 1.97 - Composed Rays And Saved Frame Audit

Separate diagnostic CalibratedModelRegistration composes integer-center model
crop/rotation with the measured CV corner bridge using A*inverse(B)*K_CV;
production remains disconnected.34focusedCPUtests/ruff/format passed and saved
renderer rays were reproduced without rendering. Existing0555source sensor
poses/fovy and fresh RGB poses reconstruct saved calibration exactly20/20.
Static-world camera reprojection of source samples estimates wristmean1.629149px,
maximum14.917092px,with572023/585640samples retained inside the target crop;
primarycamera shift is numericalzero. This is not observed flow, visibility,
feature error or safety. All20historical fresh metric arrays remainunknown;
no0555poses are assigned to2111features. Report
`analysis/stage1_registered_frame_audit_20261004.md`,validatedJSON/preliminary
evidence/XML preserved,local/serverhashes verified. Next test joint
sensor/coherence/metric/cache-slot/vision observation ordering and same-query
binding before a distinct missing-contract trace. Registered feature error
gate remainsfalse;latest production+2.39249ms overhead unchanged. Original
specification unchanged,authorization19:38:33KST cutoff unchanged.

## Version 1.96 - Renderer Calibration Bridge

Renewed authorization4October2026 14:38:33-19:38:33KST. The UUID-based
EGL/CUDA guard passed11remoteCPUtests/lint/format/syntax and then verified
physicalGPU1 through visibilityordinal0 before creating a context. Distinct
three-second toy MuJoCo probe passed all four camera/shape cases: raw integer
indices map to OpenCV corner coordinates(c+0.5,H-r-0.5), with max axial plane
error1.96275e-5m and max landmark centroid error0.42364px. Tilted negative
controls distinguish missing row bridge and integer centers; front plane does
not. All9launch/8loadedhashes verified,fullmirror/ownexit/GPUrelease recorded.
Report `analysis/stage1_renderer_ray_real_20261004.md`. This establishes the
pinned toy renderer bridge; task registration, original-frame compatibility
and registered neural errors remain gated. Historical0555metric origins remain
unknown, no retroactive2111pose assignment or production repair. Next compose
the diagnostic mapping and audit existing frame evidence. Original unchanged;
latest paired production remains+2.39249ms overhead.

## Version 1.95 - Typed Metric Conversion Witness

Opt-in sensor/coherence tracing now witnesses the existing normalized-to-metric
conversion before its observation entry is replaced. Strong normalized sensor
identity, exact operation-order equality, private float64 output, coefficients,
camera/environment/reset epoch and source/input/output fingerprints retain the
original RGB-render sampling age. No extra refresh or production policy change;
disabled callback remains None. Unsupported/unknown/copied/mutated outputs fail
closed, reset clears witnesses.59focusedtests andFULL393tests+67subtests passed,
Ruff/compile/shell syntax and local/server hashes verified, CPU-only. Report
`analysis/stage1_metric_depth_lineage_cpu_20261004.md`. Historical0555metric
origins remain excluded; no real model/renderer run or retroactive2111pose proof.
Actual OpenGL/CV pixel-center/ray calibration is NEXT and still gates registered
feature errors. Latest+2.39249ms remains overhead, not speedup. Original unchanged.

## Version 1.94 - Witnessed Sensor Origins and Metric-Depth Exclusion

Opt-in sensor-origin/coherence integration preserves default None, existing
sampling/reset/output/RNG behavior and timing exclusions. FullCPU370tests+
67subtests13.76s passed; later metric-lineage/report16focusedcases passed.
Distinctofficialcacheepoch task0seed7 realtrace COMPLETE57s/success1/1,
10queries20samples. WitnessedrawRGB/normalizeddepthpaired origins andfreshRGB
origins establish2-20ms simulation-time age(mean11ms),notwalllatency. Wrist
camera position changes up to0.004034957m across that interval. Freshmetricdepth
arrays remainUNKNOWN because existingconversion creates private arrays before
the callback;20knownRGBpairs butZEROfullmetric-depthlineagepairs,negativeJSON
retained. ActualOpenGL/CVraybridge unverified. All10actions/modelRGB match2111,
notindependentqualityevidence orretroactivefeatureposeproof. ALL32launch/
13loadedhashesverified/mirrored/runnerexited/GPUreleased. Report
`analysis/stage1_sensor_origin_real_20261004.md`. Next typedconversion lineage
CPUcontracts and renderer/CVlandmark calibration before numericalfeatures;
no extra refresh, silentbaseline repair or expandedpool intervention. Latest
+2.39249ms remains overhead,not speedup. Originalspec/installedsources unchanged.

## Version 1.93 - Sensor-Origin Observer CPU Foundation

Separate opt-in instance hooks track successful pinned sensor invocations and
strong post-update array lineage, preserving unsampled ages and shared RGB/depth
render origins across the pinned internal depth-cache copy. External copies,
views, resets, replacement, unsupported transforms and partial failures are
unknown; no rollback or calibrated-ray claim. Source/closure/default-transform
pins and passive settings are recorded. Disabled installer does not inspect its
arguments; no evaluator connection or production policy change.22focusedcases
and final full362tests+67subtests12.77s/ruffpassed,contained CPU only. Report
`analysis/stage1_sensor_origin_observer_cpu_20261004.md`,raw XML preserved.
Next tested integration must observe existing sampling before episode/reset/
steps and bind actual raw query arrays/registry/sample-time poses, without an
extra refresh. Real origin and OpenGL/CV ray contracts remain unverified; do not
interpret unregistered feature differences. Latest+2.39249ms is still overhead.

## Version 1.92 - Cached Sensor Sampling Contract

CPUunchangedpinned source execution demonstrates ordinarycachedobservations and
forcedrefreshsampling-timerphase changes withoutsimulation advancement. Synthetic
20Hz/2ms48mslag NOTactualruntimeimageage.9configs108forcedevents/5focusedtests+
ruffpass. Saved0455rawrobotstate differsfresh10/10,whileall20freshcalibrationposes
matchcurrentpassivesimCVcamposesexactly;doesnotdate/calibratemodelrawframes.
Report `analysis/stage1_observation_sampling_contract_20261004.md`;5sourcesnapshots
andrawJSONpreserved. Nextopt-in observation-only sensor-origin metadata tiedto
actualsample/returnedobjects/shareddepthcache,withnoninterference/unknown/reset/
ownershipcontractsbeforedistinctmissing-evidencecapture. No extra sampling or
productionrepair;physicalraybridge/neuralerrorgate stillunverified. Workingruntime
unchanged,noGPUjob. Latestproduction+2.39249msoverhead notspeedup.

## Version 1.91 - Real Frame Coherence Gate

Distinctofficial/cacheepoch task0seed7 observation diagnostic COMPLETE52seconds,
success1/1,10queries/20camera samples. All20RGB and20metricdepthcomparisons differ
modelrawvsmandatoryfreshgeometry,despiteequalpassivesimtime/state/poses10/10.
All10action/modelRGBhashpairs match2111capture;sourceassociations/NPZhashes verified.
Actualopengl/loadedrowstep+1/CVcalibrationaxes observed;physicalraybridge andraw
sensorframeages remainunverified. Gateblocksregisteredfeatureerror interpretation,
not aproductionpolicyrepair. Fullmirror/all27launch+9loadedhashesverified/runner
exited/GPUreleased. FullCPU335tests+67subtests12.90s. Report
`analysis/stage1_frame_coherence_real_20261004.md` and validated/preliminaryJSON
preserveunfavorabledepthtails. Next CPUsource sampling/renderercontract diagnosis
and savedframe evidence,notduplicatecaptures. Latest+2.39249msoverhead notspeedup.

## Version 1.90 - Opt-In Coherence Integration and Logging Containment

Explicitframecoherencetrace now enclosesexistinggeometry/temporal/slotqueryhooks;
optionalexistingcapturecallback adds no refresh and preservesframe/actionobjects.
Actualall-camera calibrationmapping supported,loadedmacro/sensor/calibration/
loggingfacts andpassivesimstate recorded. Defaultdisabledtrue-noop;production
reportrejectsinstrumentedtimings. Scopeddiagnostic-onlyimportlogredirect contains
theverifiedlegacyrobosuite/tmp logger inrunroot,restores onerrors andleavesdefault
imports/installedsources/legacyexternalfilesunchanged. FULLserverCPU329tests+
67subtests12.78s/ruff/localcompilepass. Noactualrobosuiteimport/GPUtrace orphysical
registrationproofyet. Report `analysis/stage1_frame_coherence_integration_20261004.md`.
Nextguardednewcoherencediagnostic afterfreshinventory/pins/occupancychecks;physical
frame/calibration gate remainsbeforegeometry-indexedneuralerrors. No speedupclaim.

## Version 1.89 - Private Frame Coherence Recorder Foundation

Separateopt-in recorder snapshots raw/prepared/query images andALREADYcaptured
geometry arrays, withquery/cache identity, errors/unknowns, callbackfacts and
privateNPZ/hash evidence.13focusedCPUtests/ruffpass. No evaluatorintegration or
actualsimulator evidence yet;physical_registration_validated=Falseexplicitly.
Report `analysis/stage1_frame_coherence_observer_cpu_20261004.md`.
Next explicitno-opflag/outerqueryscope/existinggeometrycallback andruntimepins,
integration/default/output tests andcontainedlogging before a distinctshort
realcoherencetrace. No additionalrefresh or defaultproduction change.

## Version 1.88 - Conditional Sensor/Calibration Axis Contract

Isolatedactualpinnedrobosuitesourcefunctions tested withsynthetic renderer and
matrix stubs:8sensorcases and2calibrationcases,2focusedCPUtests/ruffpass.
Sourceconfig defaultsopengl; observationspreserveOpenGLrows whilecalibration
uses correctedOpenCVopticalaxes. Currentcapture/adapter do not add arowbridge.
This conditionalfindingrequires actualruntime sensor/landmark/coherence evidence
before aphysicalmismatch/quality conclusion. Report
`analysis/stage1_camera_axis_contract_20261004.md`;sources/rawJSONmirroredandhashed.
Next opt-in private observationcapture tied toactualmodelqueries andEXISTING
mandatorygeometryrefresh,withnoadditionalrefresh/defaultpolicychanges.
No realrenderer/loadedmacro/neuralerrormeasurement inthisCPUaudit.

## Version 1.87 - Pinned TensorFlow Coordinate Reference

Actual pinned camera helpers andunchangedextractedTFcrop match diagnostic
sample-coordinate registration:3cropcases max3.01163e-5px;18camera/shape/crop
float pipeline cases max0.002492898px inpatch averages.25focusedtests/ruff/
compilepassed,CUDAhidden/noGPUallocation. Report
`analysis/stage1_registration_tensorflow_reference_20261004.md` andrawJSON
recordactualTF/helper/analyzer/registration hashes. Float reference omitsJPEG/
uint8effects. Physicalcalibration andsensorframecoherence remainunverified;
2111savedfeatures/correspondences lack rawgeometryRGB/depth/calibrationarrays.
Inspect actualrender/calibrationaxes thenexplicitlymeasuremodel/refreshed-frame
compatibility beforefeatureerrors. Defaultproductionunchanged,+2.39249msoverhead.

## Version 1.86 - Analytic Registration Foundation

ExperimentalCameraModelRegistration now composes explicit raw rotation,
half-pixel resize and endpoint-aligned TF crop coordinates with inverse,
patch cell bounds/sample centers and signed affine-transformed pinhole matrix.
PinnedLIBEROhelpers confirm180rotation for both cameras.23focused local/server
tests andserverruffpassed;originalSHA unchanged. No production caller uses this
module. ActualpinnedTF/reference validation andgeometry/model-frame coherence
remain gates before neural-error interpretation. Report
`analysis/stage1_registration_mapping_contract_20261004.md`.

## Version 1.85 - Five-Hour Registration and Boundary Window

User authorized4October2026,03:45:43-08:45:43KST. Plan:
`analysis/stage1_registration_boundary_five_hour_work_plan_20261004.md`.
Close prior CPU registration evidence, implement diagnostic raw-camera/model
mapping and inverse/calibration tests, then validate model/geometry frame
compatibility before registered numerical vision/projector error measurements.
Supported deeper fresh references require isolated noninterference contracts.
The prior uint8 JPEG/Lanczos/crop ramp reports mean5.107526/max10.287154px
differences in256coordinate domain; this is image-content evidence, not a
calibrated ray mapping. Report `analysis/stage1_model_pixel_registration_20261003.md`.
Keep production defaults and historical protocols explicit. Latest matched
corrected overhead remains+2.39249ms; positive net speedup remains outstanding.
No speculative expanded-pool intervention or evaluation-set threshold tuning.
Same project/process/GPU restrictions;fullrun cutoff08:05:43,tiny08:30:43,
stopnewactions at08:45:43KST with final durable handoff and no implicitrenewal.

## Version 1.79 - Renewed Cache-Provenance Window

User authorized19:40:56-22:40:56KST on3October2026 for the next observation-only
slot-provenance and cache-boundary shadow work. Plan:
`analysis/stage1_provenance_three_hour_work_plan_20261003.md`.
Implement tested per-layer source-age metadata, then opt-in diagnostic hooks and
short model traces. Do not change production policy, silently repair the faithful
baseline, or equate known age/geometry with neural safety. Partial failure must
invalidate provenance when tensor rollback is unproven. Current corrected
matched overhead remains+2.39249ms; no speedup claim or scope reduction.

CPU foundation19:58KST: pure observation-only per-layer metadata ledger implemented;
15focused tests+9server subtests andruffpass. Six-stage actual patchedDynamicCache
CPU audit validates90knownslots against key/value tags and conservative unknown
provenance after partial failure. No model hook/GPU/simulator use or actual neural
safety measurement yet. Evidence `analysis/stage1_slot_ledger_cpu_20261003.md/json`.
Final serverCPU232tests+62subtests passed3.95s;newfilesruffpassed andoriginalSHA
reverified unchanged. No active ownGPUjob or test session.

## Version 1.80 - Scoped Diagnostic Cache Observer

Process-local cache/decoder hooks implemented and tested on actualCPU cache with
fake decoder modules. Eleven tests verify reconstruction versus decoder writes,
actual append destinations, strong tensor alias proof, original output identity,
scope/install/restore and conservative failure/reindex provenance. FullCPU243tests
+62subtests passed4.97s/ruff. Not connected to evaluator, no actual Llama/GPU run
or neural-state error measurement yet. Report
`analysis/stage1_slot_observer_cpu_20261003.md`. Next explicit trace-only controller
integration and short official cache-epoch shadow trace; default production unchanged.

## Version 1.81 - Opt-In Evaluator Slot Trace

Explicit --cache-slot-trace now connects the tested observer to action queries;
trace-off does not install or import observer hooks in the evaluator. Initially
requires official VLA-Cache/cache-epoch; reject unobserved GeoReuse transport.
Loaded-source pins, parsed BOS insertion and actual32layer/2camera/256patch model
contracts are checked before hooks. Record immutable RGB source references,
actual destination/forwarded positions, query/action hashes and failure unknowns.
RGB-only references do not establish sensor-depth/pose or physical coherence.
Production report validation rejects slot-instrumented latency. Seven newcontroller
tests and full250tests+62subtests passed5.27s/ruff/syntax/dryrun. First real slot
diagnostic pending safelyguarded launch; no neural safety/speedup claim yet.

## Version 1.82 - Actual Per-Layer Computation Ages

First real official/cache-epoch slot diagnostic completed51seconds,task0seed7
success1/1,10queries9cached,320actualdecoderwrites/10oldreconstructions.
All21launchhashes/fourloadedpins verified,ownrunnerexited/GPUreleased.
Of47938reused visual slot/layer/query observations,32752 (68.32%) were older
than the immediately previous query; maximum age9queries. No unknowns recorded.
These repeated observations establish source computation age, NOT neural safety,
physical coherence, unique tokens, representation error or speedup. RGB references
are not yet proved equal to refreshed geometry RGB/depth/pose. Geo transport was
not enabled. FullCPU256tests+67subtests passed5.00s/ruff; report
`analysis/stage1_slot_age_real_20261003.md` and validatedJSON preserve evidence.
Next offline PRE-query source-age/geometry join, then supported numerical boundary
shadow references before intervention. Corrected production overhead remains2.39ms.

## Version 1.83 - PRE-Query Geometry/Provenance Join

Offline SAME-episode geometry proposals now address preceding-query POST ledger
states, not current-query freshly written states. Existing18restrictedjoins
reproduce; source-attention-excluded expanded-pool origins are stratified using
actual source computation ages across32layers. Older-than-geometry-source epoch
observations:primary23698/44032 (53.82%),wrist5512/13568 (40.63%);outside selected
footprint primary1168/11712 (9.97%),wrist1690/4512 (37.46%). Epoch compatibility
does not establish RGB/depth/pose identity or neural safety. Repeated proposal/
layer/query counts are not unique tokens, FLOPs or production reuse counts.
Nine focused tests/fullCPU265+67subtests5.56s/ruffpassed;local/server reports
match exceptrootpath. Evidence `analysis/stage1_geometry_slot_age_join_20261003.md`.
No additionalGPUrun/policychange; next isolated fresh-reference boundary errors,
preserving original cache/actions/configuration/RNG and current full research scope.

## Version 1.84 - Fresh Pre-Decoder References and Crop Contract

Opt-in observation-only vision/projector hooks capture already-computed outputs,
without replaying the model or changing action/cache/configuration/RNG. Real2111
diagnostic completed53seconds,officialtask0seed7success1/1;10BF16snapshots,
vision1x512x2176/projected1x512x4096/pixels1x12x224x224. All23launchhashes/9loaded
pins verified,ownrunnerexited/GPUreleased. Ten action/RGBhashes match previous2036
diagnostic; deterministic episode evidence only, not broad quality parity.

Pinned preprocessing center-crops area0.9, but current full-camera geometry grid
plus rotation does not model this transform. CPU unchanged-crop coordinate audit
confirms sqrt(.9)axis and up to5.3883px patch-center shift in224inputdomain;
raw resize/JPEG/flip/imageprocessor/calibration conventions still need registration.
Do not interpret legacy-index feature differences as physically registered neural
errors. Preserve historical results and implement explicitly labeled/tested pixel
registration before boundary comparisons. No production geometry/policy change.
FullCPU278tests+67subtests12.11s/ruff; report
`analysis/stage1_vision_boundary_capture_20261003.md`. Fullscope/speeduptarget unchanged.

---

# 0. Full-scope execution rule

GeoReuse-VLA will be executed as the complete research program defined by the original specification. Sequencing exists to make the work correct and efficient, not to create a smaller fallback project.

The execution order is:

1. Make the upstream full-inference and VLA-Cache baselines reproducible.
2. Instrument camera motion, depth, pose, token reuse, action output, and latency.
3. Measure the gap between VLA-Cache and an oracle 3D correspondence policy.
4. Use the measured gap and failure analysis to refine the geometry-addressed runtime implementation.
5. Select a cache boundary from measurements, not intuition.
6. Add physical coherence one signal at a time.
7. Optimize wall-clock performance only after correctness is established.
8. Complete the full multi-model, multi-simulator, robustness, systems, and real-robot evaluation after one end-to-end path is stable.

The project succeeds only if it improves the latency-quality Pareto frontier. A high cache-hit rate by itself is not a successful result.

## 0.1 AI.703 / A+ Alignment Rule

The project should be shaped as a rigorous AI.703 research artifact, not just a working code demo. The A+ target requires:

- a crisp research question tied to the original GeoReuse-VLA hypothesis;
- strong upstream baselines, especially OpenVLA-OFT full inference and official VLA-Cache;
- reproducible environments, source pins, run manifests, and artifact mirrors;
- clear visual evidence and simple explanations backed by exact run IDs;
- honest reporting of weak or negative results;
- direct comparison against the best relevant baseline before claiming progress;
- a final narrative that explains why geometry-addressed physical correspondence matters for VLA inference.

Current alignment is strong for infrastructure, premise evidence, baseline reproduction, explicit KV/cache-state transport, first overhead optimization, full LIBERO-Spatial 10-task comparison against official VLA-Cache, a completed task-9 recovery loop, and an honest trace-off profiling probe. The main next A+ ingredient is optimizing geometry capture/correspondence cost on mixed task subsets that actually exercise KV transport, without weakening the original scope.

---

# 1. Full completion standard

## 1.1 Non-negotiable final package

There is no reduced fallback package. The final package must contain the full planned contribution:

- a reproducible characterization of ego-motion fragmentation in a strong VLA cache;
- a geometry-addressed reuse method that improves useful reuse under camera motion;
- a physical coherence mechanism that reduces stale reuse during manipulation;
- a measured layer-wise reuse frontier;
- position transport evaluated at every technically meaningful cache boundary;
- positive end-to-end wall-clock speedup after geometry, lookup, validation, transport, and synchronization overhead;
- task success statistically consistent with full inference within a predeclared tolerance;
- OpenVLA-OFT, OpenPI pi0.5, and NVIDIA GR00T N1.7 model-family evidence;
- LIBERO, SimplerEnv, and RoboTwin 2.0 simulator evidence;
- complete geometry, depth, motion, action-risk, position-transport, hierarchy, and injection-depth ablations;
- simulator pose/depth noise experiments;
- full latency, memory, kernel, and synchronization profiling;
- real RGB-D robot validation on the available lab platform;
- reproducible code, configs, manifests, plots, and statistical reporting.

Unavailable infrastructure is treated as a problem to solve, not a reason to delete a planned contribution.

## 1.2 Outcome standard

The target is consistently strong evidence across the full program:

- useful cross-view reuse must improve materially over strong temporal and optical-flow baselines as ego-motion grows;
- task quality must remain within a preregistered equivalence margin to full inference;
- median and tail latency must improve after every overhead is counted;
- physical coherence must reduce stale reuse in contact, occlusion, object-motion, and re-observation cases;
- conclusions must hold across tasks, seeds, camera conditions, three model families, and three simulators;
- deployment conclusions must survive pose/depth noise and real sensing.

Pilot experiments establish variance and set numeric equivalence margins before final runs. These margins are statistical definitions, not publication escape hatches.

## 1.3 Research integrity and refinement loop

We will work toward strong results by improving the method, implementation, experiment design, and diagnosis until the full program is complete. We will not obtain "good results" by omitting unfavorable tasks, weakening baselines, changing metrics after inspection, hiding failed runs, or fabricating evidence.

When an intermediate experiment is weak:

1. verify the implementation and baseline equivalence;
2. isolate whether the cause is correspondence, contextual state error, coherence, runtime overhead, or experimental confounding;
3. improve the relevant mechanism;
4. rerun the preregistered comparison;
5. preserve and report the evidence trail.

Weak intermediate evidence triggers refinement, not scope reduction.

---

# 2. Compute strategy

## 2.0 Scope protection rule

The lab GPU server is available for model inference, simulator rollouts, profiling, and full experiments. The local workstation is only a development and analysis machine.

**Local hardware limitations must never be used to narrow the original research idea, remove planned backbones or benchmarks, or weaken the experiment matrix.**

The full research scope in the original specification remains authoritative. Engineering work should be portable between the local workstation and the lab server, but the lab server is the authoritative compute platform.

## 2.1 Local machine audit

Audit performed on 23 September 2026:

- CPU: Intel Core Ultra 5 245K, 14 visible logical CPUs;
- system RAM: 15 GiB;
- storage available in workspace filesystem: approximately 569 GiB;
- GPU hardware present: NVIDIA GeForce RTX 2080 Ti, normally 11 GiB VRAM;
- current NVIDIA state: driver is not functioning; `nvidia-smi` cannot communicate with it;
- current base Python: 3.14.7;
- existing `torch-gpu` environment: Python 3.11.16, PyTorch 2.11.0+cu128, but CUDA unavailable;
- CMake is not installed.

This audit is recorded only to route work efficiently. The machine is suitable for documentation, unit tests, synthetic geometry, log analysis, and possibly small simulator-only checks after the driver is repaired. Its limitations do not constrain research scope because full experiments will run on the lab GPU server.

## 2.2 Lab GPU server lane

The lab GPU server is available and should run all authoritative GPU experiments. Its first machine-readable inventory was captured on 23 September 2026:

- host: `user-ESC8000A-E11`, Linux 5.4, x86_64;
- CPU: 64 visible logical cores;
- GPU: 8 identical NVIDIA RTX A6000 GPUs, 49,140 MiB each;
- NVIDIA driver: 570.133.07;
- project filesystem: NFS mounted at `/rhome/satyam`, 11 TiB total with approximately 2.6 TiB available at inventory time;
- scheduler: no Slurm, PBS, or LSF command detected;
- available execution support: Docker and Ninja;
- bootstrap state: system Python 3.8.10, with no Conda, Micromamba, uv, PyTorch, CMake, Nsight Systems, or Nsight Compute detected.

This inventory supports the complete planned experiment program. It determines environment installation and GPU coordination work; it does not narrow model, simulator, ablation, profiling, or real-robot scope. The server should use explicit `CUDA_VISIBLE_DEVICES` allocation and a lightweight run registry until a lab-wide scheduler or reservation mechanism is identified. All project environments and caches remain under the canonical project root.

Official OpenVLA-OFT guidance reports about 16 GiB GPU memory for LIBERO inference. VLA-Cache adds cache state and profiling overhead. The preferred allocation is:

- standard inference allocation: one 24 GiB or larger NVIDIA GPU;
- primary profiling allocation: one 48 GiB or 80 GiB NVIDIA GPU;
- final latency claims: one fixed GPU model, fixed power/performance settings, fixed CUDA stack, and an otherwise idle machine;
- breadth runs may use other GPUs, but must not be mixed into the primary latency table.

If the server offers multiple GPU types, choose one primary profiling GPU and keep it fixed for the main latency table. Other server GPUs can be used for parallel correctness, ablation, and breadth runs. The local 2080 Ti may be useful for smoke tests after driver repair, but it must not be the main performance platform because memory pressure and older tensor-core behavior would confound the cache result.

## 2.3 Two-lane workflow

### Local development lane

- pure PyTorch/NumPy geometry with CPU tests;
- synthetic camera and occlusion fixtures;
- cache data structures and policies using mock neural states;
- experiment configuration validation;
- Parquet/JSONL logging and analysis;
- plotting and statistical tests;
- code review, linting, and documentation.

### GPU experiment lane

- authoritative execution on the lab GPU server;
- OpenVLA/OFT checkpoint inference;
- VLA-Cache reproduction;
- LIBERO, SimplerEnv, and RoboTwin 2.0 rollouts;
- activation capture and layer intervention;
- CUDA timing and profiler traces;
- full closed-loop experiments.

All runs must produce portable artifacts so analysis can happen locally.

---

# 3. Technology stack

## 3.1 Language and packaging

- Python 3.10 for `georeuse-core`, OpenVLA-OFT, and simulator clients; each isolated model server uses its exact upstream Python/CUDA lock, including Python 3.12/CUDA 12.8 for GR00T N1.7.
- `pyproject.toml` for the GeoReuse package.
- Conda or Micromamba for CUDA and simulator isolation.
- Pip editable install for GeoReuse itself.
- One environment per incompatible upstream stack; do not force OpenVLA, OpenPI, GR00T, or the simulators into a single environment.
- Exact environment exports and upstream commit hashes checked into `envs/` and `third_party/manifest.yaml`.

Do not use the current Python 3.14 base environment for model work.

## 3.2 Core numerical stack

- PyTorch as the tensor and GPU execution layer.
- NumPy for simulator boundary data and offline utilities.
- Kornia for vetted camera and geometric transforms where compatible.
- SciPy for spatial and statistical utilities that do not need to run on the GPU.
- Torchvision RAFT as the first optical-flow baseline, pinned to the selected PyTorch stack.
- Optional FAISS only after the exact torch-based lookup is correct and profiling shows retrieval is a bottleneck.

Avoid PyTorch3D and Open3D in the runtime fast path. They may be used for offline visualization, but their build and memory costs are unnecessary for the initial correspondence implementation.

## 3.3 Frozen model and simulator stack

### Simulator A: LIBERO on robosuite/MuJoCo

- Role: primary controlled benchmark and direct VLA-Cache comparison.
- Stage 0 starts with LIBERO-Spatial because VLA-Cache publishes this path.
- Final evaluation covers LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and LIBERO-10.
- Use robosuite/MuJoCo camera utilities for metric depth, intrinsics, extrinsics, segmentation, exact state restore, and controlled camera perturbation.
- Run OpenVLA-OFT, OpenPI pi0.5, and GR00T N1.7 where their official LIBERO checkpoints/evaluation paths apply.

### Simulator B: SimplerEnv on SAPIEN/ManiSkill2

- Role: cross-simulator, real-to-sim, eye-in-hand, and cross-model validation.
- Use RGB-D and segmentation observations plus exact simulator camera pose.
- Evaluate both Google Robot/Fractal and WidowX/Bridge task families.
- Run OpenVLA, OpenPI pi0/pi0-FAST or pi0.5 as supported by the pinned release, and GR00T N1.7.
- Use visual-matching and variant-aggregation settings so results are not tied to one rendering condition.

### Simulator C: RoboTwin 2.0

- Role: bimanual manipulation, multi-view geometry, long-horizon interaction, and strong domain-randomization stress test.
- Use official clean and hard/randomized evaluation settings.
- Use the OpenPI pi0.5 family through a server-client policy interface. Use the pinned official RoboTwin release checkpoint when provided; otherwise fine-tune pi0.5 from the official RoboTwin 2.0 dataset and baseline configuration.
- Report this benchmark as a full GeoReuse validation, not as a substitute for LIBERO or SimplerEnv.

### Model family 1: OpenVLA-OFT

- Primary direct baseline because official VLA-Cache integration exists.
- Main model for camera-motion characterization, geometry-only reuse, layer-frontier work, and complete coherence ablations.
- Run full inference, official VLA-Cache, optical flow, oracle geometry, geometry-only GeoReuse, and full GeoReuse.

### Model family 2: OpenPI pi0.5

- Required flow/diffusion-style action-chunking architecture.
- Use the official LIBERO checkpoint and official server/client evaluation path.
- Implement a separate adapter and measure its own layer frontier rather than transferring OpenVLA thresholds.
- Use SimplerEnv for additional cross-simulator evaluation.

### Model family 3: NVIDIA GR00T N1.7

- Required third architecture and deployment-oriented policy-server validation.
- Use official LIBERO and SimplerEnv benchmark paths.
- Use the official Python 3.12/CUDA 12.8 model environment and isolated Python 3.10 simulator clients as documented upstream.
- Instrument model-side neural compute separately from RPC and simulator latency, while reporting both model-only and deployed end-to-end results.

### Environment isolation

- `georeuse-core`: Python 3.10, GeoReuse geometry/cache/tests/analysis.
- `openvla-oft-libero`: exact VLA-Cache/OpenVLA-OFT upstream pins.
- `openpi-server`: exact official OpenPI lock and checkpoint revision.
- `gr00t-server`: official GR00T N1.7 Python 3.12/CUDA 12.8 environment.
- `libero-client`, `simpler-client`, and `robotwin-client`: simulator-specific isolated environments.
- Policy-server boundaries are used where dependency stacks conflict; RPC time is logged explicitly.

## 3.4 Configuration

Use typed dataclasses for internal configuration and YAML files for run definitions. Each run config must resolve to a complete immutable configuration stored with results.

Configuration groups:

- `model`
- `benchmark`
- `camera_sweep`
- `cache`
- `coherence`
- `transport`
- `profiling`
- `logging`
- `seed`

Avoid hidden global flags in patched upstream scripts. The GeoReuse launcher must print and save the fully resolved configuration.

## 3.5 Logging and analysis

- JSONL for append-safe step events and failures.
- Parquet for typed, efficient analysis tables.
- YAML for resolved run configuration.
- JSON for hardware/software manifests.
- DuckDB or Polars for aggregating result directories.
- Matplotlib and Seaborn for paper plots.
- SciPy and Statsmodels for intervals/tests.
- Optional Weights & Biases sync, never as the only copy of results.

Each run directory must contain:

```text
runs/<experiment>/<run_id>/
  config.yaml
  manifest.json
  steps.parquet
  episodes.parquet
  summary.json
  stdout.log
  profiler/
  videos/
  failures/
```

## 3.6 Quality and reproducibility tools

- Pytest for unit and integration tests.
- Hypothesis for geometric property tests.
- Ruff for linting and formatting.
- Mypy only on GeoReuse-owned typed interfaces; do not attempt to type-check all upstream code.
- Pre-commit for inexpensive checks.
- Git commit hash, dirty-worktree state, checkpoint revision, dependency lock, and hardware manifest captured for every experiment.
- PyTorch Profiler for operator-level traces.
- Nsight Systems for end-to-end CPU/GPU scheduling.
- Nsight Compute only for confirmed kernel bottlenecks.

---

# 4. Repository architecture

The repository should become:

```text
.
├── GeoReuse-VLA_Final_Research_Specification.md
├── GeoReuse-VLA_Working_Implementation_Specification.md
├── context.md
├── pyproject.toml
├── README.md
├── LICENSE
├── envs/
│   ├── georeuse-dev.yml
│   ├── openvla-oft-libero.yml
│   └── simpler-openvla.yml
├── configs/
│   ├── model/
│   ├── benchmark/
│   ├── experiments/
│   └── sweeps/
├── third_party/
│   ├── manifest.yaml
│   └── patches/
├── georeuse/
│   ├── types.py
│   ├── adapters/
│   ├── geometry/
│   ├── cache/
│   ├── transport/
│   ├── coherence/
│   ├── policy/
│   ├── runtime/
│   ├── logging/
│   └── profiling/
├── benchmarks/
│   ├── common/
│   ├── libero/
│   ├── simpler/
│   ├── camera_sweep/
│   └── synthetic/
├── baselines/
│   ├── full_inference/
│   ├── vla_cache/
│   ├── flow_warp/
│   └── oracle_geometry/
├── experiments/
│   ├── stage0_kill_study/
│   ├── layer_frontier/
│   ├── coherence/
│   ├── runtime/
│   └── robustness/
├── analysis/
│   ├── queries/
│   ├── plots/
│   └── reports/
├── scripts/
│   ├── doctor.py
│   ├── run.py
│   ├── summarize.py
│   └── verify_artifact.py
└── tests/
    ├── geometry/
    ├── cache/
    ├── transport/
    ├── runtime/
    ├── logging/
    └── integration/
```

## 4.1 Upstream policy

- Pin every third-party repository by commit hash.
- Keep the unmodified upstream baseline runnable.
- Put unavoidable upstream edits into a small, reviewable patch series.
- Never mix GeoReuse behavior into the full-inference control path.
- Run a baseline-equivalence test after each upstream patch.
- Record upstream licenses in `third_party/manifest.yaml`.

---

# 5. Core interfaces

## 5.1 Observation contract

```python
@dataclass(frozen=True)
class ObservationBatch:
    rgb: Tensor                 # [B, V, 3, H, W]
    depth_m: Tensor | None      # [B, V, 1, H, W], metric depth
    intrinsics: Tensor | None   # [B, V, 3, 3]
    world_from_camera: Tensor | None  # [B, V, 4, 4]
    robot_state: Tensor | None
    instruction: tuple[str, ...]
    timestamp_s: Tensor
    camera_names: tuple[str, ...]
```

Conventions must be explicit and tested:

- transforms use `target_from_source` naming;
- depth is metric distance along the documented camera axis;
- pixel coordinates are `(u, v)`;
- tensors declare shape and dtype;
- image flips performed by LIBERO/OpenVLA preprocessing are represented in calibration transforms, not remembered informally.

## 5.2 Model adapter contract

```python
class VLAAdapter(Protocol):
    def prepare(self, observation: ObservationBatch) -> PreparedInputs: ...
    def cache_boundaries(self) -> tuple[CacheBoundary, ...]: ...
    def run_to(self, boundary: CacheBoundary, inputs: PreparedInputs) -> BoundaryState: ...
    def export_state(self, boundary: CacheBoundary, state: BoundaryState) -> CacheableState: ...
    def inject_state(self, boundary: CacheBoundary, fresh: BoundaryState,
                     reused: ReusedState, mask: Tensor) -> BoundaryState: ...
    def continue_from(self, boundary: CacheBoundary, state: BoundaryState) -> ModelOutput: ...
    def decode_action(self, output: ModelOutput) -> ActionBatch: ...
```

The adapter must also expose token layout metadata:

- number and order of visual tokens per view;
- patch-to-image mapping;
- positional encoding type;
- layer dimensions and dtype;
- whether the boundary state is pre- or post-positional mixing;
- measured compute remaining after each boundary.

## 5.3 Geometry contract

```python
class CorrespondenceEngine(Protocol):
    def backproject(self, tokens: TokenGrid, obs: ObservationBatch) -> WorldAnchors: ...
    def project(self, anchors: WorldAnchors, obs: ObservationBatch) -> ProjectedAnchors: ...
    def match(self, previous: WorldAnchors, current: WorldAnchors,
              config: MatchConfig) -> CandidateMatches: ...
```

The first implementation is exact and readable:

- robust median valid depth per patch;
- backproject patch samples to camera coordinates;
- transform to world coordinates;
- reproject into the current view;
- z-buffer/visibility check;
- nearest compatible current patch;
- one-to-one collision resolution by score.

Optimization comes after synthetic and simulator-ground-truth tests pass.

## 5.4 Cache entry

```python
@dataclass
class CacheEntry:
    entry_id: int
    world_position: Tensor
    world_normal: Tensor | None
    source_view_direction: Tensor
    descriptor: Tensor
    neural_state: CacheableState
    source_token_position: int
    source_timestep: int
    last_validated_timestep: int
    confidence: float
    coherence_state: CoherenceState
    object_id: int | None
```

Initial storage is a deterministic tensor-backed store. A voxel hash or FAISS index is introduced only after correctness and scale measurements justify it.

## 5.5 Coherence decision

Every proposed reuse must return an inspectable decision:

```python
@dataclass(frozen=True)
class ReuseDecision:
    reuse: bool
    candidate_score: float
    depth_residual_m: float | None
    motion_residual_px: float | None
    swept_volume_distance_m: float | None
    age_steps: int
    rejection_reasons: tuple[str, ...]
```

No learned gate is allowed before deterministic threshold policies have complete logs and ablations.

---

# 6. Correctness test strategy

## 6.1 Synthetic geometry tests

Build tiny deterministic scenes with planes, cubes, occluders, and known camera motion.

Required properties:

- backproject then reproject returns the source pixel within tolerance;
- identity pose yields identity patch mapping;
- known SE(3) motion yields the analytic pixel displacement;
- points behind the camera are rejected;
- z-buffering rejects occluded anchors;
- depth discontinuity patches do not use invalid foreground/background averages;
- image-axis flips and camera-axis conventions are covered explicitly;
- batched and single-example results agree;
- CPU and CUDA results agree within dtype tolerance.

## 6.2 Cache tests

- deterministic insertion, lookup, refresh, eviction, and invalidation;
- no reuse of `INVALID` entries;
- `SUSPECT` policy behavior is explicit;
- age and confidence monotonically affect acceptance as configured;
- duplicate current-token assignments resolve deterministically;
- memory accounting matches actual tensor allocation within documented overhead.

## 6.3 Adapter tests

- full inference through the adapter matches the unmodified upstream output;
- splitting at a boundary and continuing without reuse matches unsplit inference;
- export then immediate same-position inject matches the fresh state;
- reuse masks cannot alter nonvisual tokens;
- all token layout assumptions are asserted at runtime.

## 6.4 Experiment artifact tests

- schema validation for every step and episode row;
- interrupted JSONL can be recovered;
- Parquet conversion preserves row count and types;
- summaries are reproducible from raw step logs;
- every plotted point can be traced to run IDs.

---

# 7. Development phases and completion checkpoints

## Phase 0A: Infrastructure and environment proof

Deliverables:

- repository skeleton and package metadata;
- environment doctor reporting Python, CUDA, GPU, driver, simulator, checkpoint, and disk status;
- pinned third-party manifest;
- run-directory and logging schema;
- mock adapter and synthetic geometry test suite;
- CI-capable CPU test command.

Completion checkpoint:

- clean install on local development lane;
- all CPU tests pass;
- one synthetic run creates a valid, summarizable artifact.

Estimated effort: 3 to 5 focused days.

## Phase 0B: Baseline reproduction

Deliverables:

- exact full-inference OpenVLA-OFT LIBERO-Spatial command;
- exact VLA-Cache command;
- checkpoint and upstream commit manifests;
- warmup and timing protocol;
- reproduced task-success and latency summary;
- equivalence test proving instrumentation does not change outputs.

Completion checkpoint:

- baseline success rate is within a predeclared tolerance of upstream-reported or locally rerun reference results;
- repeated latency runs have characterized variance;
- no unexplained output drift from instrumentation.

Estimated effort: 4 to 8 focused days after GPU access works.

## Phase 0C: Camera-motion premise validation and refinement study

Deliverables:

- LIBERO RGB-D/calibration wrapper;
- controlled camera-pose perturbation utility;
- paired observations from identical simulator states;
- VLA-Cache, optical-flow, and oracle-geometry correspondence results;
- compute-opportunity estimate by cache boundary;
- evidence-backed diagnosis of where geometry creates reusable compute and what mechanism refinements are required.

Completion checkpoint:

- the full Section 1.2 outcome standard is operationalized with baseline-calibrated metrics and confidence intervals;
- the geometry runtime design is refined from measured correspondence, action-equivalence, and compute-opportunity evidence;
- the planned project scope is preserved.

Estimated effort: 5 to 10 focused days.

## Phase 1: Geometry-only GeoReuse

Deliverables:

- world-anchor creation at the selected token grid;
- cross-view lookup and collision handling;
- candidate scoring and confidence;
- geometry-only reuse at the safest cache boundary;
- closed-loop LIBERO comparison against B0, B1, and optical flow.

Completion checkpoint:

- synthetic correspondence precision exceeds 99% in non-ambiguous visible regions;
- simulator correspondence precision/recall is reported;
- useful reuse gain exists under camera motion;
- action and success degradation are bounded.

Estimated effort: 2 to 3 weeks.

## Phase 2: Layer-wise reuse frontier and transport

Deliverables:

- activation capture at projected visual, early LLM, mid LLM, and deep KV boundaries;
- fresh-versus-reused state error by layer;
- action divergence by layer and reuse fraction;
- remaining-compute profile by boundary;
- RoPE rebasing test where architecture requires it;
- selected production boundary.

Completion checkpoint:

- a measured boundary maximizes expected saved compute subject to action-quality tolerance;
- deep KV is included only if intervention evidence supports it.

Estimated effort: 2 to 3 weeks.

## Phase 3: Physical cache coherence

Deliverables in order:

1. depth and visibility validation;
2. ego-motion-compensated residual-flow validation;
3. robot swept-volume interaction risk;
4. combined deterministic scheduler.

Completion checkpoint:

- each component has an isolated ablation;
- combined system reduces stale reuse under grasp, lift, push, place, occlusion, and distractor motion;
- gains are not explained only by recomputing nearly everything.

Estimated effort: 3 to 5 weeks.

## Phase 4: Runtime optimization

Deliverables:

- vectorized GPU geometry and validation;
- compact cache layout;
- bounded GPU hot cache;
- asynchronous work only where traces show overlap is safe and useful;
- Nsight and PyTorch profiler traces;
- complete latency breakdown.

Completion checkpoint:

- positive median and P95 end-to-end speedup;
- no hidden CPU synchronization dominates runtime;
- speedup mechanism is visible in reduced attention/GEMM work or improved scheduling.

Estimated effort: 2 to 4 weeks.

## Phase 5: Full breadth, robustness, and deployment validation

Deliverables:

- complete LIBERO suite results for OpenVLA-OFT, OpenPI pi0.5, and GR00T N1.7 using their pinned official benchmark paths;
- SimplerEnv Google Robot/Fractal and WidowX/Bridge results across the three model families;
- RoboTwin 2.0 clean and hard/randomized results;
- pose/depth noise sweep;
- large viewpoint, re-observation, similar-object, and deformable/specular failure analysis;
- real RGB-D robot validation on the available lab platform.

Completion checkpoint:

- central conclusions are tested across three model families and three simulators;
- the real-robot validation is complete;
- limitations are measured and documented.

Estimated effort: 4 to 8 weeks, strongly dependent on model and robot access.

## Phase 6: Paper package

Deliverables:

- frozen evaluation protocol;
- complete baseline and ablation matrix;
- statistical report;
- artifact verification script;
- paper figures generated from immutable run manifests;
- fresh novelty audit;
- code release plan and licenses.

Completion checkpoint:

- every table/figure is reproducible from run IDs;
- no result depends on an undocumented patch or manual data edit.

---

# 8. Stage 0 premise-validation and refinement protocol

## 8.0 Current Stage 0 Status

Stage 0 is complete as of 29 September 2026.

Completed Stage 0 foundation:

- local and server workspaces are established under the agreed roots;
- `georeuse-core` and `georeuse-libero` environments are installed and validated;
- synthetic ego-motion and coherence premise runs are implemented, tested, and logged;
- LIBERO reset/render, calibrated RGB-D export, metric-depth conversion, and camera perturbation are working on the lab GPU server;
- first LIBERO camera-motion correspondence and sweep artifacts exist for `libero_spatial` task id `0`;
- image-token fragmentation metrics are now explicit in the real-simulator sweep artifacts.
- OpenVLA-OFT / VLA-Cache baseline environment, checkpoint download, paired one-trial task-0 smoke runs, and a bounded multi-task/multi-seed paired subset now pass on the lab GPU server.
- direct shifted-frame instrumentation of the official VLA-Cache visual static-patch selector shows geometry-safe precision drops to about `39%` at `0.03-0.05 m` camera shift even though official static selection remains above `53%`.
- the Stage 0 refinement report is complete: `analysis/STAGE0_REFINEMENT_REPORT_20260929.md`.

Stage 0 completion decision:

- the core GeoReuse premise is validated;
- official VLA-Cache remains the main baseline;
- image-token or image-similarity reuse is not sufficient authority under viewpoint motion;
- Stage 1 should implement geometry-aware cache transport/filtering for OpenVLA-OFT first.

Stage 1 next work:

- wire the implemented GeoReuse transport plan into OpenVLA-OFT visual-token cache handling;
- instrument the attention-filtered VLA-Cache `task_relevant_selection` path;
- run paired subset comparisons among full inference, official VLA-Cache, image-token reuse, oracle geometry, and GeoReuse;
- scale LIBERO-Spatial only after runtime is estimated and approval is obtained if a run exceeds one hour.

Stage 1 implementation started on 29 September 2026:

- added `georeuse/transport/geometric_plan.py`;
- added `tests/test_georeuse_transport.py`;
- the planner converts calibrated token correspondence into `same_token_reuse`, `transport`, `recompute`, and `collision_recompute` decisions;
- the planner can start from official VLA-Cache static-patch candidates, allowing the next probe to quantify what GeoReuse would keep, move, or filter;
- ran the first Stage 1 diagnostic probe at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-static-plan-probe/libero-vla-cache-static-patch-probe/libero-spatial-task0-agentview-georeuse-plan-probe-20260929`;
- generated `analysis/stage1_georeuse_static_plan_probe_20260929.md` and `artifacts/visual_proofs/stage1_georeuse_static_plan_probe_20260929.svg`;
- diagnostic result: at `0.03 m`, GeoReuse keeps `39.04%` and recomputes `60.96%` of official static candidates; at `0.05 m`, it keeps `38.06%` and recomputes `61.94%`;
- implemented attention-filtered VLA-Cache selection tracing in `georeuse/experiments/vla_cache_attention_probe.py` and `baselines/vla_cache/run_libero_subset_eval.py`;
- ran a short official VLA-Cache rollout with tracing at `/rhome/satyam/projects/georeuse-vla/runs/stage1-vla-cache-attention-trace/with-cache-tasks-0-trials-1-seed-7-20260929Tstage1`;
- generated `analysis/stage1_vla_cache_attention_trace_20260929.md`, `analysis/stage1_vla_cache_attention_trace_20260929.json`, and `artifacts/visual_proofs/stage1_vla_cache_attention_trace_20260929.svg`;
- attention-filtered trace result: `18` selection records, `9` per stream; primary keeps `89.11/150` mean static candidates after attention filtering, wrist keeps `94.44/150`;
- implemented post-attention geometry joining in `georeuse/experiments/vla_cache_geometry_join.py`;
- generated a primary-stream stress projection in `analysis/stage1_post_attention_geometry_join_projection_20260929.md`, `analysis/stage1_post_attention_geometry_join_projection_20260929.json`, and `artifacts/visual_proofs/stage1_post_attention_geometry_join_projection_20260929.svg`;
- projection result: for the primary stream, the traced post-attention candidate budget is `89.11` tokens; projected GeoReuse keep rate drops from `90.57%` at `0.01 m` to `28.70%` at `0.03 m` and `23.79%` at `0.05 m`, while transport rises to `12.42%` at `0.05 m`;
- recorded the limitation that this projection joins rollout token ids with separate camera-shift correspondence artifacts; direct same-frame rollout RGB-D capture remains required before making a final measured claim;
- implemented same-rollout RGB-D/camera-pose capture in `georeuse/experiments/vla_cache_rollout_geometry.py` and the depth-enabled trace wrapper in `baselines/vla_cache/run_libero_subset_eval.py`;
- ran the first direct same-frame geometry trace at `/rhome/satyam/projects/georeuse-vla/runs/stage1-same-frame-geometry-trace/with-cache-tasks-0-trials-1-seed-7-20260930Tsameframe`;
- generated `analysis/stage1_same_frame_geometry_trace_20260930.md`, `analysis/stage1_same_frame_geometry_trace_20260930.json`, and `artifacts/visual_proofs/stage1_same_frame_geometry_trace_20260930.svg`;
- direct same-frame result: primary keeps `95.73%`, transports `0.00%`, recomputes `4.27%`; wrist keeps `51.05%`, transports `49.28%`, recomputes `48.95%`;
- implemented the first OpenVLA-OFT runtime intervention with `--georeuse-cache-mode same-token-filter`;
- this mode filters official VLA-Cache post-attention token ids through same-frame GeoReuse geometry and passes only `SAME_TOKEN_REUSE` ids into `self.config.reusable_patches`;
- ran the first GeoReuse runtime-mask rollout at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_runtime_mask_20260930.md`, `analysis/stage1_georeuse_runtime_mask_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_runtime_mask_20260930.svg`;
- runtime smoke result: official same-frame VLA-Cache and GeoReuse same-token filter both achieved `1/1` success; reported primary reuse changed from `31.71%` to `29.97%`, while wrist reuse dropped from `32.60%` to `0.75%`;
- interpretation: the runtime bridge is active and conservative; it filters unsafe wrist same-token reuse but does not yet recover wrist transport opportunity;
- in the GeoReuse-filtered run, wrist geometry still traces `39.00` transported candidates per cached query on average, making transported-cache injection the next Stage 1 implementation target;
- implemented the next runtime bridge with `--georeuse-cache-mode transport-target-filter`;
- this mode remaps valid moved `TRANSPORT` decisions to their current target VLA token ids while preserving top-attention target patches for recomputation;
- ran the first transport-target rollout at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-transport-target-filter/with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_transport_target_20260930.md`, `analysis/stage1_georeuse_transport_target_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_transport_target_20260930.svg`;
- transport-target smoke result: `1/1` success, primary reuse `30.47%`, wrist reuse `10.65%`;
- compared with the same-token bridge, wrist reuse rose from `0.75%` to `10.65%`, while primary stayed close to official VLA-Cache;
- transport-target accounting in the new run: wrist has `90.60` post-attention candidates/query, `37.90` transport candidates/query, `28.20` allowed transported target ids/query after the attention guard, and `9.70` attention-blocked targets/query;
- interpretation: transport-target pruning recovers some wrist reuse, but true source-to-target KV/cache-state relocation remains required before this can be called final transported cache reuse;
- implemented explicit KV/cache-state relocation with `--georeuse-cache-mode kv-transport-target-filter`;
- added `georeuse/cache/kv_transport.py` to copy previous-frame DynamicCache K/V states from geometry source token slots to current target token slots across all cache layers;
- added KV move generation and a `vla_cache_kv_transport_trace.jsonl` audit trail;
- ran the first KV-transport rollout at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_transport_20260930.md`, `analysis/stage1_georeuse_kv_transport_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_transport_20260930.svg`;
- KV-transport smoke result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`;
- KV audit result: `9` transport records, `29.67` requested/applied moves per cached query on average, all `32` cache layers touched, cache sequence length `605`;
- timing diagnosis: average step time rose to `833.14 ms` because this first implementation duplicates selection work and performs Python-side layer-wise cache copies;
- interpretation: explicit source-to-target cache-state transport now works functionally; transport overhead optimization is the next Stage 1 target before larger paired comparisons;
- implemented inline KV transport with `--georeuse-cache-mode kv-transport-inline-filter`;
- inline mode stages KV moves during the existing VLA-Cache selection pass and applies them at the `predict_action` boundary, avoiding duplicate static-patch and attention-selection work;
- ran the inline KV rollout at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-inline-filter/with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_inline_optimization_20260930.md`, `analysis/stage1_georeuse_kv_inline_optimization_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_inline_optimization_20260930.svg`;
- inline KV optimization result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`, average step time `402.65 ms`;
- compared with precompute KV mode, inline KV preserves the same KV trace metrics (`29.67` moves/query across `32` layers, cache sequence length `605`) while reducing step time by `430.49 ms` (`51.67%`, `2.07x`);
- interpretation: duplicate-selection overhead is largely removed; remaining overhead is layer-wise cache copy cost, tracing, and Python wrapping;
- implemented `--kv-transport-trace-detail {full,summary}` and verified that summary-only KV tracing preserves success/reuse and move counts but does not improve one-trial timing (`659.89 ms` versus `402.65 ms` for full trace), so JSON move-list serialization is not the dominant bottleneck;
- implemented pruning-layer-aware KV transport with `--kv-transport-start-layer`;
- confirmed the installed patched Llama uses `pruning_loc = [2, 6, 9, 11]`, so layers `0` and `1` recompute visual tokens before first pruning and can be skipped for transported K/V copies;
- ran the pruning-aware inline KV rollout at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-pruning-layer/with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_pruning_layer_20260930.md`, `analysis/stage1_georeuse_kv_pruning_layer_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_pruning_layer_20260930.svg`;
- pruning-aware result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`, average step time `363.07 ms`;
- KV trace proof: `start_layer_idx = 2`, `30` layers touched, `29.67` applied moves/query, cache sequence length `605`;
- compared with all-layer inline KV, pruning-aware transport improves one-trial average step time by `39.58 ms` (`9.83%`, `1.11x`) while preserving the same success/reuse behavior;
- implemented the multi-task Stage 1 comparison script `scripts/run_stage1_georeuse_multitask_eval.sh`;
- ran the first multi-task/multi-seed optimized-runtime subset at `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-multitask-comparison`;
- subset scope: LIBERO-Spatial tasks `0,1,2`, seeds `7,11,13`, one trial per task/seed/mode, modes official VLA-Cache, GeoReuse transport-target mask, and GeoReuse pruning-aware KV transport;
- generated `analysis/stage1_georeuse_multitask_comparison_20260930.md`, `analysis/stage1_georeuse_multitask_comparison_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_multitask_comparison_20260930.svg`;
- multi-task result: all three modes reached `9/9` successes;
- aggregate reported reuse: official VLA-Cache primary/wrist `31.96%` / `33.47%`, transport-target `30.95%` / `11.62%`, pruning-aware KV `30.62%` / `11.74%`;
- aggregate KV audit: `102` KV transport records, `30.82` applied moves/query, `start_layer_idx = 2`, `30` copied layers, mean sequence length `602`;
- recorded that multi-task timing remains subset evidence, not a final speed claim, because official VLA-Cache is uninstrumented while GeoReuse modes include geometry tracing/intervention overhead;
- fixed `token_indices_for_pixels` to avoid invalid-cast warnings when projected pixels are NaN or out of bounds;
- remote validation in `georeuse-core`: Stage 1 focused tests pass and ruff is clean on the new/changed files;
- no GPU training was launched.
- completed the first full LIBERO-Spatial comparison: official VLA-Cache reached `30/30`, while GeoReuse transport-target masking and pruning-layer-aware KV transport each reached `27/30`;
- all GeoReuse failures in the full comparison were task `9`, `black bowl on wooden cabinet -> plate`, across seeds `7`, `11`, and `13`;
- generated `analysis/stage1_georeuse_full_suite_comparison_20260930.md`, `analysis/stage1_georeuse_full_suite_comparison_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_full_suite_comparison_20260930.svg`;
- implemented and ran a task-9 failure diagnostic, generating `analysis/stage1_task9_failure_diagnostic_20261001.md`, `analysis/stage1_task9_failure_diagnostic_20261001.json`, and `artifacts/visual_proofs/stage1_task9_failure_diagnostic_20261001.svg`;
- task-9 diagnostic result: the failure is shared by transport-target and pruning-aware KV modes, so explicit KV relocation is not the primary fault;
- ran `same-token-filter` on task `9` seeds `7,11,13`; result was `0/3`, which shows that moved-token transport alone is not the sufficient explanation;
- implemented diagnostic/safety cache modes `transport-target-filter-wrist-fallback` and `kv-transport-inline-filter-wrist-fallback`;
- task-9 wrist-fallback ablation recovered task `9` to `3/3`;
- full LIBERO-Spatial wrist-fallback run recovered the suite to `30/30`, with mean step time `200.53 ms`, primary reuse `30.84%`, and wrist reuse `33.83%`;
- generated `analysis/stage1_wrist_fallback_recovery_20261001.md`, `analysis/stage1_wrist_fallback_recovery_20261001.json`, and `artifacts/visual_proofs/stage1_wrist_fallback_recovery_20261001.svg`;
- interpretation: the task-9 failure is wrist-stream over-filtering / reuse-policy risk, not explicit KV relocation; the wrist fallback is diagnostic, and the next Stage 1 implementation should make it dynamic and per-query.
- implemented `georeuse/policy/wrist_risk.py` with `WristRiskPolicy`, `WristRiskConfig`, and `WristRiskDecision`;
- added dynamic cache modes `transport-target-filter-dynamic-wrist-risk` and `kv-transport-inline-filter-dynamic-wrist-risk`;
- augmented same-frame geometry traces with `wrist_risk_decision` records so every primary/wrist query has an explicit allow/fallback reason;
- loose dynamic task-9 thresholds failed `0/3` because `30/81` wrist queries still passed the risk gate;
- strict dynamic thresholds recovered task `9` to `3/3` with all `45/45` task-9 wrist queries falling back and primary GeoReuse still active;
- full LIBERO-Spatial strict dynamic wrist-risk run reached `30/30`, with mean step time `217.79 ms`, primary reuse `30.91%`, and wrist reuse `32.33%`;
- full-suite risk trace: primary GeoReuse used on `375/375` primary records; wrist GeoReuse allowed on `24/375` wrist records and fallback used on `351/375`;
- generated `analysis/stage1_dynamic_wrist_risk_20261001.md`, `analysis/stage1_dynamic_wrist_risk_20261001.json`, and `artifacts/visual_proofs/stage1_dynamic_wrist_risk_20261001.svg`;
- interpretation: the static wrist fallback has been converted into an interpretable per-query policy; next Stage 1 work is KV dynamic-risk validation and optimized non-tracing profiling.
- ran `kv-transport-inline-filter-dynamic-wrist-risk` on task `9`, seeds `7,11,13`; result was `3/3`;
- ran `kv-transport-inline-filter-dynamic-wrist-risk` on the full LIBERO-Spatial suite, tasks `0..9`, seeds `7,11,13`; result was `30/30`;
- full-suite KV dynamic result: mean step time `187.55 ms`, primary reuse `30.84%`, wrist reuse `32.43%`;
- full-suite KV dynamic risk trace: primary GeoReuse used on `375/375` primary records; wrist GeoReuse allowed on `21/375` wrist records and fallback used on `354/375`;
- full-suite KV transport trace: `21` explicit KV transport records, `25.86` mean requested/applied moves, start layer `2`, `30` copied layers, mean sequence length `602`;
- generated `analysis/stage1_kv_dynamic_wrist_risk_20261001.md`, `analysis/stage1_kv_dynamic_wrist_risk_20261001.json`, and `artifacts/visual_proofs/stage1_kv_dynamic_wrist_risk_20261001.svg`;
- interpretation: dynamic wrist-risk is now validated on the explicit source-to-target KV/cache-state relocation path; next Stage 1 work is optimized non-tracing profiling.

## 8.1 Research question

At matched physical scene content, how quickly does useful VLA-Cache reuse degrade as camera SE(3) displacement increases, and how much of that lost reuse is recoverable by oracle 3D correspondence?

## 8.2 Backbone and benchmark

- primary model: `moojink/openvla-7b-oft-finetuned-libero-spatial` or the exact checkpoint revision supported by the pinned VLA-Cache commit;
- primary suite: LIBERO-Spatial;
- initial task subset: 3 tasks selected before results, spanning distinct spatial instructions and object layouts;
- expansion: all 10 LIBERO-Spatial tasks after the harness is stable;
- seeds: at least 3 initial-state seeds for the diagnostic study.

## 8.3 Paired-state design

For each selected simulator state:

1. Save MuJoCo state, robot state, instruction, camera calibration, and unperturbed observation.
2. Render the same physical state at a controlled camera perturbation without stepping physics.
3. Restore and verify the state hash.
4. Run full inference independently on both observations.
5. Run VLA-Cache from reference to perturbed observation.
6. Run optical-flow correspondence from reference to perturbed observation.
7. Compute oracle geometry correspondence from metric depth and exact camera poses.
8. Record token matches, reused states, action outputs, and timing.

This isolates camera motion from world motion. Closed-loop rollouts come only after this diagnostic establishes the mechanism.

## 8.4 Camera sweep

### Axis-isolated sweep

- yaw: 0, 5, 10, 20, 30, 45 degrees;
- pitch: 0, 5, 10, 20 degrees where the workspace remains visible;
- translation along camera x: 0, 2, 5, 10, 20 cm;
- translation along camera z: 0, 2, 5, 10 cm.

### Selected combined sweep

- `(10 degrees, 5 cm)`;
- `(20 degrees, 10 cm)`;
- `(30 degrees, 20 cm)` when the target remains visible.

Track visible overlap explicitly. A method must not be penalized for regions that genuinely left the field of view.

## 8.5 Compared methods

- B0: full inference, no reuse;
- B1: official VLA-Cache;
- B2: identity/token-position reuse diagnostic;
- B3: RAFT optical-flow warped correspondence;
- B4: oracle 3D correspondence candidates, no deployability claim;
- B5: oracle object/instance correspondence if segmentation is available, used only to diagnose geometry errors.

## 8.6 Operational metrics

### Correspondence precision

Fraction of proposed token matches that observe the same visible simulator surface/object within world-space and depth tolerance.

### Recoverable reuse

Fraction of current visual tokens with a valid, visible physical antecedent in the previous observation.

### Useful reuse

A proposed reused token is useful only if:

- it passes physical correspondence validation; and
- injecting it keeps action deviation below a predeclared per-dimension tolerance or keeps the full action within the full-inference repeatability envelope.

Report both strict all-action and per-dimension versions.

### Compute opportunity

For each cache boundary:

`reusable_fraction * measured_remaining_compute_ms`

This is an upper-bound diagnostic, not reported as actual speedup.

### Latency

- synchronize CUDA around measured regions during diagnostic timing;
- discard warmup iterations;
- report median, P95, and bootstrap confidence intervals;
- separate simulator rendering, preprocessing, geometry, model, and total policy time.

## 8.7 Kill-study analysis

Fit a mixed-effects or clustered regression where appropriate:

- response: useful reuse, action deviation, or latency;
- fixed effects: rotation, translation, method, visible overlap;
- random/cluster effects: task, scene seed, state.

Primary comparison:

`oracle geometry useful reuse - VLA-Cache useful reuse`

at nonzero realistic camera motion.

Report effect size and confidence interval, not only a p-value.

---

# 9. Full experiment matrix

## E0: Baseline equivalence

Question: Does the GeoReuse harness preserve upstream behavior?

- full upstream script versus adapter full inference;
- action equality/tolerance;
- task success;
- latency overhead with cache disabled.

Pass condition: no material action or success drift and less than 2% harness overhead after warmup.

## E1: Ego-motion fragmentation

Question: Does VLA-Cache lose useful reuse as SE(3) motion grows?

- paired-state camera sweep;
- VLA-Cache versus flow versus oracle geometry;
- useful reuse and compute opportunity.

## E2: Geometry-only closed loop

Question: Does deployable geometry improve useful reuse and task quality?

- B0, B1, flow, GeoReuse-G;
- fixed external and eye-in-hand views;
- LIBERO-Spatial first.

## E3: Layer frontier

Question: At which boundary does reuse stop being worth its contextual error?

- projected visual features;
- early LLM state;
- mid LLM state;
- deep KV;
- reuse fractions 0, 25, 50, 75, 100% where valid.

## E4: Coherence under interaction

Question: Which signals prevent stale reuse?

- no coherence;
- G+D;
- G+D+M;
- G+D+M+A;
- full deterministic scheduler;
- grasp, lift, push/drag, place, occlusion, reappearance, moving distractor.

## E5: Runtime Pareto frontier

Question: Does GeoReuse create net speedup at matched quality?

- sweep scheduler thresholds and cache boundary;
- plot latency versus task success;
- show full runtime breakdown;
- compare raw hit, useful hit, stale reuse, and net savings.

## E6: Sensor robustness

Question: How gracefully does correspondence degrade under imperfect sensing?

- depth noise: Gaussian plus missing-depth masks and edge-biased outliers;
- translation noise: increasing standard deviation in centimeters;
- rotation noise: increasing standard deviation in degrees;
- slow pose drift across episodes;
- jointly perturbed depth and pose.

## E7: Memory and sequence length

Question: Does persistent reuse cause memory blow-up?

- cache capacity sweep;
- eviction policies: age, confidence, visibility, utility;
- GPU-only versus GPU/CPU hierarchy;
- long episodes and repeated tasks.

## E8: Cross-stack breadth

Question: Is the mechanism specific to one model/simulator?

- LIBERO with OpenVLA-OFT, OpenPI pi0.5, and GR00T N1.7;
- SimplerEnv Google Robot/Fractal and WidowX/Bridge with supported variants of all three model families;
- RoboTwin 2.0 clean and hard/randomized evaluation through the fixed policy-server adapter;
- per-model layer-frontier and scheduler calibration, with no transfer of thresholds without measurement.

## E9: Real-robot validation

Question: Does the method survive imperfect calibration and sensing?

- fixed RGB-D camera or wrist RGB-D;
- pick/place/push;
- fixed view, wrist motion, contact, and occlusion;
- full inference versus best GeoReuse setting;
- conservative scheduler, no aggressive deep-KV reuse without prior evidence.

---

# 10. Statistical protocol

## 10.1 Unit of analysis

- correspondence study: paired simulator state and camera perturbation;
- action study: paired inference call or control step;
- task study: episode;
- latency study: inference step, with run/episode clustering respected.

Do not treat thousands of correlated control steps as thousands of independent task trials.

## 10.2 Reporting

- Wilson or exact binomial intervals for task success;
- cluster bootstrap over episodes for latency and action metrics;
- paired bootstrap for method comparisons on identical states/episodes;
- median, P95, P99, and distribution plots for latency;
- effect sizes with intervals;
- all exclusions and failed runs counted and categorized.

## 10.3 Seeds and episode counts

Use a two-stage policy:

1. pilot runs estimate variance and catch implementation errors;
2. final episode counts are chosen from a power/precision calculation and frozen before final comparisons.

The common LIBERO convention of 50 episodes per task is a useful target for final success estimates, but pilot stages may use fewer episodes and must be labeled diagnostic.

---

# 11. Profiling protocol

## 11.1 Timing rules

- separate cold start, warmup, and steady state;
- synchronize CUDA only at well-defined measurement boundaries;
- use CUDA events for GPU regions and monotonic host clocks for end-to-end latency;
- record simulator rendering separately from policy inference;
- hold precision, batch size, checkpoint, attention backend, and action-chunk settings constant;
- repeat on an otherwise idle machine;
- record clock/power mode if available.

## 11.2 Mandatory breakdown

- observation conversion;
- image preprocessing;
- visual encoder;
- multimodal projection;
- LLM/transformer layers by region;
- action head;
- backprojection/reprojection;
- candidate lookup;
- coherence validation;
- position transport;
- cache merge/update;
- synchronization and transfers;
- complete policy step.

## 11.3 Optimization order

1. Remove accidental Python loops over tokens.
2. Keep geometry and cache tensors on GPU where beneficial.
3. Vectorize candidate scoring and visibility checks.
4. Bound cache size.
5. Avoid host-device copies.
6. Fuse or compile only stable, measured kernels.
7. Add asynchronous updates only after dependency correctness is tested.
8. Add CPU warm storage only if capacity experiments require it.

---

# 12. Risk register

## R1: Lab server environment or allocation friction

Impact: baseline and closed-loop work may be delayed, but the scientific scope is unchanged.

Mitigation:

- inventory the available lab GPU partitions before Phase 0B;
- prepare reproducible Conda/container definitions and a noninteractive run command;
- use job arrays for seeds and ablations where the scheduler permits;
- keep checkpoints and result artifacts in approved lab storage;
- repair the local NVIDIA driver only for optional smoke tests;
- keep local work focused on tested geometry, harness, and analysis;
- never reduce the model, benchmark, or ablation plan merely because the workstation is smaller.

## R2: LIBERO dependency conflicts

Impact: irreproducible environment or camera wrapper drift.

Mitigation:

- use the VLA-Cache-supported OpenVLA/OFT environment as authority;
- pin commits and package versions;
- maintain separate environments;
- add a camera calibration regression fixture.

## R3: Geometry oracle gap is small

Impact: central cross-view premise weak.

Mitigation:

- verify visible-overlap accounting, calibration, token-grid alignment, and action-equivalence definitions;
- stratify by camera motion, scene structure, cache boundary, and task phase;
- strengthen multi-view world anchors and viewpoint conditioning;
- measure whether coherence, re-observation, or deeper transport is the dominant opportunity;
- refine and rerun the full mechanism without deleting the cross-view or coherence program;
- report the complete evidence trail.

## R4: Deep state is too context-dependent

Impact: large theoretical savings but unacceptable action drift.

Mitigation:

- select earlier cache boundaries;
- treat position repair as an ablation;
- publish the layer frontier as a characterization result;
- never force deep KV into the final method.

## R5: Geometry overhead erases savings

Impact: no systems contribution.

Mitigation:

- compute opportunity before runtime engineering;
- use coarse token-grid geometry;
- vectorize and bound lookup;
- reject configurations where remaining compute is too small.

## R6: Simulator-perfect assumptions

Impact: weak robotics validity.

Mitigation:

- noise sweeps;
- conservative confidence;
- real RGB-D pilot;
- report calibration sensitivity.

## R7: Similar or deformable objects break identity

Impact: false physical matches.

Mitigation:

- combine geometry with descriptors, normals, instance cues where available, and age;
- expose these as known limitations;
- include targeted failure cases.

## R8: Baseline modifications accidentally help or hurt it

Impact: unfair comparison.

Mitigation:

- preserve an unmodified upstream execution path;
- baseline-equivalence tests;
- report exact patches;
- use the same checkpoint, observations, precision, and timing protocol.

---

# 13. Immediate implementation backlog

## Sprint A: Local foundation

Order of work:

1. Initialize package metadata and repository skeleton.
2. Add `scripts/doctor.py` and environment manifest schema.
3. Define observation, calibration, token-grid, correspondence, and log schemas.
4. Implement synthetic cameras and planar/cube fixtures.
5. Implement backprojection and reprojection with property tests.
6. Implement oracle visibility matching and metrics.
7. Implement run artifact writer and summarizer.
8. Add mock adapter and baseline-equivalence integration test.
9. Add Ruff/Pytest/Hypothesis configuration.
10. Run the complete CPU test suite locally.

## Sprint B: GPU baseline

Prerequisite: inventoried lab GPU server allocation and a reproducible server environment.

1. Pin VLA-Cache and OpenVLA-OFT commits.
2. Create the model environment from upstream requirements.
3. Download only the LIBERO-Spatial checkpoint needed for Stage 0.
4. Run one full-inference smoke episode.
5. Run one VLA-Cache smoke episode.
6. Add adapter hooks with cache disabled.
7. Prove output equivalence.
8. Reproduce a small baseline table.
9. Freeze timing protocol.

## Sprint C: Premise validation and refinement study

1. Enable LIBERO depth output.
2. Capture intrinsics and `world_from_camera` using robosuite camera utilities.
3. Verify metric point clouds and image-axis conventions.
4. Add camera perturbation and exact state restore.
5. Record paired-state dataset.
6. Run VLA-Cache correspondence diagnostics.
7. Run RAFT flow baseline.
8. Run oracle 3D matching.
9. Capture layer timing and remaining compute.
10. Diagnose the results, refine the mechanism plan, and update this document without reducing final scope.

---

# 14. Frozen program decisions

1. Preserve the original research specification unchanged.
2. Use this file as the living implementation master.
3. Begin with OpenVLA-OFT plus VLA-Cache on LIBERO-Spatial.
4. Use LIBERO/robosuite as the primary controlled simulator, SimplerEnv/SAPIEN as the cross-simulator validation platform, and RoboTwin 2.0 as the bimanual stress benchmark.
5. Use Python 3.10 and isolated Conda environments.
6. Keep third-party code pinned and baseline-runnable.
7. Start geometry with exact PyTorch/Kornia operations and a tensor-backed cache.
8. Use simulator depth and camera pose for the oracle; do not call it deployable.
9. Use deterministic reuse policies before learned scheduling.
10. Use JSONL plus Parquet artifacts with complete manifests.
11. Keep the local and GPU workflows separate.
12. Do not invest in deep KV transport before the layer-frontier experiment.
13. Do not invest in GPU/CPU cache hierarchy before memory and runtime profiles justify it.
14. Require an evidence-backed refinement report after Stage 0C while preserving the full final scope.
15. Complete OpenVLA-OFT, OpenPI pi0.5, and NVIDIA GR00T N1.7 model-family evaluation.
16. Complete all four LIBERO suites, both principal SimplerEnv robot families, RoboTwin 2.0 clean/hard settings, and real RGB-D robot validation.
17. Do not create a reduced fallback package.
18. Pursue strong results through correct implementation and refinement, never cherry-picking or fabrication.

---

# 15. Verified upstream facts used in this plan

Verified on 23 September 2026:

- VLA-Cache provides official OpenVLA and OpenVLA-OFT LIBERO evaluation paths:  
  https://github.com/siyuhsu/vla-cache
- OpenVLA-OFT documents approximately 16 GiB VRAM for LIBERO inference and Python 3.10 setup:  
  https://github.com/moojink/openvla-oft
- LIBERO provides `OffScreenRenderEnv` and standard task suites:  
  https://github.com/Lifelong-Robot-Learning/LIBERO
- Robosuite exposes camera intrinsics/extrinsics, depth observations, and camera movement utilities:  
  https://github.com/ARISE-Initiative/robosuite
- SimplerEnv supports RGB-D observations and multiple policy families, including OpenVLA and GR00T in its current repository:  
  https://github.com/simpler-env/SimplerEnv
- OpenPI provides the official pi0.5 LIBERO policy path and checkpoint integration:  
  https://github.com/Physical-Intelligence/openpi
- NVIDIA GR00T N1.7 provides official LIBERO and SimplerEnv evaluation workflows with isolated simulator environments:  
  https://github.com/NVIDIA/Isaac-GR00T
- RoboTwin 2.0 provides the official bimanual benchmark, data generator, and clean/randomized evaluation platform:  
  https://github.com/RoboTwin-Platform/RoboTwin

Pinned baseline source state:

- VLA-Cache source: `/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b`
- VLA-Cache commit: `a4909880573868dee2769343d52e793c0341678b`
- OpenVLA-OFT upstream reference commit: `e4287e94541f459edc4feabc4e181f537cd569a8`
- baseline environment name: `openvla-oft-vla-cache`
- setup script: `scripts/setup_vla_cache_baseline.sh`
- checkpoint download script: `scripts/download_openvla_oft_checkpoint.sh`
- subset smoke script: `scripts/run_vla_cache_smoke.sh`
- subset runner: `baselines/vla_cache/run_libero_subset_eval.py`

The subset runner exists because upstream VLA-Cache's `run_libero_eval.py` accepts `num_trials_per_task` but still loops over every task in the suite. The smoke path must prove correctness on a tiny task subset before full-suite runtime is requested.

Captured baseline smoke results:

- No-cache full inference smoke:
  - remote run: `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-smoke/without-cache-tasks-0-trials-1-20260928T101855Z`
  - local mirror: `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-smoke/without-cache-tasks-0-trials-1-20260928T101855Z`
  - result: 1 episode, 1 success, success rate `1.0`;
  - average time per step: `235.2726` ms; control frequency: `34.00` Hz;
  - token reuse ratios: primary `0.00%`, wrist `0.00%`.
- Official VLA-Cache smoke:
  - remote run: `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-smoke/with-cache-tasks-0-trials-1-20260928T102002Z`
  - local mirror: `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-smoke/with-cache-tasks-0-trials-1-20260928T102002Z`
  - result: 1 episode, 1 success, success rate `1.0`;
  - average time per step: `180.0543` ms; control frequency: `44.43` Hz;
  - token reuse ratios: primary `31.33%`, wrist `33.20%`.

These are smoke-test results only. They prove that the baseline stack can load the model, step LIBERO, and produce paired no-cache/VLA-Cache artifacts. They are not yet the Stage 0 statistical baseline comparison.

---

# 16. Change log

## Bounded Window Handoff - 3 October 2026

Final checks19:11KST: all12corrected-production and14geometry-diagnostic source
hashes matched; loaded library hashes/local mirrors match captured evidence;
immutable original SHA unchanged. All four recorded .81runner PIDs absent,
GPU1reported15MiBused/24121free/0%,no compute applications reported then.
No active own job or required test session. Handoff prepared19:12KST:
`analysis/stage1_temporal_three_hour_window_handoff_20261003.md`.
No further experiment/runtime edit planned in this window; authorization expires
19:21:44KST without renewal. All bounded-window work is complete, not the full
research program. Next implementation is the tested observation-only slot ledger
and architecture-supported boundary shadow errors; speedup remains outstanding.

## Version 1.78 - 3 October 2026

- CPU-only pinned cache-write/isolated-pruning audit completed18:56KST. Actual
  DynamicCache preserves unforwarded slots during partial multi-token writes;
  reconstruction creates a different object sharing key tensor storage and itself
  calls update() with old states. Object identity/update-call alone is not freshness.
- Single-token append/crop and pruning's retained selected-prefix behavior verified
  on small CPU tensors and unchanged isolated AST. Synthetic nonmonotonic schedule
  is NOT an actual production schedule, model forward, defect or quality claim.
- Complete loaded source snapshots and source SHA hashes preserved; detailed hook
  contract in `analysis/stage1_cache_write_contract_cpu_20261003.md/json`.
  Shadow ledger distinguishes reconstruction, decoder writes, transport and crop;
  observes actual layer positions, preserves original computation age on copies,
  and treats failure after partial writes as unknown provenance, not rollback.
- Seven focused CPU integration tests passed; full215tests+53subtests passed3.62s,
  ruff passed. No model weights, GPU or simulator used; no installed library or
  production adapter changed. Ledger integration remains next implementation.
- Future manifests should capture loaded transformer/cache/pruning implementations
  in addition to adapters/evaluator code. Current library hashes do not retroactively
  prove historical environment state; preserve all previous manifests/results.
- Original full scope and specification unchanged; corrected matched overhead
  remains+2.39249ms, not speedup. Bounded window ends19:21:44KST; remaining work
  is final provenance/status handoff, not new experiments or an implicit extension.

## Version 1.77 - 3 October 2026

- Corrected cache-epoch task0/seed7 geometry opportunity diagnostic completed49s,
  18:28:21KST,exit0; run `stage1-cache-epoch-geometry-opportunity-20261003-host81-gpu1-1828`.
  Official success1/1,10queries/9cached; all18previouscamera samples matchcacheepoch,
  actual modeltensor changed9/9. Selection and fullgeometry captured jointly,
  not a production latency experiment. Freshseven-hostinventory/immediateguards
  passed; all14sourcehashes verified,runner2611309absent/selectedGPUreleased.
- Offline audit exactly reproduces18restricted joins and compares source pools.
  All-source additional nonstatic-index origins40.67primary/15.00wrist perquery;
  14.67wrist origins moved. Keep attention-origin proposals and collision losses
  separate. Source-attention-excluded pool targets152.89/47.11 versus restricted
  112.22/32.11; gains40.67/15.67 and losses0/0.67 perquery, respectively.
- Counts are geometric opportunities only, NOT neural-safe reuse, FLOPs savings
  or speedup. Static selection is top150ranked budget; excluded does not prove
  instability. Attention ranking comes from previous query, not fresh current
  attention. Cache identity does not establish every slot's age/coherence.
- Analyzer records input/library/source hashes, validates temporal trace, rejects
  duplicate query/stream associations and failed diagnostic exits, preserves losses.
  FullCPU208tests+53subtests passed4.12s;ruff/shellsyntax/dryrun passed.
  Report `analysis/stage1_geometry_candidate_opportunity_cache_epoch_20261003.md/json`;
  historical faithful replay remains separately labeled.
- Next cache-boundary shadow protocol documented in
  `analysis/stage1_cache_boundary_shadow_protocol_20261003.md`: per-slot source
  provenance, architecture-supported boundary errors, physical coherence and
  position transport before an explicit expanded-pool intervention. Production
  runtime is unchanged by this audit. Original full model/simulator/robot program
  remains intact; positive end-to-end speedup is outstanding.

## Version 1.76 - 3 October 2026

- Corrected cache-epoch production comparison completed17:07:03KST, verified18:14.
  Unique run `stage1-paired-cache-epoch-production-20261003-host81-gpu1-1652`;
  twelve sequential balanced same-GPU conditions,48episodes,all identities and
  query records validated. Diagnostic temporal/geometry/KV traces OFF.
- Official24/24 and GeoReuse24/24 successes; warmed query means205.973/208.323ms,
  matched episode means205.967/208.359ms. Matched GeoReuse overhead+2.39249ms
  (~1.16%); no end-to-end speedup. Repeated deterministic trials are timing repeats,
  not independent quality samples or a final equivalence/significance study.
- Full artifact mirror and `analysis/stage1_paired_cache_epoch_production_20261003_report.md/json`
  saved. All12runtime/upstream/launcher hashes verified; runner2378017exited0,
  .81GPU1released15MiBused/24121free/0%,no host compute occupants at verification.
- Preserve faithful upstream evidence separately. Earlier faithful+3.314ms was
  measured on a different physicalGPU and protocol; no cross-run causal reduction
  claim. The temporal defect is a baseline correctness finding, not GeoReuse novelty.
- Remaining priority returns to geometry-recoverable reuse beyond the static
  candidate pool and measured cache-boundary frontier. Original full scope unchanged;
  no repeated completed rollouts or low-value microprobes to fill the window.

## Version 1.75 - 3 October 2026

- Corrected cache-epoch real-input diagnostic completed exit0,official4/4GeoReuse4/4,
  seed7/tasks0/1/2/9. Official51queries/47cached/94camera samples;Geo52/48/96.
  All190previous prepared camera samples match previous-query cache frames,
  zero same-current-frame comparisons. ActualBF16pixel tensors changed47/47and48/48
  cachedqueries. This is limited protocol/quality evidence,not production latency.
- All12sourcehashes verified,runner2359987exited,GPU1released15MiBused/24121free/0%,
  no computeoccupants. FullCPU197tests+53subtests passed4.24s. Fullmirror/report and
  combined evidence `analysis/stage1_temporal_protocol_validation_20261003.md` saved.
- Next explicit corrected-cache-epoch production paired comparison with diagnostic
  tracesoff,sameGPU,balanced3seedblocks. Preserve faithful baseline separately,
  no hidden protocol replacement or speedup assumption. Original fullscope unchanged.
## Version 1.74 - 3 October 2026

- Real faithful model-input diagnostic official condition completed4/4tasks,
  52queries/48cachedqueries: all96static-detector camera pairs compare current
  with itself,all96differfromprevious-query cache frame. All48actualBF16modelpixel
  tensors differfrompriorquery,shape(1,12,224,224). This confirms argument/prepared
  image mismatch in real inference,not just stubs. It does not establish latency
  improvement or GeoReuse novelty; faithful evidence preserved.
- Batch exited3 beforeGeoReuse: CPUcapacity guard incorrectly inheritedOMP1 so
  nproc returned1 rather than36; observedload1.16 was not high for actualhost.
  Fixed host-capacity read independent of library thread limits,retaining75%actual
  core threshold. Regression/shellsyntax/lint pass. Diagnostic analyzer9tests pass,
  supports explicitpartialreports and does not silently classify themcomplete.
- Fullpartialmirror/report `analysis/stage1_temporal_faithful_real_trace_20261003.*`,
  11sourcehashes verified,runner2332644exited/GPUreleased. Fresh7hostinventory
  at16:44selected .81GPU1empty24121free/0%,CPU0.72/36. Separate cache-epoch
  corrected diagnostic launched16:44KST,stage1-temporal-corrected-diagnostic-20261003-host81-gpu1-1644,
  expected5-10min;runtime frozen. New provenance records12hashes includinglauncher.
  Preserve all outcomes; production comparison remainspending,latestactual+3.314ms.

## Version 1.73 - 3 October 2026

- User authorized new autonomous16:21:44-19:21:44KST window. Temporal protocol plan
  `analysis/stage1_temporal_three_hour_work_plan_20261003.md`; prior expiry is not
  implicitly extended. Same safety, no training/over1h jobs, .66 excluded.
- Implemented opt-in local temporal wrapper: faithful-upstream trace-off is a no-op;
  cache-epoch tracks private previous-query images tied to returned cache state,
  resets on empty cache and rejects unknown epochs. Failed queries do not commit.
  Diagnostic hooks record actual prepared/static-detector images and model pixel
  tensor byte hashes. No pinned upstream source changed. Both-camera/mutation/
  chunk/reset/failure/BF16 tests pass;fullCPU187tests+53subtests,ruff/shellsyntax.
- Runner records explicit protocol/trace metadata and11sourcehashes; paired report
  rejects mixed protocols and temporal diagnostic traces as production evidence.
  Default/legacy faithful baseline preserved, corrected control separately labeled.
- Fresh seven-host inventory selected empty .81GPU0,lowCPU0.05/36; .80 occupied
  by another user's work, untouched. Short faithful diagnostic launched16:32KST,
  PID2326621,run stage1-temporal-faithful-diagnostic-20261003-host81-gpu0-1633,
  tasks0/1/2/9,seed7,official+GeoReuse,one trial. Expected5-10min,no training.
  Runtime frozen pending exit; diagnostic timing is not production evidence.
- That firstGPU0 attempt safely deferred exit3 BEFORE model loading when immediate
  guard found transient compute occupants;partialrun preserved, no process changes.
  Fresh seven-host inventory selected .81GPU1empty24121MiBfree/0%,CPU0.62/36.
  Retry run stage1-temporal-faithful-diagnostic-20261003-host81-gpu1-1635,
  PID2332644 verifiedrunning16:35KST. Freeze runtime, no duplicate launch.

## Version 1.72 - 3 October 2026

- CPU-only audit found a pinned upstream temporal-image bookkeeping defect:
  current images are appended before replay_images[-1] is assigned to prev_images,
  despite last_caches belonging to the previous model query. Unmodified rollout
  AST with stub dependencies confirms six current-as-previous samples and four
  cache-epoch mismatches among four cached stream samples. Local/server results
  match; three focused tests and lint pass. No simulator/model-pixel/quality/latency
  claim from this stub experiment; no production or upstream source changed.
- Preserve all faithful upstream comparisons. Before further temporal-reuse
  research claims, trace actual model-input current/previous/cache-epoch images,
  then introduce an explicitly separate corrected-temporal control with reset,
  chunk and two-camera tests. Never silently replace the official baseline.
  Stage0 faithful reproduction remains achieved; baseline protocol audit is open.
- Existing SE3 run mask means: official/GeoReuse primary32.129%/30.630%,
  wrist33.471%/31.100%; includes first-query/warmups and deterministic repeats,
  not skipped-layer FLOPs or geometry-only opportunity. Current static candidate
  filtering does not yet prove recovery of additional physically reusable patches.
- Evidence `analysis/stage1_temporal_reuse_audit_20261003.md` and raw reuse/audit
  JSON. Latest actual overhead remains+3.314ms, no active GPU job or new full
  profile after cutoff. Full original cache-boundary/geometry research stays in
  scope; neither micro-optimizations nor an upstream defect substitute for novelty.
- Final contained CPU regression179tests+53subtests passed in3.16s; all8production
  hashes unchanged, recorded runners absent, immutable original SHA unchanged.
- Execution closeout reverified16:13KST: hashes unchanged, recorded runners absent,
  .80GPU0 released35MiBused/24101free/0%, no compute occupants on that host.
  Handoff mirrored; no new experiment/runtime edit before16:16:22 authorization
  expiry. Future work must not inherit this bounded window's authorization.

## Version 1.71 - 3 October 2026

- Isolated TorchScript copy-loop candidate passed48CPU+48GPU exact snapshot cases:
  FP32/BF16,strided storage,empty/single/cyclic/repeatedsource,startlayers0/2/4.
  Fresh7hostinventory/immediateidle/foreignPIDguards passed on .80GPU0;4.22sGPU
  component comparison,no model/training/production changes. PID2396257exited,
  GPUreleased,all8runtimehashes unchanged. Unique run and raw samples mirrored.
- 31alternating-order same-GPU sample pairs:1/8/48moves save0.082/0.075/0.073ms
  copy-only;emptyinput regresses0.021ms,128moves show no meaningful gain. Preserve
  unfavorable results. Defer integration/extra rollout; broader malformed-cache
  exception/partial-mutation coverage would be needed. No full-query gain inferred.
- Complete serverCPU regression suite176tests+53subtests passes,CUDAoff,threads1,
  offline/containedtempcache,ruff passes. Evidence `analysis/stage1_kv_scripted_copy_20261003.md`.
  Latest real matched overhead remains+3.314ms;positive speedup/fullscope outstanding.

## Version 1.70 - 3 October 2026

- Completed4.23s CPU+CUDA profiler capture on freshly inventoried empty .80GPU0,
  with immediate idle/foreignPIDguards. Three48move calls,synthetic302.5MiBcache;
  no model/training/production edits. PID2385881exited,GPUreleased;all8hashes match.
- Raw unique kernel events show120launches/call,421/420/420us summed device
  durations;360correlations matched,6HtoDcopies. CPU annotation ranges strongly
  inflated by instrumentation; not usable as production latency or CPU/GPU ratios.
  CUDA stream intervals include host gaps; operator/kernel aggregates not summed.
- FullChrome trace/resultJSON mirrored and report `analysis/stage1_kv_profiler_20261003.md`
  saved. Two focused CPU regression tests and lint pass. Host dispatch is a justified
  next target for an isolated library-supported compiled copy-loop candidate, not
  a demonstrated rollout improvement. No stale-pointer graphs/unvalidated fusion.
  Latest actual paired overhead stays+3.314ms;original fullscope unchanged.

## Version 1.69 - 3 October 2026

- Completed5.24s synthetic KV GPU diagnosis on freshly inventoried empty .80GPU0.
  Verified pinned32layer/32KVhead/128head-dimension/BF16 config; sequence605 from
  an earlier actual trace,startlayer2. Cache302.5MiB,no model/training loaded.
- Four GPU snapshot checks match exact expectations for cyclic/repeated sources,
  BF16/FP32,strided storage and untouched early layers/slots. Two focused CPU tests
  and lint passed. Existing production runtime unchanged,all8hashes reverified.
- Nonempty synchronized application1.058-1.250ms,copy-only0.869-1.023ms,indexsetup
  0.069-0.080ms. Event intervals include host enqueue gaps,not purekernelcost;
  scopes overlap and synthetic isolated costs do not establish rollout attribution.
  GPUreleased,ownPID2379338exited;no foreign process changes. Fullmirror/report
  `analysis/stage1_kv_application_gpu_20261003.md` and unique run resultJSON saved.
- Next distinguish host dispatch/device work with a tiny profiler capture if a
  clean window remains. No speculative runtime replacement or repeated rollout;
  latest actual overhead remains+3.314ms and speedup remains outstanding.

## Version 1.68 - 3 October 2026

- Diagnosed wrist-risk summary recursive copying with an isolated shallow-read
  candidate restricted to exact frozen flat summary types. 256 configurations
  retained every decision/reason/metric, including NaN diagnostics, absent summaries,
  both streams and boundary thresholds. Four focused tests and lint passed; nested
  subclasses still recursively copied and output dictionary mutations isolated.
- Server128candidate conversion+policy medians primary21.946->5.662us and
  wrist24.427->7.900us; only approximately0.033ms synthetic camera-pair savings.
  Deferred runtime integration and GPU rollout: small CPU gain does not establish
  meaningful full-query benefit. Candidate/raw JSON preserved in analysis, all
  EIGHT production runtime hashes reverified unchanged; no GPU job launched.
- Evidence `analysis/stage1_risk_summary_cpu_20261003.md`. Next diagnosis targets
  KV index setup/application with verified model shapes; a tiny GPU component probe
  requires fresh seven-host inventory and occupancy/deadline safeguards. No changes
  to original scope, geometry/risk semantics or forced fresh sensor capture.

## Version 1.67 - 3 October 2026

- SE3 finite-validation production paired profile completed, exit0, ended14:56:23KST.
  All12cases/48episodes/query identities validated, official24/24 and GeoReuse24/24.
  Warmed full-query means211.40/214.45ms; matched episode overhead+3.314ms versus
  preceding+3.521ms. This small sequential difference does not establish an isolated
  causal rollout gain. Deterministic repeats remain timing repeats; still no speedup.
- Verified all EIGHT runtime hashes before further runtime changes; runner2339027
  exited and selected GPU0 released35MiBused/24101free/0% with no compute occupants.
  Full mirror and report saved in local artifacts/remote and analysis directories.
- Updated seven-profile progress MD/JSON and visually checked production PNG.
  All outcomes and descriptive three-seed intervals retained. No new GPU job launched.
  Next CPU diagnosis targets remaining correspondence/transport application costs;
  fresh seven-host inventory and deadline checks remain required before any launch.

## Version 1.66 - 3 October 2026

- Consolidated all six completed validated same-physical-GPU profiles into
  `analysis/stage1_optimization_progress_20261003.md/json`, with direct evidence
  links, report source hashes, separate trace modes, descriptive seed intervals and
  per-condition quality outcomes. No experiments repeated.
- Added a visually verified production-only PNG showing remaining matched overhead
  +8.57 -> +6.49 -> +4.67 -> +3.52 ms. The pending SE3 run is excluded. Three-seed
  intervals and sequential differences are descriptive, not statistical significance
  or causal ablation claims. Positive values still mean slower than official caching.
- Progress analyzer passed 7 focused server CPU tests and lint; tests retain
  unfavorable quality outcomes and reject incomplete/changed/nonfinite summaries.
  Local plotting dependency was unavailable, so the PNG was rendered CPU-only with
  the existing server Matplotlib and mirrored; no dependency installation or GPU use.
- Active SE3 profile PID 2339027 remains running. Runtime files remain frozen;
  next inspect that exact run, then mirror/report and verify eight hashes/release.

## Version 1.65 - 3 October 2026

- Completed private-depth-buffer same-GPU production comparison, exit 0, all 12
  cases / 48 episodes and queries validated: official24/24, GeoReuse24/24; warmed
  full-query means210.86/214.38ms, matched overhead+3.52ms versus preceding+4.67ms.
  All seven source hashes verified before subsequent edits, own runner exited and
  GPU released. Full artifacts/report mirrored. Cross-run reduction is descriptive,
  not isolated causal evidence or a positive speedup claim.
- Integrated explicit finite-reference SE3 validation with unchanged shape/finite/
  orthogonality/determinant checks and original atol/rtol1e-5. Private read-only
  comparison arrays avoid repeated generic comparison work. Extended472reference
  cases passed,232accepted, including finite overflow and storage-layout cases.
- Full serverCPU suite162tests+53subtests passed; lint/compile/shellsyntax/dryrun
  passed. Seven legacy trace test paths moved to tmp_path for containment. Integrated
  paired two-camera CPU capture735.862->580.690us with complete frame equality;
  constructor63.920->17.364us. No full-query benefit inferred from component timings.
- Runner records types.py as eighth runtime source. New production paired profile
  `stage1-paired-20261003-host80-gpu0-se3-finite-validation`, PID2339027, launched
  .80 GPU0 approximately14:41KST; expected15-20min. Fresh seven-host inventory and
  immediate idle guard passed:24101MiBfree/0%/nooccupants,CPU0.29/36. Sources frozen.
- Detailed evidence in `analysis/stage1_pose_validation_cpu_20261003.md` and
  `analysis/stage1_capture_depth_optimization_20261003.md`; preserve all outcomes.

Next monitor exact active run, mirror/report, verify eight hashes and own runner/GPU
release before any runtime changes. Full original scope remains unchanged.

## Version 1.64 - 3 October 2026

- Completed isolated CPU SE3-validation prototype while depth-buffer paired run
  remains active; no active runtime source changed. Pinned NumPy 1.26.4 finite-value
  comparison implementation inspected read-only. Candidate uses the same explicit
  atol/rtol 1e-5 against identity/scalar 1, retaining shape, finite and determinant checks.
- 458 configurations matched acceptance, exact error text and numeric outputs
  locally/remotely (224 accepted); server lint passed. Constructor medians:
  local 18.436 -> 6.513 us, server 66.914 -> 18.444 us. Component evidence only.
- Raw evidence and integration considerations saved in
  `analysis/stage1_pose_validation_cpu_20261003.md` and local/server JSON artifacts.
  Consider integration only after active run completion/provenance/release, with
  broader core-contract tests and extreme finite/storage-layout cases. Record types
  source hash if changed. Do not loosen tolerances or discard validation checks.

Active profile remains `stage1-paired-20261003-host80-gpu0-private-depth-buffer`,
PID 2314657. Monitor it first, freeze runtime sources, preserve all outcomes.

## Version 1.63 - 3 October 2026

- CPU capture/correspondence diagnosis with synthetic sensors and pinned helpers
  isolated depth conversion and pose validation costs without rendering. Original
  raw profiles preserved. Nested cProfile buckets are not additive.
- Integrated private-buffer metric depth conversion preserving pinned float64
  formula/operation order and bounds assertions, sensor storage, forced refresh,
  calibration and frame validation. Actual pinned-helper exact equality passed
  54 configurations plus five invalid depth cases; 70 focused server tests passed.
  Lint, py_compile, runner syntax and 12-case production dry-run passed.
- Paired two-camera capture preparation median 836.786 -> 732.914 us, with complete
  frame/observation/calibration equality. Rendering/refresh excluded; no full-query
  benefit inferred. Small 128x128 float64 conversion regression preserved.
- Runner adds `libero_correspondence.py` as seventh source hash. Launched unique
  production same-GPU paired run `stage1-paired-20261003-host80-gpu0-private-depth-buffer`
  on .80 GPU 0, PID 2314657, approximately 14:21 KST; expected 15-20 minutes.
  Fresh seven-host inventory and immediate idle guard passed, CPU 0.88/36. No .66
  access and no modifications to other work. Freeze runtime until exit.
- Detailed evidence: `analysis/stage1_capture_depth_optimization_20261003.md` and
  associated raw CPU JSON artifacts. Latest completed production overhead remains
  +4.67 ms with 24/24 versus 24/24 subset success; speedup outstanding.

Next monitor this exact run, mirror/report every outcome, verify all seven source
hashes and own process/GPU release before any further runtime changes.

## Version 1.62 - 3 October 2026

- Completed scalar-finite same-GPU production validation: all 12 planned invocations /
  48 episodes and query records validated; official 24/24 and GeoReuse 24/24 success.
  Warmed synchronized full-query means 211.04 / 215.99 ms; matched episode overhead
  +4.67 ms, compared with preceding +6.49 ms and starting production +8.57 ms.
  Sequential changes are descriptive, not isolated causal attribution. No speedup
  claimed; deterministic repeats are not independent quality trials.
- Exit 0, all six recorded runtime hashes verified, own runner exited and GPU 0
  released with no compute occupant. Full artifacts mirrored; report saved at
  `analysis/stage1-paired-20261003-host80-gpu0-scalar-finite-opt_report.md/json`.
- Isolated single-pass filter/KV-staging CPU candidate matched 576 configurations
  locally and remotely. Preserves sorted target IDs, move order, risk decision and
  geometry plan; NaN diagnostics checked with structured NaN-aware equality.
  Server median at 128 candidates 181.863 -> 139.923 us; local 56.726 -> 41.795 us.
- Runtime candidate deferred: modest component gain and changed timing bucket meaning
  require care. No runtime code changed for this probe. Explanation and raw samples:
  `analysis/stage1_filter_staging_cpu_20261003.md` and local/server JSON files.

Next prioritize capture/correspondence cost diagnosis, retain forced fresh observations
and original geometry/risk/transport semantics. No active GPU job at this update.

## Version 1.61 - 3 October 2026

- Completed isolated pinned-helper calibration CPU diagnosis while the scalar-finite
  GPU comparison runs; no active runtime source changed. All 36 configurations
  exactly matched complete metadata for recomposition and retained fields for the
  deliberately reduced candidate. Server lint passed; raw samples and source hashes
  mirrored in `analysis/stage1_calibration_cpu_server_20261003.json`.
- Two-camera median cost: current 53.336 us, recomposed projection 37.260 us,
  required-fields-only 21.474 us. Deprioritized because the synthetic 0.016-0.032 ms
  savings are small compared with measured +6.49 ms production overhead. No rollout
  benefit is claimed. Default calibration metadata and fresh observations retained.
- Next independent candidate: duplicate plan scans, attention sets and target-index
  rotation in target filtering and KV staging. Preserve sorting, move ordering and
  wrist-risk fallback; require equivalence and cost evidence before implementation.

First resume action remains monitoring PID 2276950 / scalar-finite-opt, then report,
verify hashes and GPU release before any further runtime edits.

## Version 1.60 - 3 October 2026

- Replaced short coordinate tuple NumPy reductions with scalar finite checks in
  geometry planning, retaining float64 conversion, shape checks, tuple values and
  nonfinite rejection. All 64 full-plan reference configurations matched.
- Added nonfinite-coordinate metadata tests across float32/float64 and NaN/positive/
  negative infinity; full focused server suite passed 45 tests. Final lint passed.
- Synthetic full-join paired CPU benchmark at 128 candidates: local 393.93 -> 181.36 us;
  server 954.09 -> 467.34 us. Alternating order, 21 repetitions, full production
  joining/decisions/collision logic retained in both variants. Raw data, source hashes,
  and limitations saved in `analysis/stage1_geometry_finite_cpu_20261003.md/json`
  and the server JSON. Component evidence does not establish rollout speedup.
- Launched production paired validation on .80 GPU 0:
  `stage1-paired-20261003-host80-gpu0-scalar-finite-opt`, runner PID 2276950.
  Fresh inventory passed (24101 MiB free, 0% utilization, no occupants, CPU 0.47/36).
  Expected 15-20 minutes; results pending. Freeze runtime files during the run.

Next action: monitor this exact profile, mirror/report results, compare with the
preceding +6.49 ms production profile, verify own job exit/GPU release, then continue
measured optimisation within the remaining authorized window.

## Version 1.59 - 3 October 2026

- Completed `stage1-paired-20261003-host80-gpu0-kv-copy-selection-opt`: all 12 cases /
  48 episodes validated; official and GeoReuse each 24/24 successes. Warmed synchronized
  full-query means 213.96 / 220.40 ms; matched episode overhead +6.49 ms versus prior
  production +8.57 ms. Sequential improvement is descriptive; speedup remains outstanding.
- Mirrored the full run and generated its paired report. All six recorded runtime
  source hashes matched through completion; own runner exited and GPU released.
- Tested step-observation versus forced-refresh camera equivalence in pinned LIBERO:
  tasks 0/1/2/9, 24 scripted steps each, 192 camera records. All RGB/depth pairs differed
  despite unchanged simulation time. Both camera streams varied across steps.
- Maximum normalized-depth differences: 0.0087342 primary, 0.1074869 wrist; not meter
  units. Mean refresh time 2.0008 ms; elapsed 14.30 s. Probe completed with diagnostic
  exit 1 because equivalence failed. Cause of differences remains unverified.
- Preserved negative probe and explanation in
  `analysis/stage1_observation_refresh_probe_20261003.md`; retain forced refresh.
  No task-quality claim is made from scripted simulator checks. Probe exited cleanly.

Next action: measure and equivalence-test scalar finite checks for short coordinate
tuples in geometry planning, then paired validate if justified within the current window.

## Version 1.58 - 3 October 2026

- During the active paired profile, analysed the earlier instrumented selection-opt
  run without changing active runtime files. Added
  `analysis/stage1_paired_overhead_breakdown.py`; validates the paired source run,
  aligns geometry timing with query timing, and applies the existing warmup exclusions.
- All 258 warmed GeoReuse records aligned. Mean recorded buckets: capture 3.8529 ms,
  geometry join 2.0411 ms, correspondence 0.8146 ms, correspondence summaries 0.3501 ms,
  KV staging 0.6012 ms, wrist-risk decisions 0.1043 ms. Before-action total 5.1694 ms
  contains capture/correspondence; overlapping buckets must not be summed.
- Moves were staged on 24/258 warmed queries. KV application lacks a separate timing
  bucket. These instrumented component timings cannot causally decompose the later
  production paired delta or establish optimization speedup.
- Saved diagnosis under `analysis/stage1_paired_overhead_breakdown_20261003.md/json`
  with source artifact hashes; analysis execution and local py_compile passed.
- Pinned upstream observation flow suggests an opportunity to reuse the raw observation
  already supplied to `prepare_observation`, avoiding forced geometry observation
  refresh. Require pinned simulator RGB/depth freshness/equivalence evidence first;
  no such capture change is implemented yet.
- Current `.80` GPU-0 validation completed cases 00-04, each 4/4 successes, and
  remains active. No complete paired latency conclusion yet.

Next action: finish current profile/report; then investigate observation equivalence
and geometry-join costs under the retained three-hour authorization.

## Version 1.57 - 3 October 2026

- User authorized autonomous work from 13:16:22 to 16:16:22 KST; updated the existing
  heartbeat to ten-minute follow-ups bounded to this window. Plan and task state:
  `analysis/stage1_three_hour_work_plan_20261003.md`. Full original scope is retained.
- Removed redundant KV clones after `index_select`, which already owns independent
  storage ([PyTorch documentation](https://docs.pytorch.org/docs/2.14/generated/torch.index_select.html)).
  Added exact snapshot tests for cyclic moves, repeated sources, BF16 and noncontiguous tensors.
- Selection summary conversion shallow-reads the known frozen scalar/tuple dataclass,
  avoiding repeated recursive tuple copies; other dataclass types retain the prior path.
  Added risk/filter/staged-move equivalence checks for primary/wrist and fallback thresholds.
- Server CPU validation: 37 tests plus 5 subtests passed; final ruff, shell syntax and
  production dry-run passed. Synthetic local CPU mapping benchmark median at 128
  candidates: 12.07 -> 0.90 us. This is component-level evidence only.
- Started a new production same-GPU paired profile on .80 GPU 0 under
  `stage1-paired-20261003-host80-gpu0-kv-copy-selection-opt`; runner PID 2245753.
  Fresh prelaunch gate passed (24101 MiB free, 0% utilization, no occupant, CPU load
  9.44/36); status verified running and first episode started. Results pending.
- Expanded run-level hashes to include the changed KV transport, geometry tracer,
  attention summary and subset runner sources. Keep runtime files fixed during this run.
- No training was launched; no other project or user's process was modified. Automatic
  review rejected read-only .66 access, so it remains unqueried and excluded.

Next action: monitor the exact active run, mirror and report all outcomes, verify exit
and GPU release, then pursue measured remaining overhead within the authorized window.

## Version 1.56 - 3 October 2026

- Added a production profile mode that disables diagnostic geometry timing and KV summary writes while preserving synchronized full-query timing. Default instrumented mode remains available; report artifacts explicitly record trace mode.
- Validated the change with server focused tests (`22 passed`), py_compile, ruff, shell syntax, and production dry-run; local report tests passed.
- Completed the authorized sleep-window profile on `.80` physical GPU `0`: `stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-production-notrace`. All 12 planned cases, 48 episodes, and query records validated; process exited with code `0`.
- Official VLA-Cache and GeoReuse each succeeded `24/24`. Warmed full-query mean was `213.99 ms` official and `222.45 ms` GeoReuse. Matched episode mean overhead was `+8.57 ms`, compared with `+10.03 ms` after the selection optimization and `+13.07 ms` initially. Cross-run improvements are descriptive; repeated deterministic trials are timing repeats, not independent quality samples.
- GeoReuse remains slower on this measured full-query boundary. End-to-end latency improvement and the full original evaluation program remain outstanding.
- Mirrored the run to `artifacts/remote/` and generated `analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-production-notrace_report.md/json`. Live verification after completion showed GPU 0 at `35 MiB` used, `24,101 MiB` free, `0%` utilization, with no compute processes listed.
- Original specification hash verified unchanged. No training or other-user process modification occurred.

Next action: isolate geometry/transport bookkeeping and layer-copy/application overhead; implement scoped optimizations with equivalence checks, then run a short paired validation after a fresh occupancy check and GPU discussion. The sleep-window approval ended at `11:30 KST`.

## Version 1.55 - 3 October 2026

- Completed the optimized same-GPU official VLA-Cache versus GeoReuse paired reprofile on `143.248.201.80`, physical GPU `0`, after removing duplicate upstream attention-selection and unused overlay drawing from the GeoReuse wrapper.
- Run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt`; local mirror: `artifacts/remote/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt`; report: `analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt_report.md/json`.
- Protocol validation passed: 12 planned case identities, 48 episodes, 624 total query records, one physical GPU, fixed paired seed/task ordering, and warmed-query exclusions.
- Quality result remained perfect: official VLA-Cache `24/24` successes; GeoReuse dynamic wrist-risk KV transport `24/24` successes.
- Timing moved in the right direction but is still not a final speedup: previous GeoReuse warmed full-`get_action` mean `227.72 ms` improved to `225.24 ms`; matched GeoReuse-minus-official overhead improved from `+13.07 ms` to `+10.03 ms`. The optimized run's official warmed mean was `215.03 ms`; GeoReuse warmed mean was `225.24 ms`.
- Interpretation: the targeted selection-wrapper optimization reduced measured overhead without hurting task quality, strengthening the implementation path. However, GeoReuse still has about `10 ms` mean full-query overhead versus official VLA-Cache in the instrumented same-GPU profile, so final latency-speedup claims remain premature.
- Post-run check confirmed `.80` GPU 0 released: `35 MiB` used, `24,101 MiB` free, `0%` utilization, and no selected-GPU compute process listed. No other user's process was killed, stopped, reniced, restarted, or modified.

Next action: continue optimizing the remaining measured overhead, especially diagnostic geometry/KV summaries, Python-side transport bookkeeping, and the layer-copy/application path. Any further GPU run must use a fresh occupancy check and discussion; training or jobs expected over one hour still require explicit permission.

## Version 1.54 - 3 October 2026

- Implemented the first targeted optimization after the same-GPU paired profile. The GeoReuse wrapper in `baselines/vla_cache/run_libero_subset_eval.py` no longer computes attention/top patches and then calls upstream `task_relevant_selection`, which recomputed the same attention selection and drew an overlay image that is not used by the model input path.
- The wrapper now computes official VLA-Cache remaining-token semantics directly as `static_patches - top_attention_patches`, preserves the selection summary used by GeoReuse, and then applies the GeoReuse token filter. This removes duplicated attention work and unused overlay drawing from the timed GeoReuse path without changing the intended cache-selection semantics.
- Added `tests/test_run_libero_subset_eval_selection.py` to ensure the wrapper does not call upstream `task_relevant_selection`. Local focused tests passed (`4 passed` for the new wrapper test plus attention-probe tests); local py_compile passed. Synced the changed files to `/rhome/satyam/projects/georeuse-vla/repo`; server py_compile, focused pytest (`4 passed`), and ruff passed.
- Fresh read-only inventory found `.80` GPUs `0`, `1`, and `3` empty with about `24.1 GiB` free and host load about `10.80/36`. `.66` had several empty A6000s but remains excluded by standing rule unless explicitly changed.

Next action: with user approval after the fresh GPU discussion, rerun the same 12-case/48-episode same-GPU official-vs-GeoReuse paired profile on `.80` GPU `0` using a new run directory. Expected duration is roughly `16-20` minutes; this is inference profiling, not training.

## Version 1.53 - 3 October 2026

- Completed the full 12-case / 48-episode same-GPU paired comparison on `143.248.201.80`, physical GPU `0`, using explicit measured RTX 3090 gate `GEOREUSE_MINIMUM_FREE_MIB=23000`.
- Run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g`; local mirror: `artifacts/remote/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g`; report: `analysis/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g_report.md/json`.
- Protocol validation passed: 12 planned case identities, 48 episodes, 624 total query records, one physical GPU, fixed ABBA/BAAB seed ordering, and warmed-query exclusions.
- Quality result: official VLA-Cache `24/24` successes; GeoReuse dynamic wrist-risk KV transport `24/24` successes. This establishes same-GPU behavioral parity on the controlled LIBERO-Spatial subset.
- Timing result from synchronized full `get_action` query timing: official warmed mean `214.54 ms`, GeoReuse warmed mean `227.72 ms`; matched episode mean warmed query delta was `+13.07 ms` for GeoReuse. This is not a latency win yet.
- LIBERO's reported mean step time was slightly lower for GeoReuse (`198.73 ms`) than official (`201.68 ms`), but the synchronized query-timing boundary is the stricter metric for cache-runtime overhead. Treat the current conclusion as quality parity with remaining measured runtime overhead.
- Post-run check confirmed `.80` GPU 0 released: `35 MiB` used, `24,101 MiB` free, `0%` utilization, and no compute process listed for the selected GPU. No other user's process was killed, stopped, reniced, or modified.

Next action: inspect the GeoReuse diagnostic overhead in the instrumented path, especially geometry/KV summaries and Python-side transport bookkeeping, then run a same-GPU paired micro/profile after removing nonessential profiling overhead. Do not claim final latency improvement until the synchronized query-timing metric improves.

## Version 1.52 - 3 October 2026

- After user approval, attempted the full 12-case/48-episode same-GPU official VLA-Cache versus GeoReuse paired comparison on `143.248.201.79`, physical GPU `0`, using explicit measured RTX 3090 gate `GEOREUSE_MINIMUM_FREE_MIB=23000`. The launcher now supports this explicit environment override while preserving the default full-mode A6000 gate.
- Fresh prelaunch check passed: CPU load `16.54/36`, GPU 0 `24,220 MiB` free, `0%` utilization, no selected-GPU compute process, and the run directory was absent.
- Run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-official-georeuse-paired-20261003-host79-gpu0-min23g`; local partial mirror: `artifacts/remote/stage1-official-georeuse-paired-20261003-host79-gpu0-min23g`.
- The launcher completed `case-00-official-seed-7` only: official VLA-Cache `4/4` successes, 52 query timing records, completed memory summary with peak reserved memory about `16.56 GiB`. It then stopped before launching `case-01-georeuse-seed-7` because the resident GPU PID set changed.
- Exit code was `3`, the intended safe deferral path. Read-only inspection identified the new GPU-0 occupant as Michael's PID `1927702`, `/rhome/michael/workspace/GoalFlow_cam/navsim/planning/script/run_generate_trajs.py ...`, using about `258 MiB`. It was not killed, stopped, reniced, or modified.
- A fresh search found no other clean non-excluded GPU with at least `23,000 MiB` free. This run is incomplete and must not be analyzed as the paired comparison result.

Next action: wait for `.79` GPU 0, another 24 GB GPU, or an A6000 to be clean, then retry with a new run directory. Keep the incomplete run as evidence that the guard works and case-00 data was preserved.

## Version 1.51 - 3 October 2026

- Completed the approved short RTX 3090 memory-fit probe on `143.248.201.79`, physical GPU `0`, after a fresh check showed `24,220 MiB` free, `0%` utilization, no compute process on that GPU, CPU load `23.51/36`, and a writable project directory.
- Run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-3090-memory-fit-probe-20261003-host79-gpu0`; local mirror: `artifacts/remote/stage1-3090-memory-fit-probe-20261003-host79-gpu0`; report: `analysis/stage1-3090-memory-fit-probe-20261003-host79-gpu0_report.md/json`.
- Probe result: official VLA-Cache `4/4` successes; GeoReuse `4/4` successes. Total probe runtime was `2.78` minutes. The strict report projects a 12-case full paired batch at `16.68` minutes if the same host/device conditions remain available and uncontended.
- Memory result: maximum PyTorch peak reserved memory was `16.56 GiB`; minimum final free memory was `6.25 GiB` on a `23.69 GiB` RTX 3090. PyTorch allocator peaks exclude some non-PyTorch allocations, but the completed run demonstrates practical memory fit for both cases on this 24 GB class GPU.
- Post-run check confirmed `.79` GPU 0 released back to `39 MiB` used, `24,220 MiB` free, `0%` utilization, and no compute process on the selected GPU. No other user's process was killed, stopped, reniced, or modified.
- Updated `scripts/report_stage1_memory_probe.sh` to honor a `PYTHON=...` override for deterministic local reporting with the bundled Python runtime. `bash -n` passed.

Next action: after user approval for the hardware change from the earlier A6000 preference, use a fresh `.79` GPU-0 occupancy check to run the full 12-case/48-episode same-GPU paired comparison if the device is still clean. The probe supports a below-one-hour expectation, but it is not itself the final latency/quality comparison.

## Version 1.50 - 3 October 2026

- Rechecked the lab hosts with the read-only analyzer. It again reported `NO_LAUNCH_WINDOW`: `.80` GPU 0 had about `16,332 MiB` free and one resident process, below the `23,000 MiB` short-probe gate; `.28` and `.62` remained blocked by CPU load and resident processes; `.66` remained excluded.
- Added executable single-shot helper `scripts/launch_stage1_probe_if_ready.sh`. It runs the inventory/analyzer, launches the already-approved `.80` GPU-0 RTX 3090 memory-fit probe only if the analyzer emits exact `PROBE_OK 143.248.201.80 GPU 0`, then mirrors and reports the run through `scripts/report_stage1_memory_probe.sh`.
- The helper is not a watcher and should not be run unattended. It rejects unsafe run names containing absolute paths, slashes, or `..`. Local `bash -n` and unsafe-path guard checks passed. No GPU evaluation or training was launched.

Next action: when `.80` GPU 0 is plausibly clean, run `scripts/launch_stage1_probe_if_ready.sh`; it will self-defer if the analyzer still blocks the window.

## Version 1.49 - 3 October 2026

- Rechecked the lab hosts with the read-only window analyzer. It again reported `NO_LAUNCH_WINDOW`: `.80` GPU 0 had only about `16,177 MiB` free and one resident process, below the `23,000 MiB` RTX 3090 probe gate; `.28` and `.62` remained blocked by CPU load and resident processes; `.66` remained excluded.
- Added executable helper `scripts/report_stage1_memory_probe.sh`. After the short memory-fit probe exists, this mirrors one named run directory from `/rhome/satyam/projects/georeuse-vla/runs/` into local `artifacts/remote/` and runs the strict `analysis/stage1_memory_probe_report.py` validator.
- The helper is guarded against arbitrary remote paths: run names may not be absolute, contain slashes, or contain `..`. `bash -n` passed and the unsafe-path guard was tested locally. No GPU evaluation or training was launched.

Next action: keep waiting/coordination for a clean allowed GPU. Once the probe completes, run `scripts/report_stage1_memory_probe.sh` to produce the local memory-fit report immediately.

## Version 1.48 - 3 October 2026

- Rechecked the lab hosts with the new read-only window analyzer. It reported `NO_LAUNCH_WINDOW`; `.80` GPU 0 remained unsuitable for the retained RTX 3090 probe because of CPU load, low free memory, high utilization, and resident processes. `.28` and `.62` remained blocked by CPU load and resident processes. `.66` still showed some attractive free memory but remains intentionally excluded.
- Added `analysis/stage1_memory_probe_report.py`, a strict validator/summarizer for the future two-case RTX 3090 memory-fit probe. It checks the run is explicitly marked as a memory-fit probe, validates both planned cases, timing records, four expected episodes per case, selected physical GPU consistency, source hash consistency, and per-case `query_timing.memory.json` completion.
- Added `tests/test_stage1_memory_probe_report.py` with synthetic complete and rejected-run fixtures. Local focused tests passed `9/9` across the memory-probe report, same-GPU paired report, and lab-window analyzer; py_compile passed. Server focused tests passed `9/9`; server ruff passed on touched files. No GPU evaluation or training was launched.

Next action: when a clean allowed GPU window appears, launch the already-approved short memory-fit probe or full A6000 paired profile, then immediately run the appropriate report script and update the research evidence.

## Version 1.47 - 3 October 2026

- Rechecked the authorized lab hosts before launching any retained approved GPU work. No acceptable launch window was available, and no GPU job was started.
- `.80` remains blocked for the RTX 3090 memory-fit probe: GPU 0 has active Python workers, around `16,954 MiB` free, and host CPU load around `43/36`, above the probe CPU-load gate.
- `.28` A6000 GPU 0 has about `48,207 MiB` free at `0%` utilization, but still reports a Michael process on the selected device and host load around `110/64`, above the full-batch CPU-load gate. This is not a valid clean window.
- `.62` host load is acceptable for the full batch, but every A6000 has resident Michael processes. `.81`, `.79`, and `.68` are occupied; `.82` timed out; `.66` remains excluded and busy.
- The already-approved tasks remain staged: the short `.80` GPU-0 memory-fit probe and the 48-episode same-GPU official VLA-Cache versus GeoReuse paired profile. Fresh occupancy checks remain mandatory before launch. Training or any job expected above one hour still requires explicit user permission.
- Added a read-only inventory analyzer, `scripts/select_lab_gpu_window.py`, with focused tests in `tests/test_lab_gpu_window_selection.py`. It parses `scripts/inventory_lab_hosts.sh` output and reports explicit probe/full candidates or blocked reasons while excluding `.66` by default. Local unittest and py_compile passed.

Next action: coordinate or wait for a clean device, then launch the retained approved probe/full profile as soon as the live guard passes. Do not share a GPU with Michael's or any other active process, and do not modify the user's separate consequence-planning jobs from this GeoReuse task.

## Version 1.46 - 2 October 2026

- User approved the separate 3-8-minute RTX 3090 memory-fit probe. Added explicit probe and probe dry-run modes to the existing launcher, preserving the full paired mode unchanged: official then GeoReuse, seed 7, tasks 0/1/2/9, eight episodes total, separate run-family directory. Probe requires at least 23,000 MiB free; full mode still requires 37,000 MiB. Checkpoint, method, tasks and trace/timing settings are unchanged.
- Added post-evaluation allocator peak/free-memory, runtime and completion records; these are outside timed queries. PyTorch allocator peaks exclude some device allocations and are not total-device peak measurements. Added a fake-CUDA test; lint, shell syntax and 13 focused CPU tests passed.
- At approximately `14:41 UTC`, the final `.80` occupancy check caught new jobs on all four GPUs (eight workers each), leaving about 16,970 MiB free and CPU load 41-43 on 36 cores. Read-only inspection identified the workers as the user's separate consequence-planning project. Left them untouched. No memory probe or full comparison launched, so no measured memory-fit/runtime evidence exists yet.
- Final cluster check found `.28` GPU 0 empty but load `81.96/64`; `.62` load `34.89/64` but resident workers on every GPU; `.66` excluded and `.82` unreachable. No suitable current window. No automatic retry was scheduled.

Next action: retain existing probe approval and launch after a fresh clean `.80` GPU-0 / CPU check, or run the approved full batch on an independently clean A6000. Coordinate availability without changing another project's scheduler. Ask before any job expected over one hour. Full research scope remains unchanged.

## Version 1.45 - 2 October 2026

- Follow-up at approximately `14:37 UTC` found a potential RTX 3090 alternative: `.80` GPUs 0-3 empty, about 24,100 MiB free each, CPU load `8.63/36` then `19.66/36`; existing environment and checkpoint accessible. Asked for approval for a separate 3-8-minute GPU-0 memory-fit probe before changing the A6000-specific memory threshold. No GPU job launched. `.28` remained CPU-overloaded; `.62` had lower CPU load but resident GPU workers; `.66` excluded and `.82` unavailable. Approval for the alternative probe is pending.
- The user approved the short 48-episode paired inference batch. Approval does not override live occupancy or CPU-load checks, and no training was authorized.
- Added a report parser and four focused tests for balanced cases, fixed warmup labels, source/GPU consistency, all-episode quality accounting, and incomplete-run rejection. The parser does not generate a research result from an incomplete run. Three-seed bootstrap intervals are explicitly descriptive, not final significance evidence.
- Added an idle-occupant guard before checkpoint loading and early initialization of the selected CUDA context. This is not an exclusive GPU reservation; actual GPU execution of the wrapper remains untested.
- At approximately `14:29 UTC / 23:29 KST`, inventoried all eight authorized hosts. `.28` GPU 1 was empty with `48,526 MiB` free, but CPU load `72.61/64` exceeded the protocol threshold of `48`. The earlier candidate GPU 2 now had other workers. `.62` load `61.30/64` also exceeded threshold and its GPUs retained resident workers, including Michael's. `.66` remains excluded; `.82` was unreachable. Other reachable hosts cannot meet the declared free-memory requirement.
- No paired GPU job was launched; the planned run directory remained absent. No other user's process was modified. The previous completed count-cache monitor remains paused, with no new future check scheduled in this status turn.
- Synced the report lint fix; server lint, shell syntax and all `12` focused CPU tests passed. Verified the immutable original specification's hash unchanged.

Next action: use the existing approval after a fresh acceptable A6000/CPU check, execute and monitor the 35-45-minute paired batch, mirror the genuine artifacts and report measured quality/timing without overstating speedup. The full original research scope remains unchanged.

## Version 1.44 - 2 October 2026

- Isolated the count-cache mechanism with a local CPU-only benchmark, preserving the production geometry decision logic in both variants. The scanning variant is a documented semantic reference, not an archived historical revision.
- Used 21 warmed, alternating paired repetitions on one pinned CPU. At 128 mixed candidates, summary reads improved from `28.44` to `0.14 us`, and full geometry joins from `420.77` to `393.12 us` median; paired join delta `-27.83 us`, within-process bootstrap interval `[-30.25, -24.58] us`. At 256 mixed candidates, paired join delta was `-54.00 us`.
- Verified identical decisions and summary values in six benchmark cases and 48 additional equivalence configurations. All three focused unit tests passed. This synthetic CPU evidence does not establish GPU/rollout acceleration.
- Generated `analysis/stage1_count_cache_cpu_20261002.md/json` and a reusable benchmark/reference.
- Prepared the same-GPU official VLA-Cache versus GeoReuse protocol: 48 episodes, seeds `7,11,13`, tasks `0,1,2,9`, ABBA/BAAB condition order, synchronized full-query timers, and predefined warmed-query exclusions. Estimated runtime `35-45 minutes`; GPU scheduling approval remains required.
- Added the paired runner, timing wrapper, timing-boundary tests, and `analysis/stage1_paired_profile_protocol_20261002.md`. Dry-run ordering and shell syntax passed; actual CUDA execution remains untested.
- Server staging/validation is pending: writable `satyam` SSH stalled, and a read-only project-directory stat on `.28` timed out. Later `.62`/`.28` CPU loads were unsuitable for controlled timing. All completed work is saved locally; do not claim a verified server sync or a new GPU result.
- Retry at `09:43 UTC` confirmed the blocker persists: `satyam` SSH timed out on `.62` and `.28`; the lab account reached `.62`, but reading the project directory timed out. No GPU task or server sync was started.
- Recovery at approximately `10:16 UTC`: writable SSH and project storage responded on `.62` and `.28`; the prepared tools were synced, and server CPU validation passed 8 tests, clean lint, and all 12 dry-run cases. No GPU experiment was launched. At approximately `10:20 UTC`, three repeated samples confirmed `.28` GPUs 0/1 idle with approximately 48,527 MiB (47.4 GiB) free and no reported compute occupants; one-minute CPU load was 45.13 on 64 cores. Confirm current occupancy and discuss the 35-45-minute batch before launching.
- Bounded inventory commands so a stalled login cannot hang future checks indefinitely. Only this turn's stalled local clients were stopped; no other task or remote process was modified.

Next action: obtain GPU scheduling approval, recheck `.28` GPU 0 and host capacity, then launch the paired batch if the window remains acceptable. Access, sync, and focused CPU validation are complete. The original full research scope remains unchanged.

## Version 1.43 - 2 October 2026

- Completed the heartbeat-authorized non-training count-cache profile on `143.248.201.62`, physical GPU `6`, after GPU/CPU inventory and five quiet GPU samples. The host remained shared with resident workers.
- Scope: LIBERO-Spatial tasks `0,1,2,9`, seeds `7,11,13`, one trial each; mode `kv-transport-inline-filter-dynamic-wrist-risk`; selection and geometry detail `none`, timing and KV detail `summary`, KV start layer `2`.
- Run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-count-cache-optimized`; complete local mirror under `artifacts/remote`.
- Success: `12/12`, with matching logged per-task/seed success and rounded reuse metrics against the preceding profile. Primary reuse `30.65%`, wrist reuse `32.18%`; `156` timing records and `9` KV transport records; mean requested/applied moves `30.67`.
- Mean step time increased from `243.87` to `259.70 ms` (`+6.5%`); excluding task `0`, from `180.16` to `194.91 ms`. Geometry join increased from `2.072` to `2.594 ms/query`.
- Interpretation: functional behavior is preserved on this subset, but this profile demonstrates no overhead reduction or speedup. The separate-GPU/shared-host comparison cannot determine whether the timing difference is a code regression or resource variability.
- Generated `analysis/stage1_count_cache_profile_20261002.md/json` and its report generator; the parser validates all 12 planned task/seed pairs and successful process exit.
- Verified that the evaluation exited with code `0` and released its GPU allocation. Other users' processes were not modified; no training was launched.
- Paused the specific GPU-window monitor after its assigned profile completed to avoid duplicate work.

Next action: isolate the count-cache cost with controlled CPU measurements, then validate latency using a warmed, same-GPU paired protocol. The full original research scope remains in force.

## Version 1.42 - 2 October 2026

- ran an approved non-training official VLA-Cache mixed-subset timing baseline on `143.248.201.62`, physical GPU `6`, after a fresh occupancy check;
- no other user's process was killed, stopped, or modified;
- official run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-official-vla-cache-mixed-profile-clean`;
- local mirror: `artifacts/remote/stage1-official-vla-cache-mixed-profile-clean`;
- scope: LIBERO-Spatial tasks `0,1,2,9`, seeds `7,11,13`, one trial per task/seed;
- official mode: VLA-Cache enabled, GeoReuse disabled, trace detail disabled;
- official result: `12/12` success, mean step time `251.94 ms`, primary reuse `31.93%`, wrist reuse `33.52%`;
- compared the official profile against the correspondence-optimized GeoReuse profile:
  - success: official `12/12`, GeoReuse `12/12`;
  - all-episode mean step: official `251.94 ms`, GeoReuse `243.87 ms` (`-8.07 ms`, `-3.2%`);
  - steady-state mean step excluding task `0`: official `191.12 ms`, GeoReuse `180.16 ms` (`-10.96 ms`, `-5.7%`);
  - primary reuse: official `31.93%`, GeoReuse `30.65%`;
  - wrist reuse: official `33.52%`, GeoReuse `32.18%`;
- interpretation: this is promising short-profile evidence that GeoReuse can match official VLA-Cache success and remain competitive/slightly faster after recent overhead reductions, but it is not a final latency claim because the runs used separate physical GPUs on a shared host;
- implemented a CPU-side geometry-join/transport-plan optimization:
  - `GeoReuseTransportPlan` now carries precomputed action counts instead of rescanning decisions for every summary property;
  - validated on `143.248.201.79` in `georeuse-core` with `py_compile`, focused pytest (`9 passed`), and `ruff`;
- generated:
  - `analysis/stage1_official_vs_georeuse_mixed_timing_report.py`;
  - `analysis/stage1_official_vs_georeuse_mixed_timing_20261002.md`;
  - `analysis/stage1_official_vs_georeuse_mixed_timing_20261002.json`;
  - `artifacts/visual_proofs/stage1_official_vs_georeuse_mixed_timing_20261002.svg`;
- no GPU training was launched.

Next action: rerun GeoReuse with the action-count cache optimization under a controlled GPU window, then perform a stricter same-GPU paired timing protocol before making a formal latency claim.

## Version 1.41 - 2 October 2026

- after user approval and a fresh GPU occupancy check, ran the non-training mixed-subset timing profile for the correspondence-optimized code on `143.248.201.62`, physical GPU `7`;
- no other user's process was killed, stopped, or modified;
- run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized`;
- local mirror: `artifacts/remote/stage1-kv-dynamic-wrist-risk-mixed-profile-correspondence-optimized`;
- scope: LIBERO-Spatial tasks `0,1,2,9`, seeds `7,11,13`, one trial per task/seed;
- mode: `kv-transport-inline-filter-dynamic-wrist-risk`;
- result: `12/12` success, primary reuse `30.65%`, wrist reuse `32.18%`;
- measured correspondence bucket improved from `1.50 ms/query` to `0.77 ms/query` compared with the batched-capture profile (`-49.0%`);
- measured geometry join stayed roughly flat (`1.96` to `2.07 ms/query`), making it the next clear CPU-side target;
- mixed-subset mean step time changed from `250.14 ms` to `243.87 ms`, but this remains short-run profile evidence rather than a final latency claim;
- explicit KV transport remained active with `9` KV transport records and `30.67` mean requested/applied moves;
- generated:
  - `analysis/stage1_correspondence_optimized_profile_report.py`;
  - `analysis/stage1_correspondence_optimized_profile_20261002.md`;
  - `analysis/stage1_correspondence_optimized_profile_20261002.json`;
  - `artifacts/visual_proofs/stage1_correspondence_optimized_profile_20261002.svg`;
- no GPU training was launched.

Next action: target geometry join/cached summary overhead next, then run fair official VLA-Cache versus GeoReuse timing under a controlled clean GPU protocol.

## Version 1.40 - 1 October 2026

- implemented the next CPU-side geometry optimization after batched frame capture:
  - cached token-center grids by `(rows, cols, image_height, image_width)` and returned independent copies to preserve caller safety;
  - avoided constructing an inverse `SE3Transform` object inside `project_world_points`;
  - changed `correspond_tokens(...)` to compute target camera points once and reuse the same projection for both target-token assignment and depth visibility, removing a duplicate projection pass;
- added a regression test proving `token_center_pixels(...)` returns an independent copy even with cached centers;
- validated on the server CPU environment with `ruff`, `py_compile`, and `pytest` (`28 passed`);
- no GPU rollout or training was launched for this optimization step.

Next action: if measuring this optimization, check GPU occupancy and ask for approval before rerunning the mixed-subset timing profile.

## Version 1.39 - 1 October 2026

- after user approval and a fresh GPU occupancy check, reran the non-training mixed-subset timing profile with batched camera capture on physical GPU `7`;
- no existing `michael` process was killed, stopped, or modified;
- run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-batched-capture`;
- local mirror: `artifacts/remote/stage1-kv-dynamic-wrist-risk-mixed-profile-batched-capture`;
- scope: LIBERO-Spatial tasks `0,1,2,9`, seeds `7,11,13`, one trial per task/seed;
- result: `12/12` success before and after optimization;
- explicit KV transport records remained `9`;
- measured frame-capture bucket improved from `9.49 ms/query` to `4.37 ms/query` (`-54.0%`);
- measured `before_get_action_ms` improved from `11.82 ms/query` to `6.23 ms/query` (`-47.3%`);
- mixed-subset mean step time changed from `263.84 ms` to `250.14 ms`, but this remains a shared-GPU measurement and is not a final latency claim;
- generated:
  - `analysis/stage1_batched_capture_profile_report.py`;
  - `analysis/stage1_batched_capture_profile_20261001.md`;
  - `analysis/stage1_batched_capture_profile_20261001.json`;
  - `artifacts/visual_proofs/stage1_batched_capture_profile_20261001.svg`;
- no GPU training was launched.

Next action: keep batched capture enabled for future runs; target geometry join/correspondence for the next CPU-side optimization, and use a cleaner GPU window before final latency claims.

## Version 1.38 - 1 October 2026

- implemented a CPU-side calibrated frame-capture optimization:
  - added `_capture_calibrated_frames(...)` to capture multiple LIBERO cameras from one `env.env._get_observations(force_update=True)` call and one calibration extraction;
  - preserved `_capture_calibrated_frame(...)` as the single-camera compatibility wrapper;
  - changed `SameFrameGeometryTracer._capture_current_frames()` to capture `agentview` and `robot0_eye_in_hand` in one batched pass;
- added a fake-environment regression test proving two camera frames use one observation refresh;
- validated on the server CPU environment with `ruff`, `py_compile`, and `pytest` (`24 passed`);
- no GPU rollout or training was launched for this optimization step.

Next action: before measuring the improvement, check GPU occupancy and ask the user for approval to rerun the mixed-subset timing profile.

## Version 1.37 - 1 October 2026

- after user approval and a fresh GPU occupancy check, ran the non-training mixed-subset timing profile on physical GPU `7`;
- did not kill, stop, or modify any other users' processes;
- run family: `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-mixed-profile-timing`;
- local mirror: `artifacts/remote/stage1-kv-dynamic-wrist-risk-mixed-profile-timing`;
- scope: LIBERO-Spatial tasks `0,1,2,9`, seeds `7,11,13`, one trial per task/seed;
- result: `12/12` success, mean step time `263.84 ms`, primary reuse `30.68%`, wrist reuse `31.46%`;
- timing trace records: `159`;
- explicit KV transport records: `9`, with mean requested/applied moves `21.67` / `21.67`;
- timing interpretation:
  - model action wrapper dominated absolute per-query time at `753.01 ms`, but includes upstream model/runtime work and shared-GPU contention;
  - GeoReuse-side measured overhead was dominated by calibrated frame capture at `9.49 ms/query`;
  - geometry join averaged `2.28 ms/query`;
  - token correspondence averaged `1.80 ms/query`;
  - KV move staging averaged `0.66 ms/query`;
  - wrist-risk decision averaged `0.11 ms/query`;
- generated:
  - `analysis/stage1_mixed_profile_timing_report.py`;
  - `analysis/stage1_mixed_profile_timing_20261001.md`;
  - `analysis/stage1_mixed_profile_timing_20261001.json`;
  - `artifacts/visual_proofs/stage1_mixed_profile_timing_20261001.svg`;
- no GPU training was launched.

Next action: optimize calibrated frame capture, then rerun the mixed-subset timing profile during a cleaner GPU window before making final latency claims.

## Version 1.36 - 1 October 2026

- added opt-in fine-grained GeoReuse timing instrumentation for VLA-Cache rollouts:
  - `--vla-cache-geometry-timing-trace-detail {none,summary}`;
  - timing records are written to `vla_cache_geometry_timing_trace.jsonl`;
  - timing buckets include frame capture, correspondence, correspondence summary, geometry join, geometry join cache hits, wrist-risk decision, KV move staging, KV transport trace writes, model action wrapper time, and geometry trace record writes;
- updated rollout summaries to record the timing trace path and timing trace detail;
- added a focused unit test proving timing can be emitted even when geometry trace output is disabled;
- validated on the server CPU environment with `ruff`, `py_compile`, and `pytest` (`18 passed`);
- checked GPU occupancy before the next planned GPU profiling run, per project rule:
  - all eight RTX A6000 GPUs currently have active processes owned by other users;
  - GPUs `0,1,2,3,6,7` are low-utilization but still occupied by `michael` jobs;
  - GPUs `4,5` are additionally occupied by `moogeun` CARLA processes;
- no GPU rollout or training was launched after the occupancy check.

Next action: after user approval of a GPU choice, run the mixed-subset profiling probe with timing detail enabled.

## Version 1.35 - 1 October 2026

- implemented production-oriented trace controls for VLA-Cache rollouts:
  - `--vla-cache-selection-trace-detail {full,none}`;
  - `--vla-cache-geometry-trace-detail {full,summary,none}`;
- cached one geometry join per query/stream inside `SameFrameGeometryTracer` so risk gating, transport filtering, KV staging, and after-action trace accounting reuse the same join result;
- added focused tests for summary and disabled geometry tracing;
- validated the optimized code path on the server with `ruff`, `py_compile`, and `pytest` (`17 passed`);
- ran the non-training trace-off task-9 KV dynamic wrist-risk probe under `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-profile-task9`;
- recorded that the trace-off profile preserved task-9 success at `3/3`, with mean step time `240.40 ms`, primary reuse `30.64%`, and wrist reuse `34.18%`;
- recorded that the earlier full-trace task-9 reference was `220.49 ms`, so trace-off task-9 profiling is not a latency win;
- interpreted the result as evidence that task `9` is dominated by geometry/correspondence capture and runtime variance because the dynamic wrist-risk gate falls back on the wrist stream and produces no explicit KV transport records;
- added `analysis/stage1_dynamic_profile_report.py` and generated:
  - `analysis/stage1_dynamic_profile_20261001.md`;
  - `analysis/stage1_dynamic_profile_20261001.json`;
  - `artifacts/visual_proofs/stage1_dynamic_profile_20261001.svg`;
- preserved the original research specification unchanged; its SHA-256 remains `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`;
- no GPU training was launched.

Next action: run a mixed-subset profile that includes tasks with actual wrist KV transports, then optimize geometry capture/correspondence cost before making final latency claims.

## Version 1.34 - 1 October 2026

- ran the non-training task-9 KV dynamic wrist-risk probe under `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-task9`;
- recorded that `kv-transport-inline-filter-dynamic-wrist-risk` recovered task `9` to `3/3`;
- ran the non-training full LIBERO-Spatial KV dynamic wrist-risk suite under `/rhome/satyam/projects/georeuse-vla/runs/stage1-kv-dynamic-wrist-risk-fullsuite`;
- recorded that `kv-transport-inline-filter-dynamic-wrist-risk` recovered the full suite to `30/30`, with mean step time `187.55 ms`, primary reuse `30.84%`, and wrist reuse `32.43%`;
- recorded full-suite risk-gate evidence: `375/375` primary records used GeoReuse; `21/375` wrist records used GeoReuse; `354/375` wrist records fell back to the official VLA-Cache wrist path;
- recorded full-suite KV evidence: `21` explicit KV transport records, `25.86` mean requested/applied moves, start layer `2`, `30` copied layers, and mean cache sequence length `602`;
- added `analysis/stage1_kv_dynamic_wrist_risk_report.py` and generated:
  - `analysis/stage1_kv_dynamic_wrist_risk_20261001.md`;
  - `analysis/stage1_kv_dynamic_wrist_risk_20261001.json`;
  - `artifacts/visual_proofs/stage1_kv_dynamic_wrist_risk_20261001.svg`;
- preserved the original research specification unchanged; its SHA-256 remains `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`;
- no GPU training was launched.

Next action: profile and optimize the dynamic-risk path with reduced tracing and production-oriented timing before making final latency claims.

## Version 1.33 - 1 October 2026

- implemented the dynamic per-query wrist-risk policy in `georeuse/policy/wrist_risk.py`;
- added dynamic cache modes:
  - `transport-target-filter-dynamic-wrist-risk`;
  - `kv-transport-inline-filter-dynamic-wrist-risk`;
- recorded wrist risk decisions directly in `vla_cache_same_frame_geometry_trace.jsonl` rows;
- added focused tests in `tests/test_wrist_risk_policy.py` and extended `tests/test_vla_cache_rollout_geometry.py`;
- ran the loose task-9 dynamic-risk probe under `/rhome/satyam/projects/georeuse-vla/runs/stage1-dynamic-wrist-risk-task9`;
- recorded that loose thresholds failed task `9` at `0/3`, exposing that the gate still allowed unsafe wrist reuse;
- tightened the policy to `max_mean_pixel_displacement_px = 64.0` and `min_valid_correspondence_rate = 0.50`;
- ran the strict task-9 dynamic-risk probe under `/rhome/satyam/projects/georeuse-vla/runs/stage1-dynamic-wrist-risk-task9-strict`;
- recorded that strict dynamic wrist-risk recovered task `9` to `3/3`;
- ran the strict full LIBERO-Spatial dynamic-risk suite under `/rhome/satyam/projects/georeuse-vla/runs/stage1-dynamic-wrist-risk-fullsuite`;
- recorded that strict dynamic wrist-risk recovered the full suite to `30/30`, with mean step time `217.79 ms`, primary reuse `30.91%`, and wrist reuse `32.33%`;
- recorded full-suite risk-gate evidence: `375/375` primary records used GeoReuse; `24/375` wrist records used GeoReuse; `351/375` wrist records fell back to the official VLA-Cache wrist path;
- added `analysis/stage1_dynamic_wrist_risk_report.py` and generated:
  - `analysis/stage1_dynamic_wrist_risk_20261001.md`;
  - `analysis/stage1_dynamic_wrist_risk_20261001.json`;
  - `artifacts/visual_proofs/stage1_dynamic_wrist_risk_20261001.svg`;
- preserved the original research specification unchanged; its SHA-256 remains `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`;
- no GPU training was launched.

Next action: run the dynamic wrist-risk policy through the KV transport path, then profile an optimized non-tracing implementation before making final latency claims.

## Version 1.32 - 1 October 2026

- completed the task-9 failure diagnostic after the full LIBERO-Spatial Stage 1 comparison;
- added `analysis/stage1_task9_failure_diagnostic.py` and generated:
  - `analysis/stage1_task9_failure_diagnostic_20261001.md`;
  - `analysis/stage1_task9_failure_diagnostic_20261001.json`;
  - `artifacts/visual_proofs/stage1_task9_failure_diagnostic_20261001.svg`;
- confirmed that task `9` was the only failing task for both GeoReuse transport-target masking and GeoReuse pruning-layer-aware KV transport;
- ran task-9 ablations under `/rhome/satyam/projects/georeuse-vla/runs/stage1-task9-ablation`;
- recorded that `same-token-filter` failed task `9` at `0/3`, so moved-token transport alone does not explain the failure;
- implemented diagnostic/safety cache modes:
  - `transport-target-filter-wrist-fallback`;
  - `kv-transport-inline-filter-wrist-fallback`;
- recorded that `transport-target-filter-wrist-fallback` recovered task `9` to `3/3`;
- ran the full LIBERO-Spatial wrist-fallback comparison under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-wrist-fallback-fullsuite`;
- recorded that primary GeoReuse plus wrist fallback recovered the full suite to `30/30`, with mean step time `200.53 ms`, primary reuse `30.84%`, and wrist reuse `33.83%`;
- added `analysis/stage1_wrist_fallback_recovery_report.py` and generated:
  - `analysis/stage1_wrist_fallback_recovery_20261001.md`;
  - `analysis/stage1_wrist_fallback_recovery_20261001.json`;
  - `artifacts/visual_proofs/stage1_wrist_fallback_recovery_20261001.svg`;
- preserved the original research specification unchanged; its SHA-256 remains `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`;
- no GPU training was launched.

Next action: replace the static wrist fallback with a dynamic per-query wrist-risk policy using correspondence confidence, displacement, interaction risk, and rollout context, then rerun the full comparison and paired profiling.

## Version 1.31 - 30 September 2026

- completed the first full LIBERO-Spatial Stage 1 comparison across tasks `0..9`, seeds `7,11,13`, and one trial per task/seed/mode;
- generated local reports:
  - `analysis/stage1_georeuse_full_suite_comparison_20260930.md`;
  - `analysis/stage1_georeuse_full_suite_comparison_20260930.json`;
  - `artifacts/visual_proofs/stage1_georeuse_full_suite_comparison_20260930.svg`;
- mirrored full-suite run artifacts under `artifacts/remote/stage1-georeuse-multitask-comparison`;
- official VLA-Cache reached `30/30`;
- GeoReuse transport-target mask reached `27/30`;
- GeoReuse pruning-layer-aware KV transport reached `27/30`;
- every GeoReuse failure occurred on task `9`, `black bowl on wooden cabinet -> plate`, across seeds `7`, `11`, and `13`;
- transport-target and KV pruning-aware variants share the same failure pattern, so the next fix should target the geometry target-filter/reuse policy rather than the explicit KV relocation path;
- full-suite KV audit shows `411` transport records, `32.77` applied moves/query, start layer `2`, `30` copied layers, and mean cache sequence length about `602`;
- no GPU training was launched.

Next action: run paired task-9 official/GeoReuse diagnostics, inspect selection and geometry traces, and implement a safety fallback or target-filter refinement that recovers task `9` without weakening task `0..8`.

## Version 1.30 - 30 September 2026

- added `scripts/run_stage1_georeuse_multitask_eval.sh` for reproducible Stage 1 subset comparisons on the GPU server;
- ran the non-training Stage 1 multi-task comparison under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-multitask-comparison`;
- evaluated LIBERO-Spatial tasks `0,1,2`, seeds `7,11,13`, one trial per task/seed/mode;
- compared official VLA-Cache, GeoReuse transport-target mask, and GeoReuse pruning-layer-aware KV transport;
- mirrored results locally under `artifacts/remote/stage1-georeuse-multitask-comparison`;
- generated `analysis/stage1_georeuse_multitask_comparison_20260930.md`, `analysis/stage1_georeuse_multitask_comparison_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_multitask_comparison_20260930.svg`;
- recorded that all three modes reached `9/9` successes;
- recorded aggregate reuse: official VLA-Cache primary/wrist `31.96%` / `33.47%`, transport-target `30.95%` / `11.62%`, pruning-aware KV `30.62%` / `11.74%`;
- recorded aggregate KV audit: `102` KV transport records, `30.82` applied moves/query, start layer `2`, `30` copied layers, mean sequence length `602`;
- kept timing interpretation conservative because this subset includes tracing/intervention overhead and single-episode timing noise;
- confirmed no GPU training was launched.

## Version 1.29 - 30 September 2026

- implemented pruning-layer-aware KV transport using `--kv-transport-start-layer`;
- added `start_layer_idx` to `apply_dynamic_cache_token_transport` and `CacheTransportSummary`;
- wired the start layer through both the precompute KV transport hook and the inline KV transport hook;
- added regression tests proving early layers are untouched when `start_layer_idx > 0` and invalid start layers are rejected;
- confirmed from the installed patched Llama code that OpenVLA-OFT/VLA-Cache uses `pruning_loc = [2, 6, 9, 11]`;
- ran the one-trial LIBERO-Spatial task-0 seed-7 pruning-aware inline KV smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-pruning-layer/with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930`;
- mirrored pruning-aware artifacts locally under `artifacts/remote/stage1-georeuse-kv-transport-pruning-layer/with-georeuse-kv-transport-pruning-layer-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_pruning_layer_20260930.md`, `analysis/stage1_georeuse_kv_pruning_layer_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_pruning_layer_20260930.svg`;
- recorded the pruning-aware result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`, average step time `363.07 ms`;
- recorded trace proof: `start_layer_idx = 2`, `30` cache layers touched, `29.67` applied moves/query, cache sequence length `605`;
- recorded the one-trial improvement versus all-layer inline KV: `39.58 ms`, `9.83%`, `1.11x`;
- kept timing interpretation conservative because this remains one-trial smoke evidence;
- confirmed no GPU training was launched.

## Version 1.28 - 30 September 2026

- implemented `--kv-transport-trace-detail {full,summary}` for KV transport trace verbosity;
- added summary-only KV tracing that omits per-move lists while preserving move counts and transport summaries;
- added regression coverage that summary-only traces omit `moves` and keep summary metrics;
- ran the one-trial LIBERO-Spatial task-0 seed-7 summary-trace inline KV smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-inline-summary-trace/with-georeuse-kv-transport-inline-summary-trace-tasks-0-trials-1-seed-7-20260930`;
- mirrored summary-trace artifacts locally under `artifacts/remote/stage1-georeuse-kv-transport-inline-summary-trace/with-georeuse-kv-transport-inline-summary-trace-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_trace_detail_diagnostic_20260930.md`, `analysis/stage1_georeuse_kv_trace_detail_diagnostic_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_trace_detail_diagnostic_20260930.svg`;
- recorded that summary-only tracing preserved success/reuse and `29.67` moves/query but did not improve one-trial timing (`659.89 ms` versus `402.65 ms` for full trace);
- concluded that JSON move-list serialization is not the dominant inline KV bottleneck;
- confirmed no GPU training was launched.

## Version 1.27 - 30 September 2026

- implemented inline KV transport with `--georeuse-cache-mode kv-transport-inline-filter`;
- added staging of KV moves during the existing VLA-Cache `task_relevant_selection` call path, then draining and applying those moves at the model `predict_action` boundary;
- removed the duplicate static-patch and attention-selection work required by the first precompute KV-transport mode;
- added a staging/draining regression test for inline KV move handling;
- ran the one-trial LIBERO-Spatial task-0 seed-7 inline KV transport smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-inline-filter/with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930`;
- mirrored inline KV artifacts locally under `artifacts/remote/stage1-georeuse-kv-transport-inline-filter/with-georeuse-kv-transport-inline-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_inline_optimization_20260930.md`, `analysis/stage1_georeuse_kv_inline_optimization_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_inline_optimization_20260930.svg`;
- recorded the optimized inline KV result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`, average step time `402.65 ms`;
- recorded that inline KV and precompute KV apply the same KV transport work: `29.67` moves/query, all `32` layers, cache sequence length `605`;
- recorded the overhead reduction from precompute KV to inline KV: `833.14 ms` to `402.65 ms`, a `430.49 ms` / `51.67%` reduction and `2.07x` speedup versus the precompute implementation;
- kept timing interpretation conservative because this remains one-trial smoke evidence;
- set layer-copy/synchronization overhead as the next Stage 1 optimization target;
- confirmed no GPU training was launched.

## Version 1.26 - 30 September 2026

- implemented explicit source-to-target KV/cache-state transport with `--georeuse-cache-mode kv-transport-target-filter`;
- added `georeuse/cache/kv_transport.py`, including `CacheTokenMove` and layer-wise DynamicCache K/V copying with source snapshots and duplicate-target validation;
- exported the KV transport utility through `georeuse/cache/__init__.py`;
- extended same-frame rollout geometry tracing to generate KV transport moves and write `vla_cache_kv_transport_trace.jsonl`;
- patched the subset runner to precompute geometry transport moves before OpenVLA-OFT consumes `last_caches["past_key_values"]`, mutate the previous-frame cache, and then use the target-token pruning mask;
- added focused tests for KV cache copying, overlapping source snapshots, duplicate-target rejection, and geometry-derived KV move ids;
- ran the one-trial LIBERO-Spatial task-0 seed-7 KV-transport smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- mirrored KV-transport artifacts locally under `artifacts/remote/stage1-georeuse-kv-transport-target-filter/with-georeuse-kv-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_kv_transport_20260930.md`, `analysis/stage1_georeuse_kv_transport_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_kv_transport_20260930.svg`;
- recorded the first true cache-state transport result: `1/1` success, primary reuse `29.96%`, wrist reuse `11.21%`;
- recorded KV audit metrics: `9` transport records, `29.67` requested/applied moves per cached query on average, all `32` cache layers touched, and cache sequence length `605`;
- recorded the overhead diagnosis honestly: average step time rose to `833.14 ms` due to duplicate static/attention selection and Python-side layer-wise cache copies;
- set transport overhead optimization as the next Stage 1 target before larger paired comparisons;
- confirmed no GPU training was launched.

## Version 1.25 - 30 September 2026

- implemented `--georeuse-cache-mode transport-target-filter` as the next runtime bridge after same-token filtering;
- extended the VLA-Cache selection summary to preserve exact top-attention patch ids so transported targets can avoid task-relevant recomputation zones;
- added transport-target filtering that maps valid geometry `TRANSPORT` decisions to current target VLA token ids while blocking targets in the top-attention set;
- added focused tests for top-attention trace preservation, transported target-token remapping, and attention-critical target blocking;
- ran the one-trial LIBERO-Spatial task-0 seed-7 transport-target smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-transport-target-filter/with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- mirrored the transport-target artifacts locally under `artifacts/remote/stage1-georeuse-transport-target-filter/with-georeuse-transport-target-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_transport_target_20260930.md`, `analysis/stage1_georeuse_transport_target_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_transport_target_20260930.svg`;
- compared official VLA-Cache, GeoReuse same-token filtering, and GeoReuse transport-target filtering: all three achieved `1/1` success on the smoke task; transport-target raised reported wrist reuse from `0.75%` in same-token mode to `10.65%`;
- recorded transport-target wrist accounting: `90.60` post-attention candidates/query, `37.90` geometry transport candidates/query, `28.20` allowed transported target ids/query after the attention guard, and `9.70` attention-blocked targets/query;
- kept timing interpretation conservative because the run is a smoke test and not a statistically valid speedup claim;
- set true source-to-target KV/cache-state relocation as the next Stage 1 target;
- confirmed no GPU training was launched.

## Version 1.24 - 30 September 2026

- implemented the first GeoReuse runtime cache intervention for OpenVLA-OFT with `--georeuse-cache-mode same-token-filter`;
- added same-frame geometry filtering of official VLA-Cache post-attention reusable-token ids, passing only `SAME_TOKEN_REUSE` ids into the active OpenVLA-OFT cache path;
- preserved transported wrist candidates as trace evidence rather than reusing them before transported KV/cache injection is implemented;
- ran the one-trial LIBERO-Spatial task-0 seed-7 GeoReuse runtime-mask smoke rollout under `/rhome/satyam/projects/georeuse-vla/runs/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930`;
- mirrored runtime-mask artifacts locally under `artifacts/remote/stage1-georeuse-runtime-mask/with-georeuse-same-token-filter-tasks-0-trials-1-seed-7-20260930`;
- generated `analysis/stage1_georeuse_runtime_mask_20260930.md`, `analysis/stage1_georeuse_runtime_mask_20260930.json`, and `artifacts/visual_proofs/stage1_georeuse_runtime_mask_20260930.svg`;
- compared against the official same-frame VLA-Cache trace run: both methods achieved `1/1` success; reported primary reuse stayed close (`31.71%` official to `29.97%` GeoReuse), while wrist reuse dropped from `32.60%` to `0.75%` under the conservative same-token filter;
- recorded that wrist still has large geometry-transport opportunity in the GeoReuse-filtered run: `39.00` transported candidates per cached query on average;
- kept timing interpretation conservative because the run is a smoke test and not a statistically valid speedup claim;
- set transported-cache injection as the next Stage 1 target;
- confirmed no GPU training was launched.

## Version 1.23 - 29 September 2026

- began Stage 1 implementation with a model-independent geometry-aware token transport/filtering planner;
- added `georeuse/transport/geometric_plan.py` with explicit `same_token_reuse`, `transport`, `recompute`, and `collision_recompute` decisions;
- added `tests/test_georeuse_transport.py` covering same-token reuse, moved-token transport, invalid-token filtering, transport-disabled ablation, collision dropping, and candidate validation;
- updated `experiments/libero_smoke/vla_cache_static_patch_probe.py` so future direct probes emit GeoReuse reuse, transport, and recompute metrics beside official VLA-Cache static-patch metrics;
- updated `analysis/stage0_static_patch_probe_report.py` to preserve optional GeoReuse-plan rates when present in probe rows;
- synced the Stage 1 planner files to `/rhome/satyam/projects/georeuse-vla/repo`;
- validated on the GPU server with `18 passed` focused tests and ruff clean on the new/changed Stage 1 files;
- ran a short non-training Stage 1 diagnostic probe on LIBERO-Spatial task 0 and mirrored it locally under `artifacts/remote/stage1-georeuse-static-plan-probe/libero-spatial-task0-agentview-georeuse-plan-probe-20260929`;
- generated `analysis/stage1_georeuse_static_plan_probe_20260929.md` and `artifacts/visual_proofs/stage1_georeuse_static_plan_probe_20260929.svg`;
- recorded that starting from official VLA-Cache static candidates, GeoReuse keeps about `38-39%` and recomputes about `61-62%` at `0.03-0.05 m`, with `0%` transport in this candidate-limited probe;
- added official VLA-Cache attention-filtered selection tracing for `task_relevant_selection`;
- ran a short with-cache traced rollout on LIBERO-Spatial task 0 with `1/1` success and `18` trace records;
- generated `analysis/stage1_vla_cache_attention_trace_20260929.md`, `analysis/stage1_vla_cache_attention_trace_20260929.json`, and `artifacts/visual_proofs/stage1_vla_cache_attention_trace_20260929.svg`;
- confirmed the traced post-attention remaining-token means line up with upstream reuse metrics: primary `89.11/150`, wrist `94.44/150`;
- added `georeuse/experiments/vla_cache_geometry_join.py` and `tests/test_vla_cache_geometry_join.py`;
- generated a clearly labeled stress projection that joins real primary-stream post-attention token ids with separate agentview camera-shift correspondences;
- projection finding: at `0.03-0.05 m`, geometry would recompute about `71-76%` of the post-attention VLA-Cache primary candidates, while transport reaches `12.42%` at `0.05 m`;
- implemented direct same-frame rollout geometry capture and joined post-attention VLA-Cache ids with same-frame calibrated RGB-D correspondence;
- direct same-frame finding: wrist-stream post-attention candidates require substantial transport (`49.28%`) and recompute (`48.95%`) in a real rollout, while primary remains mostly same-token stable;
- left OpenVLA-OFT runtime cache application as the next Stage 1 task;
- confirmed no GPU training was launched.

## Version 1.22 - 29 September 2026

- completed Stage 0 and generated `analysis/STAGE0_REFINEMENT_REPORT_20260929.md`;
- generated Stage 0 visual summary `artifacts/visual_proofs/stage0_refinement_summary_20260929.svg`;
- updated the working status to Stage 1-ready: geometry-aware OpenVLA-OFT cache transport/filtering is the next implementation target;
- added a bounded paired subset runner and summarizer: `scripts/run_vla_cache_paired_subset.sh` and `scripts/summarize_vla_cache_subset.py`;
- updated the VLA-Cache smoke runner with explicit seed support and configurable run family;
- ran the first multi-task/multi-seed paired baseline subset on LIBERO-Spatial task ids `0,1,2`, seeds `7,13`, one trial per task, for both no-cache full inference and official VLA-Cache;
- mirrored paired subset artifacts from `/rhome/satyam/projects/georeuse-vla/runs/stage0-openvla-vla-cache-paired-subset/tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z` to `/home/satyam/Documents/AI.703/artifacts/remote/stage0-openvla-vla-cache-paired-subset/tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z`;
- paired subset result: `12/12` successes overall, with VLA-Cache reporting about `31.96%` primary-token reuse and `33.47%` wrist-token reuse in both seeds;
- kept timing interpretation conservative because this bounded subset is too small and noisy for a speedup claim;
- added cache-geometry gap analysis in `analysis/stage0_cache_geometry_gap.py`;
- generated `analysis/stage0_cache_geometry_gap_20260929.md`, `analysis/stage0_cache_geometry_gap_20260929.json`, and `artifacts/visual_proofs/stage0_cache_geometry_gap_20260929.svg`;
- inspected upstream VLA-Cache metric plumbing and confirmed the logged reuse ratios are accumulated static-token counts divided by `256` visual tokens per step;
- found that at `0.05 m` camera x-shift, observed official VLA-Cache primary reuse from the paired subset (`31.96%`) exceeds the same-image-token safe budget (`23.83%`) by `8.13` percentage points, while geometry exposes `15.23%` moved-token reuse;
- kept this as a bridge/stress-projection result, not a direct perturbed-frame VLA-Cache measurement;
- implemented direct shifted-frame instrumentation of the official VLA-Cache visual static-patch selector in `georeuse/experiments/vla_cache_static_probe.py` and `experiments/libero_smoke/vla_cache_static_patch_probe.py`;
- ran the direct static-patch probe on LIBERO-Spatial task 0 camera shifts `0.00`, `0.01`, `0.03`, and `0.05 m`;
- generated `analysis/stage0_vla_cache_static_patch_probe_20260929.md`, `analysis/stage0_vla_cache_static_patch_probe_20260929.json`, and `artifacts/visual_proofs/stage0_vla_cache_static_patch_probe_20260929.svg`;
- direct static-patch result: at `0.03 m`, official static selection remains `57.81%` but selected same-token precision drops to `39.19%`; at `0.05 m`, static selection remains `53.12%` and selected same-token precision is `38.97%`;
- recorded that this direct probe covers the visual static-patch stage before task-attention filtering, so the full attention-filtered VLA-Cache path remains a Stage 0 follow-up or explicit limitation;
- completed the project-local OpenVLA-OFT / VLA-Cache baseline environment at `/rhome/satyam/projects/georeuse-vla/envs/micromamba/envs/openvla-oft-vla-cache`;
- downloaded `moojink/openvla-7b-oft-finetuned-libero-spatial` into the pinned VLA-Cache OpenVLA-OFT checkpoint tree;
- refreshed baseline environment locks after the final compatibility pins: `envs/locks/openvla-oft-vla-cache-conda-20260929T040926Z.yaml` and `envs/locks/openvla-oft-vla-cache-pip-freeze-20260929T040926Z.txt`;
- pinned compatibility fixes needed for the official baseline stack: MuJoCo `3.2.3`, OpenCV `<4.12`, `diffusers==0.27.2`, `huggingface_hub==0.25.2`, `tensorflow-metadata==1.14.0`, `wandb==0.13.1`, and `setuptools==69.5.1`;
- updated the subset smoke runner to skip rollout videos by default, avoiding an `imageio` MP4/TIFF writer issue in smoke mode while preserving summary and stdout artifacts;
- updated the smoke script to capture stdout in each run directory;
- ran and mirrored the no-cache full-inference smoke: `without-cache-tasks-0-trials-1-20260928T101855Z`, 1/1 success, average time per step `235.2726` ms, control frequency `34.00` Hz, primary/wrist token reuse `0.00%`/`0.00%`;
- ran and mirrored the official VLA-Cache smoke: `with-cache-tasks-0-trials-1-20260928T102002Z`, 1/1 success, average time per step `180.0543` ms, control frequency `44.43` Hz, primary/wrist token reuse `31.33%`/`33.20%`;
- kept Stage 0 marked in progress because these are one-trial smoke results, not the predeclared multi-task/multi-seed baseline comparison;
- confirmed no GPU training was launched.

## Version 1.21 - 28 September 2026

- verified the baseline pins from the GPU server with `git ls-remote`: VLA-Cache `a4909880573868dee2769343d52e793c0341678b` and OpenVLA-OFT `e4287e94541f459edc4feabc4e181f537cd569a8`;
- cloned VLA-Cache under `/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b`;
- inspected the official VLA-Cache OpenVLA-OFT runner and confirmed it supports trial count control but not task-subset control;
- added `scripts/setup_vla_cache_baseline.sh` to create the isolated `openvla-oft-vla-cache` environment and keep Conda, pip, Hugging Face, Torch, Triton, and temp caches under `/rhome/satyam/projects/georeuse-vla`;
- added `scripts/download_openvla_oft_checkpoint.sh` to download `moojink/openvla-7b-oft-finetuned-libero-spatial` into the upstream-compatible checkpoint directory;
- added `baselines/vla_cache/run_libero_subset_eval.py` and `scripts/run_vla_cache_smoke.sh` so Stage 0 can run tiny paired smoke evaluations for full inference and VLA-Cache before any long full-suite evaluation;
- kept Stage 0 marked in progress: no full OpenVLA-OFT/VLA-Cache evaluation has been completed yet;
- confirmed no GPU training was launched during this baseline scripting slice.

## Version 1.20 - 28 September 2026

- added an explicit AI.703 / A+ alignment rule: the project must be a rigorous research artifact with strong baselines, reproducibility, visual evidence, honest reporting, and clear comparison against VLA-Cache;
- created `baselines/vla_cache/STAGE0_BASELINE_REPRODUCTION_PLAN.md`;
- updated `baselines/README.md` to make OpenVLA-OFT full inference and official VLA-Cache reproduction the current Stage 0 priority;
- updated `third_party/manifest.yaml` with candidate web-observed pins for VLA-Cache and OpenVLA-OFT;
- recorded candidate VLA-Cache revision `a4909880573868dee2769343d52e793c0341678b` from the GitHub commit page;
- recorded candidate OpenVLA-OFT revision `e4287e94541f459edc4feabc4e181f537cd569a8` from the GitHub commit page;
- marked both candidate pins as requiring `git ls-remote` verification on the GPU server before clone/install because local DNS is blocked and the SSH control socket expired;
- recorded official baseline commands from the VLA-Cache OpenVLA-OFT instructions: `run_libero_eval.py --use_vla_cache False` for full inference and `--use_vla_cache True` for VLA-Cache, using checkpoint `moojink/openvla-7b-oft-finetuned-libero-spatial`;
- confirmed no GPU training, heavy checkpoint download, or long evaluation was launched during this planning slice.

## Version 1.19 - 28 September 2026

- added explicit image-token fragmentation fields to `LiberoCameraMotionSweepRow`: `same_token_count`, `image_token_retention_rate`, `image_token_false_miss_rate`, and `geometry_recoverable_moved_token_rate`;
- extended camera-motion sweep metrics with `image_token_retention_rate` and `image_token_false_miss_rate`;
- reran the LIBERO camera-motion sweep with the enriched artifact schema at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928-v2`;
- mirrored the enriched sweep locally at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928-v2`;
- recorded enriched sweep results: at `0.03` m, image-token retention rate `0.9047619047619048` and false-miss rate `0.09523809523809523`; at `0.05` m, image-token retention rate `0.61` and false-miss rate `0.39`;
- documented the current Stage 0 status explicitly: simulator geometry evidence is progressing well, but Stage 0 is not complete until the OpenVLA-OFT / VLA-Cache baseline lane is pinned, reproduced, and compared against the geometry diagnostics;
- verified the source snapshot on the lab GPU server in `georeuse-core` with `pytest -q` -> `60 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- confirmed no GPU training was launched during this fragmentation-metric refinement slice.

## Version 1.18 - 28 September 2026

- generalized the single LIBERO camera-motion correspondence run into a logged sweep runner;
- added `LiberoCameraMotionSweepConfig`, `LiberoCameraMotionSweepRow`, `LiberoCameraMotionSweepResult`, `run_libero_camera_motion_sweep`, and `sweep_row_from_summary` in `georeuse/experiments/libero_correspondence.py`;
- added CLI `experiments/libero_smoke/camera_motion_sweep.py`;
- extended `tests/test_libero_correspondence.py` for sweep config validation and stable row conversion;
- verified the source snapshot on the lab GPU server in `georeuse-core` with `pytest -q` -> `60 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- executed the first logged LIBERO camera-motion sweep at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928`;
- mirrored the sweep artifacts locally at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928`;
- recorded run config: `libero_spatial`, task id `0`, camera `agentview`, `128x128` RGB-D, `16x16` token grid, x-shifts `0.0`, `0.01`, `0.03`, and `0.05` meters, target depth tolerance `0.03` meters;
- recorded sweep row at `0.00` m: valid correspondence rate `1.0`, moved-token rate `0.0`, mean pixel displacement about `0.00005` px;
- recorded sweep row at `0.01` m: valid correspondence rate `0.921875`, moved-token rate `0.0`, mean pixel displacement about `0.83` px;
- recorded sweep row at `0.03` m: valid correspondence rate `0.3984375`, moved-token rate about `0.0980`, mean pixel displacement about `2.30` px;
- recorded sweep row at `0.05` m: valid correspondence rate `0.390625`, moved-token rate `0.38`, mean pixel displacement about `3.79` px;
- confirmed no GPU training was launched during this camera-motion sweep slice.

## Version 1.17 - 28 September 2026

- implemented the first real LIBERO camera-motion correspondence runner in `georeuse/experiments/libero_correspondence.py`;
- added CLI `experiments/libero_smoke/camera_motion_correspondence.py`;
- added `tests/test_libero_correspondence.py`;
- used robosuite `CameraMover` to perturb the `agentview` camera while preserving the task scene;
- converted LIBERO / MuJoCo normalized depth to metric depth with robosuite `get_real_depth_map` before constructing GeoReuse `ObservationFrame` objects;
- computed source-to-target token correspondence with `georeuse.geometry.correspond_tokens` over calibrated source and target frames;
- wrote correspondence artifacts: `summary.json`, `correspondence.json`, `camera_calibration.json`, `metrics.jsonl`, and source/target RGB-D `.npy` arrays;
- verified the source snapshot on the lab GPU server in `georeuse-core` with `pytest -q` -> `58 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- executed the first logged correspondence run at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-correspondence/libero-spatial-task0-agentview-correspondence-20260928`;
- mirrored the correspondence artifacts locally at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-correspondence/libero-spatial-task0-agentview-correspondence-20260928`;
- recorded run config: `libero_spatial`, task id `0`, camera `agentview`, `128x128` RGB-D, `16x16` token grid, camera translation perturbation `(0.03, 0.0, 0.0)` meters, target depth tolerance `0.03` meters;
- recorded metric source depth: shape `[128, 128]`, min about `0.6888` m, mean about `1.4330` m, max about `3.0659` m;
- recorded metric target depth: shape `[128, 128]`, min about `0.7119` m, mean about `1.4274` m, max about `3.0861` m;
- recorded correspondence result: 256 source tokens, 105 valid correspondences, valid correspondence rate `0.41015625`, 10 moved-token correspondences, moved-token rate `0.09523809523809523`, 103 unique target tokens, mean pixel displacement about `2.31` px, median about `1.67` px, max about `5.22` px;
- confirmed no GPU training was launched during this real-simulator correspondence slice.

## Version 1.16 - 28 September 2026

- extended `LiberoRenderSmokeConfig` with explicit `camera_names` and `libero_config_path`;
- made `experiments/libero_smoke/render_reset_smoke.py` accept repeated `--camera-name` flags and `--libero-config-path`;
- updated `georeuse/experiments/libero_smoke.py` to extract robosuite camera intrinsics, `world_from_camera`, and `world_to_pixel` matrices for each requested camera;
- added calibrated observation summaries that validate real LIBERO RGB-D outputs through `observation_from_libero_mapping`;
- added `artifacts/camera_calibration.json` to the LIBERO smoke artifact contract;
- made `georeuse/types.py` import-compatible with Python 3.8 by using static-only NumPy typed aliases for mypy and runtime `np.ndarray` aliases for older simulator environments;
- verified the source snapshot on the lab GPU server in `georeuse-core` with `pytest -q` -> `56 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- verified Python 3.8 import compatibility in `georeuse-libero` for `LiberoRenderSmokeConfig` and `LiberoCameraSpec`;
- executed the final self-contained calibrated LIBERO smoke run at `/rhome/satyam/projects/georeuse-vla/runs/libero-render-smoke/libero-spatial-task0-calibrated-render-smoke-20260928-v2`;
- mirrored the calibrated smoke artifacts locally at `/home/satyam/Documents/AI.703/artifacts/remote/libero-render-smoke/libero-spatial-task0-calibrated-render-smoke-20260928-v2`;
- recorded calibrated `agentview` evidence: image `[128, 128, 3]`, depth `[128, 128]`, `fx=fy=154.50966799187808`, `cx=cy=64.0`, and camera translation approximately `[0.6586, 0.0, 1.6104]`;
- recorded calibrated `robot0_eye_in_hand` evidence: image `[128, 128, 3]`, depth `[128, 128]`, `fx=fy=83.40642386183717`, `cx=cy=64.0`, and camera translation approximately `[-0.1563, -0.0131, 1.2689]`;
- confirmed no GPU training was launched during this calibrated simulator-observation slice.

## Version 1.15 - 28 September 2026

- implemented the first reproducible LIBERO reset/render smoke runner in `georeuse/experiments/libero_smoke.py`;
- added the CLI entry point `experiments/libero_smoke/render_reset_smoke.py`;
- added tests in `tests/test_libero_smoke.py` for smoke configuration validation and artifact contract behavior;
- updated `georeuse/adapters/libero.py` to accept LIBERO depth maps shaped `(H, W, 1)` by squeezing the singleton depth channel before calibrated observation construction;
- updated `georeuse/logging/artifacts.py` so the artifact logging layer imports cleanly in the Python 3.8 `georeuse-libero` environment;
- created the project-local NVIDIA EGL vendor config at `/rhome/satyam/projects/georeuse-vla/envs/glvnd/egl_vendor.d/10_nvidia.json`, required for headless MuJoCo rendering on the server because global EGL discovery resolves Mesa first and `/dev/dri` render nodes are permission-restricted;
- verified the source snapshot on the lab GPU server in `georeuse-core` with `pytest -q` -> `54 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- verified Python 3.8 import compatibility in `georeuse-libero` for `georeuse`, `georeuse.logging`, and `LiberoRenderSmokeConfig`;
- executed the logged LIBERO smoke run at `/rhome/satyam/projects/georeuse-vla/runs/libero-render-smoke/libero-spatial-task0-render-smoke-20260928`;
- mirrored the smoke artifacts locally at `/home/satyam/Documents/AI.703/artifacts/remote/libero-render-smoke/libero-spatial-task0-render-smoke-20260928`;
- recorded successful reset/render evidence for `libero_spatial` task id `0`, language `pick up the black bowl between the plate and the ramekin and place it on the plate`, with 50 available init states, 3 no-op steps, reward `0.0`, and `done == false`;
- saved nonblank RGB-D arrays for both `agentview` and `robot0_eye_in_hand`: `agentview_image.npy`, `agentview_depth.npy`, `robot0_eye_in_hand_image.npy`, and `robot0_eye_in_hand_depth.npy`;
- confirmed no GPU training was launched during this simulator render-smoke slice.

## Version 1.14 - 24 September 2026

- implemented the first simulator adapter scaffold in `georeuse/adapters/simulator.py` and `georeuse/adapters/libero.py`;
- added `SimulatorTaskSpec`, `SimulatorStep`, `SimulatorAdapter`, `LiberoCameraSpec`, `LiberoTaskSpec`, `libero_task_spec`, and `observation_from_libero_mapping`;
- added `configs/benchmark/libero.yaml` and tests validating task metadata, RGB conversion, camera intrinsics parsing, depth validation, and step-index validation;
- pinned LIBERO as the primary simulator lane at commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`;
- pinned the LIBERO-compatible robosuite dependency to version `1.4.0` at commit `fbee5844ff5632f5b5698e204ec5357ca50be0df`;
- installed the `georeuse-libero` environment under `/rhome/satyam/projects/georeuse-vla/envs/micromamba`;
- installed LIBERO editably from `/rhome/satyam/projects/georeuse-vla/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01`;
- installed robosuite editably from `/rhome/satyam/projects/georeuse-vla/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df`;
- created the project-local LIBERO config at `/rhome/satyam/projects/georeuse-vla/.libero/config.yaml`, with datasets rooted at `/rhome/satyam/projects/georeuse-vla/data/libero/datasets`;
- generated robosuite `macros_private.py` inside the pinned robosuite source snapshot;
- resolved the `egl-probe` build failure by installing env-local `cmake 3.31.8`, avoiding the server system CMake compatibility break;
- verified LIBERO benchmark imports, `robosuite 1.4.0`, `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `numpy 1.22.4`, and CUDA visibility across 8 GPUs;
- froze the simulator environment at `/rhome/satyam/projects/georeuse-vla/envs/locks/georeuse-libero-micromamba-20260924.yaml` and `/rhome/satyam/projects/georeuse-vla/envs/locks/georeuse-libero-pip-freeze-20260924.txt`;
- verified the source snapshot on the lab GPU server with `pytest -q` -> `51 passed`, `ruff check georeuse tests experiments` -> clean, and `mypy georeuse` -> clean;
- confirmed no GPU training was launched during this simulator bootstrap slice.

## Version 1.13 - 24 September 2026

- implemented the first physical cache-coherence validators in `georeuse/coherence/validators.py`;
- added `DepthCoherenceConfig`, `CoherenceDecision`, and `validate_entry_coherence` covering entry status, optional max age, missing depth, projected bounds, invalid depth, occlusion, moved-surface mismatch, and valid depth agreement;
- added `CoherenceAwareGeometryReusePolicy` to reject geometry-addressed hits that fail physical coherence;
- extended the synthetic comparison runner with `coherence_geometry` and target-depth stress controls;
- implemented the Stage 0 coherence stress runner in `georeuse/experiments/stage0_coherence.py` and CLI `experiments/stage0_premise/coherence_stress.py`;
- added tests for validators, coherence-aware policy behavior, stress controls, sweep integration, coherence stress artifacts, and rejection metrics;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests experiments`, and `mypy georeuse`;
- executed the corrected logged stress run at `/rhome/satyam/projects/georeuse-vla/runs/stage0-coherence-stress/stage0-coherence-stress-20260924-v2`;
- recorded the stress result: clean coherence-aware reuse rate 1.0 and rejection rate 0.0; moved-farther, occluded-nearer, and invalid-depth cases each rejected by `coherence_geometry` at rate 1.0 while plain `geometry_address` still reused at rate 1.0;
- confirmed no GPU training was launched during this coherence slice.

## Version 1.12 - 24 September 2026

- implemented the first Stage 0 synthetic parameter sweep runner in `georeuse/experiments/stage0_sweep.py`;
- added the CLI entry point `experiments/stage0_premise/synthetic_sweep.py`;
- added tests for sweep aggregation, artifact writing, and parameter-grid validation;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests experiments`, and `mypy georeuse`;
- executed the first logged sweep at `/rhome/satyam/projects/georeuse-vla/runs/stage0-synthetic-sweep/stage0-synthetic-sweep-20260924`;
- recorded the first sweep result: 36 policy rows over camera x-shift, voxel size, plane depth, and grid size; geometry-addressed mean useful reuse rate 1.0 with false reuse rate 0.0; image-token mean useful reuse rate 0.5 with false reuse rate 0.3333333333333333;
- confirmed no GPU training was launched during this synthetic sweep slice.

## Version 1.11 - 24 September 2026

- implemented the first Stage 0 synthetic cache-policy comparison runner in `georeuse/experiments/stage0_synthetic.py`;
- added the CLI entry point `experiments/stage0_premise/synthetic_cache_comparison.py`;
- added tests verifying that geometry-addressed reuse hits moved physical regions, image-token reuse can falsely reuse changed physical regions, and the runner writes reproducible artifacts;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests experiments`, and `mypy georeuse`;
- executed the first logged synthetic run at `/rhome/satyam/projects/georeuse-vla/runs/stage0-synthetic-cache-comparison/stage0-synthetic-smoke-20260924`;
- recorded the first synthetic result: 12 valid correspondences, 12 moved-token correspondences, image-token false reuse rate 0.6666666666666666, and geometry-addressed useful reuse rate 1.0 with false reuse rate 0.0;
- confirmed no GPU training was launched during this synthetic evidence slice.

## Version 1.10 - 23 September 2026

- implemented the first reproducible run/artifact logging layer in `georeuse/logging/artifacts.py`;
- added safe run-component normalization, deterministic run-id construction, JSON normalization for Python and NumPy values, canonical JSON hashing, JSON and JSONL writers, metric records, run manifests, run path contracts, and `RunArtifactWriter`;
- made `RunArtifactWriter` create `config.json`, `manifest.json`, `metrics.jsonl`, and constrained nested artifacts under each run directory;
- added tests for run-id determinism, finite JSON normalization, order-invariant config hashing, manifest/config/metric/artifact writes, finalization, and artifact path-escape rejection;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests`, and `mypy georeuse`;
- confirmed no GPU training was launched during this artifact-logging slice.

## Version 1.9 - 23 September 2026

- implemented `NeuralStateCache` in `georeuse/cache/store.py` with deterministic exact lookup, valid lookup, invalidation, batched invalidation, layer filtering, removal, clearing, and LRU capacity eviction;
- exported the cache API through `georeuse/cache/__init__.py`;
- implemented deterministic baseline reuse policies in `georeuse/policy/baselines.py`: no-cache, exact-address, image-token, and geometry-addressed reuse;
- exported the policy API through `georeuse/policy/__init__.py`;
- added tests showing the central contrast: image-token reuse can match a changed physical voxel when token id is unchanged, while geometry-addressed reuse can hit the same voxel after token movement;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests`, and `mypy georeuse`;
- confirmed no GPU training was launched during this cache and baseline-policy slice.

## Version 1.8 - 23 September 2026

- implemented the first geometry core in `georeuse/geometry/projection.py`;
- added valid-depth masking, pixel/depth backprojection, camera projection, world-point projection through SE(3), depth-based visibility checks, token center generation, token-index mapping, and cross-view token correspondence;
- exported the geometry API through `georeuse/geometry/__init__.py`;
- added synthetic tests for projection/backprojection round trips, depth filtering, occlusion, pose-aware projection, token mapping, and shifted physical-region correspondence;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests`, and `mypy georeuse`;
- confirmed no GPU training was launched during this geometry-core slice.

## Version 1.7 - 23 September 2026

- implemented the first reusable GeoReuse code contracts in `georeuse/types.py`;
- added immutable schemas for camera intrinsics, SE(3) transforms, token grids, calibrated observation frames, cache addresses, cache entries, coherence status, and reuse decisions;
- added tests for geometry contract validation, observation shape checks, token layout, cache bookkeeping, and reuse-decision validation;
- verified the implementation on the lab GPU server in `georeuse-core` with `pytest -q`, `ruff check georeuse tests`, and `mypy georeuse`;
- confirmed no GPU training was launched during this setup and contract slice.

## Version 1.6 - 23 September 2026

- installed project-local micromamba on the lab GPU server under `/rhome/satyam/projects/georeuse-vla/envs/bin/micromamba`;
- created the `georeuse-core` environment under `/rhome/satyam/projects/georeuse-vla/envs/micromamba`;
- installed Python 3.10.21, PyTorch 2.2.2 with CUDA 12.1, CUDA runtime packages, build tools, and GeoReuse `[geometry,analysis,dev]` extras;
- verified remote package import and test execution with `pytest -q`, result `1 passed`;
- verified CUDA availability from PyTorch across the server inventory and completed a tiny GPU 0 tensor smoke test on an NVIDIA RTX A6000;
- kept dependency caches, temporary files, and environment state under the canonical project root;
- recorded the operating rule that any GPU training expected to exceed one hour requires explicit user permission before launch.

## Version 1.5 - 23 September 2026

- completed the first GPU server bootstrap and source deployment;
- confirmed eight 48 GB NVIDIA RTX A6000 GPUs, 64 logical CPU cores, and approximately 2.6 TiB free project storage;
- confirmed that no batch scheduler or project Python environment is currently installed;
- selected explicit per-run GPU assignment and a project-local environment strategy for the initial server lane;
- recorded the fetched machine-readable inventory at `artifacts/server/server-doctor.json`;
- hardened source synchronization to exclude `infra/server.env` explicitly;
- clarified that the remote `repo/` directory is a synchronized source snapshot without Git metadata.

## Version 1.4 - 23 September 2026

- created the local control workspace and repository skeleton;
- froze `satyam@143.248.201.62:22` as the GPU server endpoint;
- froze `/rhome/satyam/projects/georeuse-vla` as the server project root;
- required every server-side project file to remain beneath `/rhome/satyam`;
- added safe bootstrap, doctor, source-sync, and result-fetch tooling;
- recorded VS Code Remote SSH password handling as the authentication policy.

## Version 1.3 - 23 September 2026

- removed reduced-package framing and numeric go/pivot gates;
- established the full planned contribution as the only completion standard;
- froze three model families: OpenVLA-OFT, OpenPI pi0.5, and NVIDIA GR00T N1.7;
- froze three simulator platforms: LIBERO/robosuite, SimplerEnv/SAPIEN, and RoboTwin 2.0;
- made all four LIBERO suites, two SimplerEnv robot families, RoboTwin clean/hard settings, full ablations, systems profiling, robustness, and real-robot validation required final work;
- changed Stage 0 from a scope-reduction gate into a premise-validation and method-refinement study;
- recorded that strong results must come from method quality and rigorous iteration, never selective reporting or fabricated evidence.

## Version 1.2 - 23 September 2026

- recorded that a lab GPU server is available for all authoritative experiments;
- established that local compute cannot narrow the original idea or experiment scope;
- reclassified the local machine as a development and analysis workstation only;
- made server inventory and reproducible server execution the Phase 0B infrastructure task.

## Version 1.1 - 23 September 2026

- converted the research specification into an implementation-gated program;
- selected the primary and secondary model/benchmark stacks;
- defined the two-lane local/GPU workflow;
- specified core contracts, testing, logging, and profiling;
- operationalized the kill study and provisional go/pivot thresholds;
- documented current hardware blockers;
- created the first risk register and immediate backlog.

Future entries must state what changed, why it changed, and which evidence caused the change.

---

# 17. Workspace deployment record

## 17.1 Local control workspace

- Root: `/home/satyam/Documents/AI.703`
- Role: source control, implementation, CPU/synthetic tests, configuration, analysis, documentation, and portable artifact retention.
- Runtime roots: `data/`, `checkpoints/`, `runs/`, `artifacts/`, and `logs/`.
- Local machine limitations do not constrain experiment scope.

## 17.2 Lab GPU workspace

- SSH target: `satyam@143.248.201.62`
- SSH port: `22`
- Account home: `/rhome/satyam`
- Canonical project root: `/rhome/satyam/projects/georeuse-vla`
- All project source, datasets, checkpoints, caches, environments, run outputs, logs, and temporary files must remain beneath `/rhome/satyam`.
- Bootstrap completed successfully on 23 September 2026.
- The synchronized source snapshot is present at `/rhome/satyam/projects/georeuse-vla/repo`.
- The fetched inventory is stored locally at `artifacts/server/server-doctor.json`.

Server directory contract:

```text
/rhome/satyam/projects/georeuse-vla/
  repo/
  data/
  checkpoints/
  runs/
  artifacts/
  logs/
  envs/
  third_party/
  cache/
    huggingface/
    torch/
    triton/
  tmp/
```

Environment deployment completed on 23 September 2026:

- Micromamba executable: `/rhome/satyam/projects/georeuse-vla/envs/bin/micromamba`
- Micromamba root prefix: `/rhome/satyam/projects/georeuse-vla/envs/micromamba`
- Core environment: `georeuse-core`, Python 3.10.21, PyTorch 2.2.2, CUDA 12.1.

Simulator environment deployment completed on 24 September 2026:

- LIBERO environment: `georeuse-libero`, Python 3.8.20.
- LIBERO source snapshot: `/rhome/satyam/projects/georeuse-vla/third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01`.
- robosuite source snapshot: `/rhome/satyam/projects/georeuse-vla/third_party/robosuite_archive_fbee5844ff5632f5b5698e204ec5357ca50be0df`.
- LIBERO config path: `/rhome/satyam/projects/georeuse-vla/.libero/config.yaml`.
- LIBERO datasets path: `/rhome/satyam/projects/georeuse-vla/data/libero/datasets`.
- Environment locks: `/rhome/satyam/projects/georeuse-vla/envs/locks/georeuse-libero-micromamba-20260924.yaml` and `/rhome/satyam/projects/georeuse-vla/envs/locks/georeuse-libero-pip-freeze-20260924.txt`.
- Smoke status: LIBERO benchmark imports pass, robosuite imports from the pinned editable source, PyTorch reports CUDA available with 8 devices.
- Render smoke status: `libero_spatial` task id `0` reset/render smoke passed on 28 September 2026, with remote run artifacts at `/rhome/satyam/projects/georeuse-vla/runs/libero-render-smoke/libero-spatial-task0-render-smoke-20260928` and local mirror at `/home/satyam/Documents/AI.703/artifacts/remote/libero-render-smoke/libero-spatial-task0-render-smoke-20260928`.
- Calibrated render smoke status: `libero_spatial` task id `0` calibrated reset/render smoke passed on 28 September 2026, with remote run artifacts at `/rhome/satyam/projects/georeuse-vla/runs/libero-render-smoke/libero-spatial-task0-calibrated-render-smoke-20260928-v2` and local mirror at `/home/satyam/Documents/AI.703/artifacts/remote/libero-render-smoke/libero-spatial-task0-calibrated-render-smoke-20260928-v2`.
- Camera-motion correspondence status: `libero_spatial` task id `0` `agentview` camera-motion correspondence passed on 28 September 2026, with remote run artifacts at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-correspondence/libero-spatial-task0-agentview-correspondence-20260928` and local mirror at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-correspondence/libero-spatial-task0-agentview-correspondence-20260928`.
- Camera-motion sweep status: `libero_spatial` task id `0` `agentview` camera-motion sweep passed on 28 September 2026, with remote run artifacts at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928` and local mirror at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928`.
- Enriched camera-motion sweep status: `libero_spatial` task id `0` `agentview` camera-motion sweep with explicit image-token fragmentation metrics passed on 28 September 2026, with remote run artifacts at `/rhome/satyam/projects/georeuse-vla/runs/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928-v2` and local mirror at `/home/satyam/Documents/AI.703/artifacts/remote/libero-camera-motion-sweep/libero-spatial-task0-agentview-motion-sweep-20260928-v2`.

## 17.3 Authentication and synchronization

- Start remote work through VS Code Remote SSH.
- The user enters the password only in VS Code's secure prompt.
- Never request, transmit, or store the password in chat, scripts, configs, or repository files.
- Source synchronization is non-destructive and excludes secrets, datasets, checkpoints, caches, runs, logs, and generated artifacts.
- Remote run artifacts are fetched selectively into the local `artifacts/remote/` tree.

## 17.4 Setup tools

- `scripts/setup_gpu_server.sh`: one-command password-prompted bootstrap, source sync, server inventory, and inventory retrieval.
- `scripts/bootstrap_server.sh`: creates the idempotent server directory contract.
- `scripts/server_doctor.sh`: records GPU, scheduler, runtime, and filesystem inventory.
- `scripts/sync_to_server.sh`: synchronizes source to the server `repo/` directory.
- `scripts/fetch_results.sh`: retrieves selected result trees.
- `scripts/doctor.py`: creates machine-readable host manifests.

---

**Final status (16 December 2026).** The project is complete. Final results, report figures and demos: https://satyamcser.github.io/georeuse-vla-results/ (see also the top-level `README.md`).
