# Baseline Streaming Pin CPU Validation

11 October2026,01:37KST; six-hour renewal ends07:22:00KST.

## Change

The separate opt-in entry's checked_pins now reuses the existing independent
file_pin streaming implementation:8MiB reads, byte count, regular-file checks
and before/after device/inode/size/mtime/ctime identity. Complete checkpoint
shards are no longer allocated by Path.read_bytes during content-pin checks.
Pin syntax/digest comparison and fail-before-model/setup/output behavior remain.
The disabled entry still passes through without inspection. Source-function
discovery still reads small Python source files; this is not a general rewrite
of all read_bytes uses or proof of complete model memory behavior.

No production evaluator/profiler, original specification, input audit helper,
shared checkpoint or pinned upstream source was changed. The two edited files
were formatted using the actual repository Ruff configuration, unchanged.

## Evidence

Seven added tests: bounded multi-chunk reads without read_bytes; empty/multiple
files; changed-length mutation; same-content inode replacement; original read
error identity; malformed pins rejected before opening; entry read failure
before hooks/model setup/output. Existing result/RNG/counter/default/ownership/
failure controls remain in the selected suite. Fake shard only about8MiB,
not an actual multi-GB allocation or real model load.

117selected combined tests pass locally0.418s and in the original remote
CPU environment2.741s, CUDA hidden/threads1/offline/contained caches. Repository
Ruff check and format check pass on the two edited files. Seven source/config
hashes verified before remote tests and unchanged afterward. All own test/SSH
sessions exited; no GPU/model/renderer/rollout/training launched.

The initial same-size mutation fixture did not trigger a stat difference;
changed-length mutation makes that test deterministic. This check detects
observable file changes, not an atomic snapshot or hostile concurrent-writer
sandbox. Runtime freeze and private immutable measurement inputs remain
necessary. Independent inode-replacement test passes. Initial local Ruff was
unavailable; initial remote lint/format failures are retained, not replaced
with a success claim. Historical checks used a different formatting invocation;
current checks explicitly use the actual repo configuration.

Raw records:stage1_baseline_streaming_pins_initial_checks_20261011.json,
stage1_baseline_streaming_pins_remote_checks_20261011.json (tests passed but
lint/format failed),stage1_baseline_streaming_pins_validated_remote_checks_20261011.json
and stage1_baseline_streaming_pins_final_checks_20261011.json. All are distinct.

Entry SHA50d26b4ded3ec5466d26cbd7a04a4d13cc9829a0dc733207992bdbb55f70ba2b;
test SHAaa9634cabfd243f8a783475bce6cb4f84feca95ea0edb8085bf68c32ef5f7464.
Historical entry SHAe33fb53c36f296d0b43050ec701b138695ce8633eadada08fdfdf816ef1dd830
is superseded for future executions, not retroactively changed in old evidence.

## Next Gate

Actual pinned initialize_model returns model, action head, proprio projector,
noisy-action projector and processor in that order. Next inspect its get_model/
get_processor/action path and actual loaded class/library/wrapper sources;
implement an owned opt-in initialization observer/provider with strong original
object references, no extra initialization/action calls and source/content
checks before query hooks. Include the streaming helper in the independent
source contract. Bind private-checkpoint postsetup effects and actual loaded
configuration without substituting fake callback pins for backend proof.

Live runtime provider, private-copy connection, guarded launcher, real duration/
capacity fit and broader matched baseline coverage remain pending. Formal
acceptance reference/tolerance/statistical contract remains unresolved.
Decoder closure is complete, Stage1 is not certified. No neural safety, parity,
FLOPs reduction or speedup claim; measured production overhead+2.39249ms unchanged.
