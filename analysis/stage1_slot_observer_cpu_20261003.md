# Pinned Cache Observer: CPU Integration Contracts

3 October 2026,20:13KST. This is opt-in diagnostic infrastructure, NOT a completed
model/simulator experiment or production optimization.

## Hooks

`georeuse/experiments/cache_slot_observer.py` temporarily wraps the patched
DynamicCache methods in its own process and the selected decoder instances'
forward methods. It restores original descriptors/instance attributes on exit and
refuses to overwrite hooks whose ownership changed. Installation preflights
decoder objects before altering class methods; duplicate installation is rejected.
Outside explicit query scopes, original cache/decoder calls are forwarded without
metadata changes. No cache tensors, model arguments, outputs or policies are
written by the observer. Supported diagnostic execution is synchronous,batch1.

Decoder context and actual forwarded positions are matched to each cache update.
Initialization/overwrite/append are distinguished using actual before/after tensor
lengths. A single-token append records the actual destination separately from the
forwarded cache/RoPE position hints; it does not attach a visual frame merely
because a hint falls in the visual-token range. Position IDs are retained in events.

Reconstruction update calls are explicitly scoped out of fresh-write accounting.
Strong key/value tensor object references prove alias reconstruction. Equal values,
new objects or raw pointer coincidence are insufficient. Unverified cache lineage,
unscoped updates, unsupported shape/batch/write contracts and reindex methods mark
metadata unknown. Crop observes actual post-call lengths. Failure after tensor
mutation clears provenance rather than claiming cache rollback.

## Verification

- Eleven new tests run against the actual captured patched DynamicCache with
  CPU tensors and small fake decoder modules. They cover partial per-layer writes,
  original return-object preservation, old-state reconstruction, single-token
  hint-versus-destination, append/crop, unknown alias, unscoped update, actual
  mutation then exception/stack cleanup, disabled query scope, restore/preflight,
  duplicate/nested scopes, unrelated crop and inherited reindex restoration.
- Full contained CPU suite243tests+62subtests passed4.97s;ruffpassed.
- Observer SHA:
  `48406a48771759286734feead9c00de786be4a6fb2133c2c9ad9220933edc596`.
- Test SHA:
  `f177b4c87c090a971b3ba71ed4679261e9fa2abdd9f7de0748e1de9a669a19f0`.
- Immutable original SHA was reverified unchanged during this phase. No GPU use,
  training, installed-library source edits or production policy changes occurred.
- Development caught and fixed lint issues and test assertions placed under the
  wrong test/expecting the wrong invalid-object exception, before final verification.

## Next Integration

The observer is NOT yet connected to the evaluator; real Llama forward was not
executed. Add an explicit trace-only flag and query/controller integration with
current RGB fingerprints/frame evidence, reset/empty-cache contracts and actual
vision token ordering/offsets from the loaded pinned model. Pin loaded cache,
decoder, Prismatic model and upstream sources before installing hooks. Add tests
for default-disabled installation, both-camera/rotation/epoch mapping and output
equivalence. Reject unobserved GeoReuse copies initially: start with the official
cache-epoch condition. A real short trace must use a fresh seven-host inventory,
idle guard and unique run root; instrumented timings are not production evidence.

Computation age is not fresh conditioning or neural safety. Per-slot original
camera/frame correspondence must precede geometry/boundary-error claims. Full
boundary shadow errors and expanded-pool intervention remain unimplemented.
