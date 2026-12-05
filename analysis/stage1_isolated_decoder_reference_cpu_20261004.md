# Isolated Decoder Reference CPU Contracts

## Scope And Source Findings

4 October 2026, 16:18 KST. CPU-only implementation and tests; no trained-model,
simulator, GPU, policy, action-head or extra camera-sampling run. Pinned upstream
and production evaluator are unchanged. New utility is NOT evaluator-connected.

Actual loaded LlamaModel.forward increments all_FLOPs/total_cuda_time/num_forward
and creates CUDA events even for a potential CPU reference. Calling that live
top-level model again would not be observational. Its actual first pruning layer
is index 2 (pruning_loc=[2,6,9,11]). The new private reference clones layers 0-2,
their parameters, buffers and configuration; no original model object is retained.
The existing causal-mask helper runs against a private configuration/layer context.
No top-level forward, final model norm, logits or action head is called.

`georeuse/experiments/isolated_decoder_reference.py` offers TWO labeled contracts:

1. `full_fresh_unpruned_prefix`: dense current supplied multimodal embeddings,
   independent empty cache, all prefix positions recomputed through layer 2.
   This is NOT a full-model/action reference or a pruning-matched condition.
2. `cache_conditioned_layer_actual_boundary_input`: actual supplied sparse layer-2
   hidden states/positions/mask against cloned OLD prefix KV. Untouched private
   slots retain old values. This is not equivalent conditioning to condition 1.

Layer-2 KV keys already include the pinned rotary transform. These CPU tests do
not implement or validate position-rebased transport of aged keys. Returned
per-layer hidden states are post-layer, before the final decoder norm.

## Verified Contracts

- Actual pinned CPU Llama layers and patched DynamicCache, small randomly
  initialized four-layer model; BOTH eager and SDPA are exercised. No pretrained
  numerical state, GPU/BF16 kernel or actual rollout KV error is measured here.
- Full private prefix and sparse conditioned layer outputs/KV exactly match
  native-layer controls at CPU float32. The top-level forward and CUDA Event
  constructors are forbidden during the full-prefix test.
- No parameter/buffer storage sharing with original layers. Original model
  weights, supplied inputs, cache tensor identities/values and cache seen-token
  counter remain unchanged. Private configuration and reusable-patch tensors
  are copied, not installed on the live model.
- Python, NumPy and CPU torch RNG states are restored on success and exception.
  Private execution failures invalidate the reference; it cannot be reused.
- Active instance/class/global hooks, static cache attributes, training,
  checkpointing, altered pruning boundary, scaled rotary, unsupported shapes,
  dtypes, batch, masks or cache envelopes fail closed. Active slot-observer
  cache-update hooks are therefore incompatible with replay until restored.
- Actual physical positions must be sorted, unique and in the old cache range;
  the pinned one-token APPEND branch is explicitly excluded from this overwrite
  reference. Supplied position IDs equal these forwarded positions; no guessed
  pruning schedule or token/frame mapping is invented.
- Native SDPA can forward a None mask; this value is preserved without replacing
  it with a synthesized mask or changing the baseline's attention semantics.
  FlashAttention2 is source-supported but NOT GPU-execution validated here.

Final focused tests: 36 passed in 12.94s. Full suite: 517 tests +67 subtests
passed in 31.85s. Ruff/format pass. CUDA hidden, thread1, offline, all temporary,
bytecode, pytest-cache and XML writes under the authorized project.

Initial guard failure (9 failed/8 passed), intermediate eager success (17 passed),
and SDPA None-mask rejection (1 failed/35 passed) remain in distinct XML files.
The initial reconstruction guard encountered the pinned deprecation wrapper;
private cache construction now uses verified update() on independently cloned
tensors instead. No installed-library change or permissive hook bypass was made.

## Remaining Integration Gate

Existing 1528 captures contain pixels, vision/projector states and provenance,
not actual decoder-entry hidden states, dense multimodal inputs or old KV values.
They cannot be relabeled as numerical decoder evidence. Next implement/test a
separate opt-in observation path before any new GPU launch:

1. Pin actual loaded methods/backend/configuration before installing hooks; clone
   the private prefix before observation wrappers exist. Record parameter/buffer
   byte estimates and reject unsupported configuration/storage/memory budgets.
2. Privately snapshot actual language-model dense inputs/mask and layer-2 entry
   hidden states/positions/mask, plus old prefix cache BEFORE decoder writes.
   Bind to actual episode/query/camera/provenance epochs; unknowns stay unknown.
3. Snapshot actual layer-2 outputs and KV after its successful original write;
   later crop, action prediction or partial failure cannot silently reassign it.
   Preserve live tensor/output identity, policy, counters, RNG and actions.
4. Close/restore observation hooks before private replay; do not disable a live
   observer by changing policy or provenance. Test ordering/reset/failure and
   exact conditioned self-control before interpreting full-fresh differences.
5. Only after CPU integration/default-no-op/timing-exclusion tests and fresh
   seven-host inventory, idle/UUID guards, unique root and loaded pins, consider
   a short DISTINCT numerical shadow. It captures a missing decoder contract,
   not additional frontend samples. Instrumented timing is not production timing.

All layers/boundaries, action errors, interventions and independent closed-loop
quality/latency evaluation remain required by the original full research scope.
This supported early-boundary sequence does not redefine that scope as complete.
No expanded-pool intervention or evaluation tuning is supported by these tests.

## Provenance

Reference SHA `aedc5b7bc7aa7e1433131346577ea62a25c8ed3aed16007fde99c3358d11c56f`.
Test SHA `c1e522a6b366182442ff0d190b723c6c71343f8cf039bd3983846740830a5ccb`.
Focused XML SHA `6d7f019585dd143419e81e8c2c76461c9140c48cea1bec71bea47fba9449ab3d`.
Full XML SHA `ed9a18cceca6fe93e6cad06384ad31ecc32bfbd5733d632e1884221200b40dde`.
Loaded cache SHA `c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422`.
Loaded Llama SHA `34b00dd58c9887780a7947329cb96468a7fe1427e8fa49dc773ce2c1afc627d4`.
Original immutable specification SHA remains
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

No active own GPU/test/session. Latest production matched +2.39249ms remains
overhead, not speedup. Deadline 19:38:33KST; no implicit renewal.
