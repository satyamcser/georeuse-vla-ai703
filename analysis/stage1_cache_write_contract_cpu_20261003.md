# Pinned Cache-Write Contract Audit

CPU only, completed3October2026. No model weights, simulator, GPU, action quality
or latency experiment. Executed the installed VLA-Cache-patched DynamicCache on
small CPU tensors; separately executed the unchanged pruning AST from the loaded
Llama source inside a minimal wrapper. Production/library sources were not edited.

## Findings

1. Multi-token updates write only forwarded cache positions. With six tagged slots,
   query1 updates all layer0 slots but only layer1 positions0/2/4: the retained tags
   are layer0 `[1,1,1,1,1,1]` and layer1 `[1,0,1,0,1,0]`. Returned-cache query identity
   cannot establish each slot's source computation age.
2. `from_legacy_cache(to_legacy_cache(...))` creates a different cache object while
   sharing key tensor storage. The probe confirms both layer aliases and mutation
   visibility in the original object. A new object must not reset provenance.
3. Reconstruction itself invokes `DynamicCache.update` once per copied layer,
   with six existing slots each. Those calls do NOT mean six fresh decoder writes.
   Any future update hook must distinguish reconstruction from attention computation.
4. The single-token update branch appends rather than overwriting the supplied low
   position. Crop removes that appended slot. This describes the pinned decode
   branch, not a bug or a claim about its use in the actual action rollout.
5. The isolated pruning AST uses a prefix of reusable patches and only prunes more
   when its selected count does not decrease. In a synthetic nonmonotonic schedule,
   layer9 requests one reusable patch after layer6 selected two; the actual
   forwarded positions still exclude both. Thus a requested schedule is not the
   authoritative write-position log. The production schedule was NOT measured
   here; no claim that it is nonmonotonic or defective.

## Pruning AST Result

| Layer | Requested fraction | Forwarded positions | Retained selected reusable |
|---:|---:|---|---|
| 2 | 1/3 | 0,2,3,4,5 | 1 |
| 6 | 2/3 | 0,2,4,5 | 1,3 |
| 9 | 1/3 | 0,2,4,5 | 1,3 |
| 11 | 1 | 0,2,5 | 1,3,4 |

## Concrete Shadow Hooks

- Own runner query context identifies episode/model query and incoming source state.
- Cache reconstruction carries prior metadata through aliasing; it does not mark
  slots newly computed. Do not key the ledger solely by cache object identity or
  a bare storage pointer, which can change or be reused after allocation.
- Decoder-attention writes record actual per-layer `cache_position` and write branch,
  not inferred mask sizes/configuration. A fresh write still does not prove accurate
  conditioning or safe neural reuse.
- GeoReuse copy batches snapshot source provenance before writes; targets inherit
  original computation age, not the transport query's age. Cycles/repeated sources
  and the layer-start boundary retain existing snapshot semantics.
- Crop/append/reindex/reset update or invalidate metadata. If a query fails after
  partial cache mutation, mark provenance unknown; skipping metadata commit is not
  proof that tensor contents rolled back. Do not silently alter faithful behavior.
- Initial shadow mode observes these hooks without changing candidate selection,
  model output, attention policy or cache tensors. Trace overhead is diagnostic,
  never evidence of production latency.

## Provenance and Tests

Installed sources under the allowed model environment:

- `transformers/cache_utils.py`, SHA
  `c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422`
- `transformers/models/llama/modeling_llama.py`, SHA
  `34b00dd58c9887780a7947329cb96468a7fe1427e8fa49dc773ce2c1afc627d4`
- Isolated pruning branch: source lines1020-1045. Complete sources mirrored in
  `artifacts/remote/cache_write_contract_sources_20261003/`.

Raw machine evidence: `analysis/stage1_cache_write_contract_cpu_20261003.json`;
analyzer SHA and exact loaded source paths are recorded there. Seven focused
CPU integration tests passed with CUDA hidden and contained temp/cache paths.
These target the captured VLA-Cache-patched environment; generic environments
without that patch skip them explicitly. The pruning test uses the source snapshot
or the installed source with the same required hash, not an ignored-file dependency.

Future launch provenance should also record the loaded transformer/cache/pruning
implementations, not only local adapter and upstream evaluator files. These current
source hashes do not retroactively prove the environment's exact historical state;
do not rewrite old manifests or discard earlier results.

Next implementation remains the shadow ledger and boundary-error measurements in
`analysis/stage1_cache_boundary_shadow_protocol_20261003.md`. This audit is a
correctness prerequisite, not GeoReuse novelty, safe-neural-reuse or speedup evidence.
