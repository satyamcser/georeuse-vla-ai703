# Observation-Only Slot Ledger: CPU Contract Evidence

3 October 2026, renewed19:40:56-22:40:56KST window.

## Implemented

`georeuse/experiments/cache_slot_provenance.py` is a pure metadata engine, with no
tensor ownership or policy/action side effects. It records original computation
query/position, per-layer KV shape/dtype, optional immutable camera/evidence frame
reference, copy history and explicit unknown reasons. Each successful query
commits pending metadata; snapshots expose committed immutable records only.

Unwritten slots retain their original computation age. Verified reconstruction
aliases preserve age; unverified reconstruction/layout changes become unknown.
Completed transports use source snapshots, preserve source frame/age, reject
duplicate destinations and leave unobserved early layers unchanged. Actual append
destinations and crop lengths are explicit, not inferred from position hints.
Failed queries invalidate all observed slots conservatively: a metadata rollback
would not establish a rollback of already-mutated tensors.

Fresh computation age is NOT fresh conditioning, physical coherence, neural
safety or geometry compatibility. A visual source without frame evidence cannot
support a geometry-safe claim. The integration hook must prove actual decoder
writes and alias association; the engine does not infer these from an update call.

## Tests and Actual Cache

- Local15unittest cases passed; server15tests+9subtests passed,ruffpassed.
- `analysis/stage1_slot_ledger_cpu_audit.py` exercised the actual captured patched
  DynamicCache with CPU tensors only. Six stages cover initialization, partial
  per-layer decoder writes, storage-aliasing old-state reconstruction, cyclic and
  repeated-source transport, single-token append/crop, and failure after actual
  partial mutation. All assertions passed. Five stages each match18known slots
  against BOTH key and value tags; the failed stage marks18slots unknown.
- Source pins and raw metadata/tag tables:
  `analysis/stage1_slot_ledger_cpu_20261003.json`. The actual cache source SHA is
  `c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422`.
- CPU tests used CUDA hidden,threads1,offline and project-contained temp/cache.
  Initial lint-only line-length errors were fixed before the audit executed.
- Final fullserverCPU232tests+62subtests passed3.95s; all newfilesruffpassed.
  Immutable original SHA unchanged. Ledger/audit hashes match the rawJSON pins.

## Not Yet Measured

No actual model/cache hook is installed, no GPU or simulator run occurred, and no
real slot-age distribution or neural-state/action error has been measured.
Existing production semantics and measurements remain unchanged. Next: opt-in
hooks with exact pinned reconstruction/decoder context and actual write positions,
then a short observation-only cache-epoch trace after a clean GPU inventory.
