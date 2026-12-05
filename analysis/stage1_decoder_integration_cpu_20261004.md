# Decoder Diagnostic Integration CPU Evidence

Completed 4 October 2026, 17:00 KST. No GPU/model/simulator experiment launched
in this integration turn. Production defaults and the immutable specification
remain unchanged. This is an implementation gate, not Stage 1 completion.

## Integration

- Explicit `--decoder-boundary-trace`, default `None`, requires slot tracing and
  official VLA-Cache/cache-epoch with GeoReuse mode off. Disabled execution does
  not import the private reference, clone weights or install decoder hooks.
- The independent prefix is constructed before live observer hooks. Parameters
  and buffers have a 2 GiB cap. Selected-device free CUDA memory must cover the
  prefix plus a declared 1 GiB workspace reserve BEFORE allocation. CPU tests
  exercise this memory guard with a mocked query, not actual GPU allocation.
- Original decoder capture shares the slot controller's episode/query and RGB
  references. Before/after slot snapshots remain explicitly provisional. A
  separate controller commit records success, envelope association, unchanged
  RGB, and committed slot provenance. Failed/mutated/unassociated queries cannot
  become valid replay evidence; partial tensor snapshots are retained.
- Evaluator replay runs only after query/coherence/slot/sensor observers close.
  Global cache-method guards reject active observers. Exclusive tensor-only PT
  and JSONL files distinguish full-fresh unpruned prefix from cache-conditioned
  actual layer input. No action head, full-model reference, transport intervention
  or policy forward is added. Replay failures are retained, not treated as success.
- Evaluator summaries and timing manifests identify the decoder trace. Production
  latency analysis rejects it independently of all other diagnostic flags.

## Validation

Contained server CPU environment: CUDA hidden, one thread, offline, all temporary
and cache writes inside `/rhome/satyam/projects/georeuse-vla`.

- Final full suite: **557 tests + 67 subtests**, 33.89 seconds, exit 0.
- New integration file: 17 cases, including actual pinned tiny eager/SDPA
  decoders, installer-before-hook order, output/cache/counter/RNG equivalence,
  owned file/hash replay, committed/provisional ages, failed queries, mutation,
  unknown envelopes, default/invalid flags and preallocation headroom.
- Scoped Ruff check and local compile passed. New decoder modules/test formatted.
- Initial focused failure (10 failed/73 passed/5 subtests) preserved: serialized
  dataclasses omit the `known` property, and the synthetic action fixture returned
  a gradient tensor instead of the upstream NumPy-style action. Corrected focused
  run passed 83 tests + 5 subtests before the final additional guard/installer tests.
- Initial full run (2 failed/554 passed/67 subtests) preserved: historical source
  verification incorrectly used today's changed evaluator for the 1528 run.
  Added an explicit `--source-archive` option to historical analyzers. Default
  live verification remains strict; archived bytes must match the recorded hash
  and project-relative path. No old runroot, pins or measured reports were changed.
  All 19 archived loaded-source witnesses are now also mirrored on the server.

## Verified Hashes

Local/server files agree:

| Artifact | SHA-256 |
| --- | --- |
| Decoder capture | `4e4a7503cccc28348f232d853a5c0cb5ea7af0de1ae164b21a170cb1c9cc3421` |
| Private reference | `6c263e440aeb35d6654eeab2ec815cd0a5d2e7ab545ad7d302a9a139a340f96c` |
| Slot controller | `73d5a36b87991a1f022ee10a2d5d4052961a0dbdbe31fb838997b24227019dc2` |
| Evaluator | `7e9840be720985d64ce2b231d71522158e4ca88735474a514cf1cdccb491cf06` |
| Integration tests | `dcf001656052dc617ac4891775561b6ea3cd80189a80c7be3865986ecda28478` |
| Final full XML | `a4f6477fc82c40256463766b3b168069713ea598a88efbb7393ee0a663ce38a4` |

Original SHA remains `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

## Remaining Gate

Prepare a distinct guarded decoder-shadow launcher, not a repeated frontend
capture for samples. Actual pretrained BF16/GPU/Flash execution, KV numerical
discrepancies, full-model/action errors and independent quality/net-latency
evaluation remain unmeasured. Next protocol is
`stage1_decoder_numerical_shadow_protocol_20261004.md`. Latest production result
remains **+2.39249 ms overhead**, not speedup. No own active job/test/session.
