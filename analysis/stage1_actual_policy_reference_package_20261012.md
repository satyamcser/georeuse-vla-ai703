# Stage 1 Actual-Policy Pre-Load Reference Package

Date:12October2026. Implementation: **1.134**.

The new source-pinned builder consumes exactly three prior independent inputs:
the checkpoint manifest,982-entry main-model BF16 reference and20-entry
component reference. Their SHA-256 values are embedded before derivation. It
produced four pre-load records for the new exclusive planned staging root
`/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-private-20261012-1718`:

- preparation plan:15,939,159,399 active copy bytes;
- loader requirements: four main shards plus action-head and proprio files,
  each declared exactly once;
- consumption reference: model982 entries/15,082,474,368 BF16 bytes,
  head16/302,235,662, proprio4/33,636,352, all declared for `cuda:0`;
- full-policy weight references containing exact names, shapes and saved BF16
  byte digests for all three installed roles.

The output plan round-trips through `checkpoint_plan`; the consumption record
round-trips through `checked_consumption_reference`. Focused local tests passed
3/3 in0.03s and remote tests passed3/3 in0.15s with CUDA hidden and contained
paths. Final no-cache Ruff lint and format checks pass. The first format check
reported one source file requiring formatting; that negative was retained and
the exact formatting-only correction passed the final checks.

Exact hashes:

- builder `e9c64b6e48852476d27abdaed3967a274a9a92b3f8c845845e6d328c47c4ca05`
- tests `df12a7cae99dfee6510bba54839ccbfa56c03d3a29d1e5794fdbc0dfd4737f81`
- plan `4cf5050bf4d301b197a4be48d5abefc1f069c6e65fd37bca6bf0048f9c452c06`
- requirements `4cafa35d48303cdec268fdbaaeb3c2724926382b8fbdb1094b194384e71cdf88`
- consumption `73b31aa9973b35d04443b5aa1f3190969f793684041f1700ff0f24c26683f282`
- weights `9a23d33053349037c9f65f86bcd5ee57d97c06ffda74c2af156d9d54520d3b0e`

This is declaration/derivation only. The planned remote root was confirmed
absent and no owned GeoReuse process was active on host.81 before generation.
No private file was staged, no model imported or initialized, no GPU inspected,
and no inference occurred. Capacity, complete duration, remaining actual
source/native/readiness records and formal acceptance are still required.
Stage1 is not certified.

