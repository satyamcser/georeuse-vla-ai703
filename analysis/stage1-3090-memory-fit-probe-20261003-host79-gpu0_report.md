# RTX 3090 Memory-Fit Probe

Host `user-System-Product-Name`; GPU `0`; UUID `GPU-ca3860ed-7a33-490b-a167-f0874335b440`.

| Case | Success | Runtime min | Peak reserved GiB | Free at end GiB | Warmed median ms |
|---|---:|---:|---:|---:|---:|
| official | 4/4 | 1.84 | 16.56 | 6.25 | 236.96 |
| georeuse | 4/4 | 0.94 | 16.50 | 6.31 | 248.84 |

Total probe runtime: `2.78` minutes.
Projected 12-case full-batch runtime at the same pace: `16.68` minutes.
Maximum PyTorch peak reserved memory: `16.56` GiB.
Minimum final free memory: `6.25` GiB.

Limitations:
- This two-case probe checks runtime and allocator-memory fit only; it is not a full latency or quality comparison.
- PyTorch allocator peaks exclude non-PyTorch allocations such as simulator or driver allocations.
- Full-batch runtime projection assumes the same host/device conditions remain available and uncontended.
