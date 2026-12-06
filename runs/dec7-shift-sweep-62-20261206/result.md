# Camera-shift size sweep

**Engineering run, not certification.** One shift per episode after query 1, persisting. Tasks 0/1/2/9, seeds 7/11/13.

Success and Wilson intervals count distinct rollouts: seeds that reproduced a byte-identical rollout are counted once.

| Condition | Arm | Success (all runs) | Distinct episodes | 95% Wilson (distinct) | Primary unsafe at first shifted query | Wrist unsafe | Warmed mean ms |
|---|---|---:|---:|---:|---:|---:|---:|
| no shift | Full inference | 12/12 | 4/4 | 51–100% | - | - | 174.5 |
| no shift | VLA-Cache | 12/12 | 4/4 | 51–100% | 0/1236 (0.0%) | 1218/1218 (100.0%) | 175.8 |
| no shift | GeoReuse | 12/12 | 4/4 | 51–100% | 0/1236 (0.0%) | 1218/1218 (100.0%) | 171.6 |
| 3 cm | Full inference | 12/12 | 4/4 | 51–100% | - | - | 172.1 |
| 3 cm | VLA-Cache | 12/12 | 4/4 | 51–100% | 816/1308 (62.4%) | 1218/1218 (100.0%) | 165.6 |
| 3 cm | GeoReuse | 12/12 | 4/4 | 51–100% | 816/1308 (62.4%) | 1218/1218 (100.0%) | 175.3 |
| 5 cm | Full inference | 12/12 | 4/4 | 51–100% | - | - | 172.8 |
| 5 cm | VLA-Cache | 12/12 | 4/4 | 51–100% | 840/1290 (65.1%) | 1218/1218 (100.0%) | 178.1 |
| 5 cm | GeoReuse | 12/12 | 4/4 | 51–100% | 840/1290 (65.1%) | 1218/1218 (100.0%) | 168.6 |
| 10 cm | Full inference | 12/12 | 4/4 | 51–100% | - | - | 173.0 |
| 10 cm | VLA-Cache | 12/12 | 4/4 | 51–100% | 1149/1149 (100.0%) | 1218/1218 (100.0%) | 187.1 |
| 10 cm | GeoReuse | 12/12 | 4/4 | 51–100% | 1149/1149 (100.0%) | 1218/1218 (100.0%) | 174.6 |
| 20 cm | Full inference | 12/12 | 4/4 | 51–100% | - | - | 172.1 |
| 20 cm | VLA-Cache | 12/12 | 4/4 | 51–100% | 1158/1158 (100.0%) | 1218/1218 (100.0%) | 177.7 |
| 20 cm | GeoReuse | 12/12 | 4/4 | 51–100% | 1158/1158 (100.0%) | 1218/1218 (100.0%) | 179.7 |
| yaw 10° | Full inference | 12/12 | 4/4 | 51–100% | - | - | 175.9 |
| yaw 10° | VLA-Cache | 12/12 | 4/4 | 51–100% | 939/939 (100.0%) | 1218/1218 (100.0%) | 176.7 |
| yaw 10° | GeoReuse | 12/12 | 4/4 | 51–100% | 939/939 (100.0%) | 1218/1218 (100.0%) | 176.3 |

| Pooled | Distinct success | 95% Wilson | Mean of condition means (ms) |
|---|---:|---:|---:|
| full, all conditions | 24/24 | 86–100% | 173.4 |
| full, shifted only | 20/20 | 84–100% | 173.2 |
| official, all conditions | 24/24 | 86–100% | 176.8 |
| official, shifted only | 20/20 | 84–100% | 177.0 |
| georeuse, all conditions | 24/24 | 86–100% | 174.4 |
| georeuse, shifted only | 20/20 | 84–100% | 174.9 |
| all, all conditions | 72/72 | 95–100% | 174.9 |
| all, shifted only | 60/60 | 94–100% | 175.0 |

Latency pairs below are timing repeats of identical rollouts (one per seed), on a host at 1-minute load about 87 on 64 cores.

| Paired by seed | Seeds | Mean ms | Median ms |
|---|---:|---:|---:|
| no shift: official - full | 3 | +1.29 | -4.48 |
| no shift: georeuse - official | 3 | -4.23 | +0.39 |
| no shift: georeuse - full | 3 | -2.94 | -2.64 |
| 3 cm: official - full | 3 | -6.55 | -6.18 |
| 3 cm: georeuse - official | 3 | +9.76 | +2.88 |
| 3 cm: georeuse - full | 3 | +3.20 | -3.31 |
| 5 cm: official - full | 3 | +5.30 | +2.15 |
| 5 cm: georeuse - official | 3 | -9.53 | -6.46 |
| 5 cm: georeuse - full | 3 | -4.23 | -4.31 |
| 10 cm: official - full | 3 | +14.11 | +20.19 |
| 10 cm: georeuse - official | 3 | -12.54 | -16.24 |
| 10 cm: georeuse - full | 3 | +1.57 | -1.56 |
| 20 cm: official - full | 3 | +5.61 | +10.02 |
| 20 cm: georeuse - official | 3 | +2.04 | -0.40 |
| 20 cm: georeuse - full | 3 | +7.65 | +6.91 |
| yaw 10°: official - full | 3 | +0.83 | -0.19 |
| yaw 10°: georeuse - official | 3 | -0.37 | +0.65 |
| yaw 10°: georeuse - full | 3 | +0.46 | -5.64 |
