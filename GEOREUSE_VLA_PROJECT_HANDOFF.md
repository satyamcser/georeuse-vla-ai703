# GeoReuse-VLA project handoff

Prepared 5 December 2026 for continuation in a new workspace. The latest verified experiment records in this handoff are from 2 December 2026. Paths without a leading slash are relative to the original project root, `/home/satyam/Documents/AI.703`. Lab inventory and free-space figures below are historical.

## Where to start

**The next live experiment is the bounded observer-off/on control on a qualified RTX A6000.** Both private checkpoint copies were prepared and independently audited. Neither arm ran. The matched full-inference / official VLA-Cache / optimized GeoReuse comparison is still gated. The last verified engineering ledger has five passes and three unknowns. No project-owned job was running at the last recorded check, and the original Codex heartbeat is paused.

Read these in order:

1. [Latest launch, results and delivery handoff](analysis/georeuse_observer_control_launch_handoff_20261202T0553Z.md)
2. [Latest engineering gate ledger](analysis/stage1_gate_ledger_20261201T1225Z.json) and [verified observer launch input pins](artifacts/cpu/stage1-observer-control-verified-launch-inputs-20261202T1152Z.json)
3. [Matched comparison protocol](analysis/review_upgrade_experiment_protocol_20261130.md) and [corrected matched packet](analysis/georeuse_matched_bootstrap_handoff_20261201T2310Z.md)
4. [Final research specification](GeoReuse-VLA_Final_Research_Specification.md), [implementation specification](GeoReuse-VLA_Working_Implementation_Specification.md), and [historical project context](context.md). The README’s phase label predates the later experiments.

## Research question and implementation

GeoReuse-VLA asks whether calibrated 3D correspondence is a better address for reusing visual computation across robot control queries. A static world patch can move to a different image token when the camera moves. VLA-Cache gives the primary comparison through its upstream static visual selection and layer-adaptive KV reuse. GeoReuse tries to identify corresponding physical locations, decide whether cached state is still usable, and transport eligible KV entries to their current token destinations. Reuse is valuable only if the resulting policy preserves task quality and saves time after capture, correspondence, checks, and copies.

The implemented lane uses OpenVLA-OFT 7B on LIBERO-Spatial with primary and wrist cameras. It covers calibrated projection and crop-to-token registration, visibility/depth checks, collision handling, cache provenance and reset epochs, KV transport, and dynamic wrist-risk fallback. Broad multi-backbone, multi-simulator, real-robot, and frontier experiments are research scope for later work. The runtime is narrower than the original proposed world-addressed cache and its planned ablations.

| Area | Starting point |
| --- | --- |
| Geometry, renderer conventions, metric depth and token coordinates | [`georeuse/geometry/projection.py`](georeuse/geometry/projection.py), [`georeuse/adapters/libero.py`](georeuse/adapters/libero.py), [`georeuse/experiments/calibrated_model_registration.py`](georeuse/experiments/calibrated_model_registration.py), [`georeuse/experiments/model_pixel_registration.py`](georeuse/experiments/model_pixel_registration.py) |
| Selection, correspondence scheduling, and failure handling | [`georeuse/experiments/vla_cache_rollout_geometry.py`](georeuse/experiments/vla_cache_rollout_geometry.py), [`georeuse/transport/geometric_plan.py`](georeuse/transport/geometric_plan.py), [`georeuse/policy/wrist_risk.py`](georeuse/policy/wrist_risk.py) |
| KV copy and runtime evidence | [`georeuse/cache/kv_transport.py`](georeuse/cache/kv_transport.py), `georeuse/experiments/cache_slot_*.py`, `georeuse/experiments/decoder_boundary_capture.py` |
| Evaluation and guarded live entry points | [`baselines/vla_cache/run_libero_subset_eval.py`](baselines/vla_cache/run_libero_subset_eval.py), [`baselines/vla_cache/run_libero_paired_profile.py`](baselines/vla_cache/run_libero_paired_profile.py), [`baselines/vla_cache/run_libero_matched_policy.py`](baselines/vla_cache/run_libero_matched_policy.py), [`analysis/stage1_observer_control_launch.py`](analysis/stage1_observer_control_launch.py), [`analysis/stage1_matched_gpu_supervisor.py`](analysis/stage1_matched_gpu_supervisor.py) |
| Environment, task settings, and source versions | [`configs/`](configs/), [`envs/`](envs/), [`third_party/manifest.yaml`](third_party/manifest.yaml), [`tests/`](tests/) |

**Frame contract.** Equal simulation time alone failed to establish exact RGB-D lineage. On the real sensor-origin diagnostic, model RGB and raw normalized depth came from earlier observable invocations, and converted metric-depth lineage was incomplete. The 192-sample substitute check failed. Keep the verified forced refresh and depth conversion, bind both cameras to the model-query/cache epoch, preserve crop/orientation and cache slot lineage, and keep established behavior on missing, ambiguous, or reset-crossing inputs. An opt-in deferred correspondence path still captures and stores both frames, then computes a stream when selection requests it. Keep the eager fallback for unsupported or observed paths.

**Cache contract.** Moves use a source snapshot before destination writes so cycles and repeated sources remain correct. Preserve tensor layout, dtype, untouched layers, reset/cache provenance, and distinction between staged and applied moves. The two-kernel copy and the CPU freshness ranking are isolated experiments. The wrist shadow evidence measured value vectors only. It does not establish correctness of moved RoPE keys or changed policy actions.

## Verified results and limits

| Study | Verified result | Interpretation |
| --- | --- | --- |
| Stage 0 reproduction and camera perturbation | Bounded official OpenVLA-OFT/VLA-Cache subset recorded 12/12 successes. At 3 and 5 cm camera shift, only about 39% of the official visual static-patch selection was geometry-safe at the same token. | Premise validation on the tested scene, before attention filtering in the direct patch probe. [Stage 0 report](analysis/STAGE0_REFINEMENT_REPORT_20260929.md) |
| Early wrist-risk rollouts | Unguarded transport variants recorded 27/30 and failed task 9. Guarded variants recovered 30/30 on the recorded suite. | Keep the failures and fallback behavior. The older runs are different comparisons from the later production pair. [Risk and task-9 study](analysis/stage1_kv_dynamic_wrist_risk_20261001.md) |
| Historical paired production profile | Same GPU, tasks 0/1/2/9, seeds 7/11/13, two timing repeats. Official and GeoReuse each succeeded 24/24. Matched mean warmed `get_action` latency was 205.97 vs 208.36 ms, **GeoReuse +2.39 ms/query**. Pooled warmed p95 was 234.78 vs 229.30 ms, with 252 vs 258 queries. | Two-arm cache-epoch evidence, with three seed blocks and dependent timing repeats. It contains neither the new optimization nor a paired full-inference arm. [Paired report](analysis/stage1_paired_cache_epoch_production_20261003_report.md) |
| Geometry prep | Saved replay preserved 18 decisions and moves. Eager and deferred both made 18 correspondence calls on the actual schedule. Deferral helped synthetic schedules with omitted selections. Isolated packing saved ~0.025 ms/query, and fixed-camera projection memoization saved ~0.015 ms/query in CPU probes. | Default-off deferral and isolated micro-optimizations. The historical instrumented capture and join buckets were 3.85 and 2.04 ms/query. Buckets overlap and were measured with different instrumentation from production. [Deferral](analysis/georeuse_geometry_handoff_20261201.md) · [Packing](analysis/georeuse_geometry_packing_handoff_20261201T0906Z.md) · [Overhead](analysis/stage1_paired_overhead_breakdown_20261003.md) |
| Batched KV copy | Lab RTX 3090 retry passed 48 exact checks. Local RTX 2080 Ti sweep passed all 26 configurations and 1,664 paired timings. At 30 active layers and 27 moves, contiguous BF16 copy fell from 0.547 to 0.194 ms median, 2.82×. Two one-layer cases slowed down. | Copy component includes staging, allocation, and synchronization. Historical staged-move demand was 24/258 warmed queries, giving modeled savings of 0.031 ms/query, about 1.3% of the historical gap. No policy speedup follows from this model. [Lab probe](analysis/georeuse_geometry_kv_handoff_20261201T0939Z.md) · [Local sweep](runs/georeuse-local-2080ti-scaling-20261202T124007Z/result.json) |
| Wrist-value shadow | 17 of 27 selected moved values improved, 10 worsened. Mean relative L2 fell from 0.939 to 0.896, and the largest paired regression was +0.575. | One saved query. [Raw shadow result](runs/georeuse-local-2080ti-scaling-20261202T124007Z/wrist-value-shadow.json) |
| Equal-budget VLA-Cache comparator | At 603 retained layer-2 primary slots per arm over nine queries, freshness ranking reduced mean V error 30.2% and mean K error 31.2%. Age-only and geometry plus age selected the same slots. | Offline diagnostic on one archived episode that motivated the rule. The static primary camera provided no incremental geometry effect. [Frozen protocol](analysis/georeuse_equal_budget_vla_cache_protocol_20261202.md) · [Result](runs/georeuse-equal-budget-vla-cache-20261202T1537Z/result.json) |
| Wrist DIS-FAST comparator | GeoReuse mapped 1.50× faster on the CPU, 0.920 vs 1.384 ms/query. DIS had lower mean value error, 0.8534 vs 0.8627, and fewer fallbacks, 211 vs 1,464, across 2,304 targets from nine pairs. | Captured and calibrated inputs are present before timing. DIS takes RGB and GeoReuse uses metric depth and poses. All pairs come from the same episode. [Frozen protocol](analysis/georeuse_wrist_dis_protocol_20261202.md) · [Result](runs/georeuse-wrist-dis-20261202T1541Z/result.json) |

The latest technical report, summary, animated deck, and speaker notes are the `Comparator` versions. Earlier `Expanded` and `Local_2080Ti` versions are preserved.

- [Technical report](output/report/GeoReuse_VLA_Comparator_Technical_Report.docx) and [summary with raw results](output/report/GeoReuse_VLA_Comparator_Summary.md)
- [Animated PowerPoint](output/final_exam/GeoReuse_VLA_Comparator_Presentation.pptx) and [speaker notes](output/final_exam/GeoReuse_VLA_Comparator_Speaker_Notes.md)

All 60 focused CPU tests passed in the last follow-up. The seven-page report and twelve-slide deck rendered in LibreOffice, and the historical eight-second replay decoded and played in local verification. The clip uses saved query frames from an older run. The comparisons above establish bounded component results. A new matched end-to-end improvement, general state-of-the-art superiority, and formal Stage 1 certification remain unverified.

## GPU access from the workstation

The original bootstrap used VS Code Remote SSH to `satyam@143.248.201.62` on port 22. The later lab workflow used the existing SSH key by path and pinned host keys. The original workstation has `/home/satyam/.ssh/mlxp_satyam` with mode 600. On another workstation use your authorized login setup and independently verified host fingerprints. Keep credentials outside the project.

The lab inventory allowlist is **143.248.201.81, .79, .68, .80, .82, .28, and .62**. **Never contact .66 for this project.** Lab access and run permissions are separate from a machine appearing idle. Verify the current authorization and fair-use rules when moving to another account or host.

Read-only inventory from the original project root:

```bash
GEOREUSE_SSH_KEY=/home/satyam/.ssh/mlxp_satyam bash scripts/inventory_lab_hosts_safe.sh
```

Inspect the raw output for CPU count, one-minute load, project writability, complete GPU table and complete compute-process table. The safe inventory script and the older `select_lab_gpu_window.py` expect different output schemas. Use the safe output as a human checklist and use the guarded runner's required inventory format for a launch record. A timeout or a failed process-table read gives an unknown device, not an idle device.

Example read-only SSH check on the staging host, using the original workstation key:

```bash
ssh -p 22 -i /home/satyam/.ssh/mlxp_satyam \
  -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes \
  -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=6 \
  satyam@143.248.201.80 'hostname; nproc; cat /proc/loadavg; nvidia-smi'
```

### Admission checklist

- Identify the physical GPU UUID and recheck it immediately before launch and between arms or cases. Pin it via the guarded runner and `CUDA_VISIBLE_DEVICES`. A physical GPU index can map to CUDA device 0 inside the child.
- Require a writable project, no compute occupants on that GPU, utilization at most 5%, and one-minute host load at most 75% of actual cores. Preserve other users’ work.
- The **current observer-control launcher accepts RTX A6000 with at least 37,000 MiB free**. The matched supervisor accepts the qualified A6000 lane or an RTX 3090 with at least 23,000 MiB free **and measured fit for the exact device and matched case**. The earlier 3090 initialization and copy-only results do not qualify another model case. The RTX 2080 Ti is a local component-testing device here, with historical UUID `GPU-462b295d-e88e-0579-5e61-d7bb86eaa3b8`.
- Use unique run, cache, temp and configuration roots under the project path. Use the existing pinned software and checkpoint. CPU prep should be offline, CUDA-hidden and single-threaded. Keep shared-storage writes contained and avoid destructive cleanup. Record supervisor and child PIDs, outputs, exit codes, GPU release, and local/remote hash equality.
- The 2 December inventory repeatedly saw idle A6000s on `.62` behind excessive CPU load, busy or overloaded `.28` devices, no exact-case fit certification for apparently free 3090s on `.79`, and intermittent `.82` SSH failures. Run a fresh inventory before using any of these observations.

### ABI alternate access

The prior one-off check used SSH alias `abi-4gpu`, configured as `irteam@localhost` port `26969` through an existing tunnel, reaching `abi-4gpu-0`. The workstation alias resolves to `~/.ssh/mlxp_satyam`. Use explicit strict host-key and key-only options on this path too. Last observed all four H200s had compute occupants. The pod lacked the canonical `/rhome` mount, pinned interpreter, and staged packet. H200 is outside the current launcher's declared device class. A future ABI experiment would require explicit host access, an approved persistent path, a verified environment and checkpoint, a free device window, and a separately verified launcher/protocol for that lane. See the [ABI checks](analysis/georeuse_observer_control_launch_handoff_20261202T0553Z.md).

## Server paths and pins

Canonical lab root is **`/rhome/satyam/projects/georeuse-vla`**. Relative paths in this table are under that lab root. The shared tree was verified on the relevant hosts in the recorded checks. Recheck mount, permissions and hashes when selecting a new host.

| What | Server path under lab root |
| --- | --- |
| Shared source checkout | `repo/` |
| Historical pinned VLA-Cache checkout | `third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/` |
| OpenVLA-OFT evaluator tree in the pinned checkout | `third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/` |
| Shared checkpoint source | `third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial/` |
| Canonical interpreter | `envs/micromamba/envs/openvla-oft-vla-cache/bin/python3.10`, Python 3.10.21 in the preflight. Its SHA-256 is `b944cc0c2b0aed840dd0c62fd76c0c2b48ee02a064379b50116404e6cc65f75a`. Use the canonical file rather than the older `bin/python` symlink in the guarded launcher. |
| LIBERO task assets and initial states | `third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/{bddl_files,init_files}/libero_spatial/`. Exact BDDL, initial-state file, and state fingerprint are in the observer packet's `input-manifest.json`. |
| Historical default storage | `data/`, `checkpoints/`, `runs/`, `logs/`, `artifacts/`, `tmp/`, `.libero/`, `cache/{huggingface,torch,triton,cuda,xdg,pycache}/`. Guarded jobs use their own contained runtime roots. |
| Staged observer-control source packet | `runs/stage1-observer-control-draft-20261202T0553Z-packet/` with `draft.json`, `input-manifest.json`, `checkpoint-manifest.json`, and `overlay/analysis/stage1_observer_control_launch.py`. 35 payload files matched the local [packet](artifacts/cpu/stage1-observer-control-draft-20261202T0553Z/). |
| Separate private control copies | `runs/stage1-observer-control-draft-20261202T0553Z-off-private/` and `runs/stage1-observer-control-draft-20261202T0553Z-on-private/`. Each contains the `openvla-7b-oft-finetuned-libero-spatial` private checkpoint and a `preparation-status.json`. Bind each to its own integrity receipt. |
| Successful prep and integrity receipts | `runs/stage1-observer-control-cpu-prep-20261202T1056Z-v2/{off-integrity.json,on-integrity.json}`, host `.80`, PID `2114468`, exit 0. The earlier prep PID `2114094` exited 1 before weights were read or copied. |
| Corrected matched engineering draft packet | `runs/stage1-comparison-draft-20261201T2310Z-packet/`. 39 payloads verified, early imports checked with CUDA hidden, and live launch refused under the open gates. [Local packet](artifacts/cpu/stage1-comparison-draft-20261201T2310Z/) |
| Accepted initialization-only witness | `runs/stage1-policy-gpu-init-20261201T1220Z/`, host `.80`, launcher PID `1770788`, runner PID `1770800`, exit 0, GPU release verified. It made zero inference and zero `get_action` calls. [Local mirror](artifacts/remote/stage1-policy-gpu-init-20261201T1220Z/) |
| Spent initialization checkpoint | `runs/stage1-actual-policy-private-20261201T1212Z/openvla-7b-oft-finetuned-libero-spatial/`. Upstream created the expected `config.json.back.20261201_212331`. Preserve the write evidence and use fresh audited copies for any future live witness. |
| Historical paired rollout and saved boundary | `runs/stage1-paired-cache-epoch-production-20261003-host81-gpu1-1652/` and `runs/stage1-decoder-boundary-20261004-host81-gpu1-1710/`. Local mirrors under `artifacts/remote/` have the same run names. |

Related pins are OpenVLA-OFT `e4287e94541f459edc4feabc4e181f537cd569a8` and robosuite `fbee5844ff5632f5b5698e204ec5357ca50be0df` (LIBERO-compatible 1.4.0). Environment locks and source references are in [`envs/locks/`](envs/locks/), the [Stage 0 reproduction record](baselines/vla_cache/STAGE0_BASELINE_REPRODUCTION_PLAN.md), and the dated packets. Follow the packet's sources when an older README or bootstrap path differs. The existing setup/sync scripts are for provisioning or controlled transfers. The existing lab setup is already provisioned. Inspect `scripts/fetch_results.sh` for the mirror workflow and compare hashes against the original run's manifest.

## Exact resume sequence

1. **Reconcile existing state.** Check the latest handoff, the named run roots and exact recorded process ownership before creating anything. Staged overlays intentionally contain sources missing from the shared checkout. Verify the packet's `SHA256SUMS`, source and worker pins, the canonical interpreter and input files on the selected host. Keep the shared checkout and checkpoint source intact. The older lab witness copy is spent.
2. **Recheck storage, time and both control arms.** Bind the off/on copies and their separate preparation and integrity receipts. Each copy used 25 active files totaling 15,939,159,399 bytes from a 268-file source audit. Check current disk bytes, quotas, inodes, headroom and a bounded deadline. A 4 KiB reflink probe failed on the shared mount. Budget two full copies for the control and three for a later matched smoke if retained together (79,695,796,995 bytes before runtime overhead). [Resource handoff](analysis/georeuse_stage1_resource_handoff_20261202T0011Z.md)
3. **Run the observer control once the current launcher and device gates are met.** This is one official VLA-Cache episode per arm, LIBERO-Spatial task 0, seed 7 and initial state 0 on the same A6000 UUID. Use faithful upstream temporal behavior. The launcher takes `--protocol`, `--protocol-sha256`, `--launch`, and `--launch-sha256`. The [verified input record](artifacts/cpu/stage1-observer-control-verified-launch-inputs-20261202T1152Z.json) is for binding fresh inputs, not a launch file. Freeze the host, inventory, device, deadline, per-arm budget, headroom and protocol hash. Run off first, mirror verified off evidence and confirm release, then refresh inventory and run on with the receipt. Compare action bytes, prepared RGB and proprioception, cache association, predictor/static-token counts, cold/warm (queries 0/1) K/V/attention hashes, outcome and cleanup. The control evaluates query-level noninterference. It produces no latency or quality claim.
4. **Reassess the eight gates.** Gates 1, 2, 3, 5, and 7 passed in the initialization-only ledger (actual sources/config, private bytes/installed consumption, processor/tokenizer/backend setup, file effects, and exit/mirror). Gates **4, 6, and 8** remain unknown (query-level noninterference/ownership, staging and end-to-end duration, and a frozen matched protocol). The control alone cannot clear all three. Preserve negative results and update the ledger only with verified evidence.
5. **Then run the matched comparison if admissible.** Freeze task order, seeds, initial states, checkpoint, GPU UUID, timing boundary, warmup, synchronization, flags and instrumentation, and outcome accounting before results. Compare full inference, faithful official VLA-Cache, and optimized GeoReuse sequentially on the same physical GPU. The corrected draft is a one-case engineering smoke. The larger protocol calls for three seeds × four tasks × two paired repeats per condition. Keep those evidence scopes separate. Report success denominators, warmed `get_action` p50/p95 and paired deltas, memory, failures, and uncertainty. Include capture, geometry, checks and copy overhead. Preserve the temporal-mode labels when comparing against older cache-epoch results. The authoritative acceptance contract for formal Stage 1 certification is still missing.
6. **If the lab is unavailable, keep the next CPU study independent.** The measured copy demand limits end-to-end gains from copy optimization alone. A useful follow-up is to validate the exact capture/geometry integration or test the freshness rule on a new pinned episode with the reuse budget fixed before results. Keep the wrist error and coverage trade-off visible. Avoid retuning work against the single archived comparator episode or rerunning successful microbenchmarks unchanged.

## Moving to a new local project

Start with this file and transfer the actual source tree, not only a Git clone. The original directory had no committed `HEAD` at handoff, and `artifacts/`, `runs/`, `data/`, `checkpoints/`, and `logs/` are generally ignored by Git. The handoff assumes the original files are available through the old workspace or a copy. Preserve the old workspace and the following minimum portable set.

| What to copy | Why |
| --- | --- |
| Root specs and `context.md`, plus `georeuse/`, `analysis/`, `baselines/`, `benchmarks/`, `configs/`, `experiments/`, `infra/REMOTE_SETUP.md`, `infra/server.env.example`, `scripts/`, `tests/`, `envs/`, `third_party/manifest.yaml`, and `pyproject.toml` | Code, dependencies, configuration, provenance and plans |
| Dated `artifacts/cpu/stage1-observer-control-*` and `artifacts/cpu/stage1-comparison-draft-20261201T2310Z` | Current draft overlays, plans, pins and receipts |
| `artifacts/remote/stage1-decoder-boundary-20261004-host81-gpu1-1710`, `stage1-joint-frame-feature-20261004-host81-gpu1-1528`, `stage1-renderer-ray-20261004-host81-gpu1-1453`, `stage1-paired-cache-epoch-production-20261003-host81-gpu1-1652` and their matching source archives | Model-query and geometry replays, decoder oracle, renderer registration and raw paired baseline |
| `artifacts/remote/stage1-policy-gpu-init-20261201T1220Z` and `stage1-observer-control-cpu-prep-20261202T1056Z-v2` | Last accepted live initialization and successful observer prep evidence |
| `runs/georeuse-local-2080ti-*`, `runs/georeuse-equal-budget-vla-cache-20261202T1537Z`, `runs/georeuse-wrist-dis-20261202T1541Z`, `output/report/`, `output/final_exam/` | Recent component results, hashes and final material |

Skip regenerated runtime caches, virtual environments, bytecode and secrets when copying the tree. Inspect the actual file list first, since several archives and checkpoint bytes are large. For continuity, preserve hard-coded paths in evidence, such as `local_root` in [the decoder manifest](analysis/stage1_decoder_evidence_verified_20261010.json). If the project moves, keep the original evidence location accessible or add a documented path override to the readers and verify hashes against the unchanged manifest. The paths inside guarded **remote** packets and runtime plans remain under the canonical lab root. Change and re-audit them only in a new packet if the remote root changes.

### Local CPU checks and replays

The source-level package environment is described in [`envs/README.md`](envs/README.md). The replay runtime available on the original workstation is `/home/satyam/miniforge3/envs/torch-gpu/bin/python`. The DIS run used OpenCV 5.0.0; the other saved replays depend on Torch and NumPy and check pinned evidence bytes. Keep the workstation analysis environment and lab inference environment separate. Use a Python with pytest and Torch installed for the focused tests.

```bash
cd /home/satyam/Documents/AI.703
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q -p no:cacheprovider \
  tests/test_cache_kv_transport.py \
  tests/test_vla_cache_rollout_geometry.py \
  tests/test_libero_correspondence.py
```

On the original machine where `torch-gpu` lacked pytest, the recorded successful workaround appended the workstation pytest installation directory to that interpreter's `sys.path`. For fresh local results use distinct run names because the analyzers create output files exclusively.

```bash
cd /home/satyam/Documents/AI.703
run="runs/georeuse-cpu-replay-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
py=/home/satyam/miniforge3/envs/torch-gpu/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

"$py" -m analysis.georeuse_equal_budget_vla_cache "$run/equal-budget.json"
"$py" -m analysis.georeuse_wrist_dis "$run/wrist-dis.json"
```

The old heartbeat ID is `georeuse-geometry-optimization-and-lab-validation`. It is paused. Give the new session this handoff and the old workspace path, then resume the observer-control readiness step if the new session has lab access. A context transfer does not start a GPU job.

---

**Final status (16 December 2026).** The project is complete. Final results, report figures and demos: https://satyamcser.github.io/georeuse-vla-results/ (see also the top-level `README.md`).
