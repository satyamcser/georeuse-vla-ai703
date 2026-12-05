"""Project archived inputs into a non-launchable three-condition smoke draft."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from analysis.stage1_actual_policy_gpu_initialization_launch import CACHE_DIRECTORIES, MODEL_MODULES
from analysis.stage1_matched_case_handoff import CONDITIONS, LABELS, RUNS, TIMING
from analysis.stage1_matched_memory import MEMORY_SCOPE
from analysis.stage1_matched_python_book import INITIALIZATION, MODEL_NAME, PROJECT, ROOT, build_book
from baselines.vla_cache.run_libero_full_policy_baseline import MODULES

INIT_SHA256 = "812fc5c92b825cfdd76b0558b50a26f4a7f6ea1ffc6f10676fef12d543c077d7"
INPUT_AUDIT = "analysis/stage1_baseline_real_inputs_20261010.json"
INPUT_AUDIT_SHA256 = "83944d63c926fa761a03b955220fa985b5f197244368b349040d8cebf5523ca2"
NUMPY_SOURCE = str(
    PROJECT / "envs/micromamba/envs/openvla-oft-vla-cache/lib/python3.10/site-packages/numpy/__init__.py"
)
NUMPY_SHA256 = "22cd1535fa14d74ef6f457cca149ffdc80875f460be313b8f895273f78bc402e"
SOURCE_CHECK = "analysis/stage1_matched_draft_lab_source_check_20261201T2012Z.json"
SOURCE_CHECK_SHA256 = "4a7e86f7193c20a04a3b9b3f4fe30af7e131bfcd09ea9351e09070319523b1b2"
# This validates the archived manifest-builder artifacts. Neither comparison
# entrypoint imports it, and the live Python witness independently checks
# every source it actually compiles.
ARCHIVED_MANIFEST_TOOL = str(PROJECT / "repo/georeuse/experiments/baseline_runtime_manifest.py")
# The live import-only check found this bootstrap dependency absent on .80.
OVERLAY_BOOTSTRAP = "analysis/stage1_matched_case_handoff.py"
CASE_SETTINGS = {"env_img_res": 256, "num_steps_wait": 10, "num_open_loop_steps": 8}
WRIST_POLICY = {
    "max_reuse_rate": 0.60,
    "max_transport_rate": 0.60,
    "max_collision_rate": 0.20,
    "max_mean_pixel_displacement_px": 64.0,
    "min_valid_correspondence_rate": 0.50,
}
POLICY_FIELDS = (
    "contract", "runtime_sources", "weight_references", "tokenizer_native_reference",
    "backend_native_reference", "backend_flags", "expected_sources",
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _archived(path, pin):
    raw = (ROOT / path).read_bytes()
    if _sha(raw) != pin:
        raise ValueError(f"Archived project input changed: {path}")
    return json.loads(raw)


def _shared_inputs(reference, audit):
    plan = reference["prepared"]["plan"]
    if audit["checkpoint"] != plan["source"] or audit["libero_config"] != reference["libero_config"]:
        raise ValueError("Pinned checkpoint or LIBERO config no longer matches the accepted reference")
    task = audit["tasks"]["0"]
    states = task["states"]
    if states["selected_indices"][0] != 0:
        raise ValueError("The original task-zero state-zero declaration is required")
    state = states["file"]
    return (
        {name: plan[name] for name in ("source", "source_files")},
        {
            "state_fingerprints": {"0": [states["selected_vectors"][0]]},
            "initial_state_files": {"0": state["path"]},
            "initial_state_file_pins": {state["path"]: state["sha256"]},
            "bddl_pin": task["bddl"],
        },
    )


def _module_pins(book, sources, native, roots):
    modules = set(MODULES) | {"baselines.vla_cache.run_libero_matched_policy"} | {
        row["module"] for kind in ("classes", "endpoints") for row in book[kind].values()
    }
    output = {}
    for module in sorted(modules):
        if module == "tokenizers.tokenizers":
            pin = native["roles"]["tokenizer"]["image_file"]
            output[module] = {name: pin[name] for name in ("path", "sha256")}
            continue
        relative = module.replace(".", "/")
        paths = [
            str(root / name)
            for root in roots
            for name in (relative + ".py", relative + "/__init__.py")
            if str(root / name) in sources
        ]
        if len(paths) != 1:
            raise ValueError(f"One independently declared file required for module {module}: {paths}")
        output[module] = {"path": paths[0], "sha256": sources[paths[0]]}
    return output


def _relocate_paths(value, relocations):
    if type(value) is dict:
        return {
            relocations.get(key, key): _relocate_paths(item, relocations)
            for key, item in value.items()
        }
    if type(value) is list:
        return [_relocate_paths(item, relocations) for item in value]
    if type(value) is str:
        return relocations.get(value, value)
    return value


def build_draft(tag, *, with_overlay=False, observer_control=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,64}", tag):
        raise ValueError("Use a short unique comparison draft name")
    reference = _archived(f"{INITIALIZATION}/gpu_initialization_reference.json", INIT_SHA256)
    audit = _archived(INPUT_AUDIT, INPUT_AUDIT_SHA256)
    checkpoint, inputs = _shared_inputs(reference, audit)
    accepted_copy = Path(reference["checkpoint"])
    accepted_plan = reference["prepared"]["plan"]
    old_cache = Path(reference["run_root"]) / CACHE_DIRECTORIES["HF_MODULES_CACHE"]
    upstream = Path(checkpoint["source"]).parents[1]
    repo = PROJECT / "repo"
    packet = RUNS / (tag + "-packet")
    overlay = packet / "overlay"
    audited_differences = set()
    control_launcher = "analysis/stage1_observer_control_launch.py"
    if with_overlay:
        source_check = _archived(SOURCE_CHECK, SOURCE_CHECK_SHA256)
        audited_differences = (
            source_check["missing"].keys() | source_check["hash_differences"].keys()
        ) - {ARCHIVED_MANIFEST_TOOL}
        audited_differences.add(str(repo / OVERLAY_BOOTSTRAP))
        audited_differences.add(str(repo / "analysis/stage1_observer_control_capture.py"))
        if observer_control:
            audited_differences.add(str(repo / control_launcher))
    shared = {
        "task_suite_name": "libero_spatial", "task_ids": [0], "seed": 7,
        "initial_state_indices": [0], "num_trials_per_task": 1, "episode_records": 1,
        "evaluator_settings": dict(CASE_SETTINGS),
    }
    files = {
        "checkpoint-manifest.json": _json(checkpoint),
        "input-manifest.json": _json(inputs),
        "tokenizer-state.json": reference["tokenizer_state_reference"].encode(),
    }
    if _sha(files["tokenizer-state.json"]) != reference["input_pins"]["tokenizer_state"]:
        raise ValueError("Tokenizer state differs from the accepted independent pin")

    def emit(name, data):
        raw = _json(data)
        files[name] = raw
        return {"path": str(packet / name), "sha256": _sha(raw)}

    arm_names = ("off", "on") if observer_control else LABELS
    cases = {}
    for arm in arm_names:
        label = "cache" if observer_control else arm
        cache, temporal, mode, geo = CONDITIONS[label]
        job = RUNS / f"{tag}-{arm}"
        private = RUNS / f"{tag}-{arm}-private"
        target = private / accepted_copy.name
        evidence = job / "evidence"
        new_cache = job / CACHE_DIRECTORIES["HF_MODULES_CACHE"]
        package = new_cache / "transformers_modules" / MODEL_NAME
        dynamic = {str(new_cache / name / "__init__.py"): _sha(b"") for name in (
            "", "transformers_modules", f"transformers_modules/{MODEL_NAME}",
        )}

        def relocate_paths(mapping, old, new):
            return {
                str(new / Path(path).relative_to(old)) if Path(path).is_relative_to(old) else path: value
                for path, value in mapping.items()
            }

        policy = copy.deepcopy({name: reference[name] for name in POLICY_FIELDS})
        policy["contract"]["fields"]["cfg"]["use_vla_cache"] = cache
        for key in ("runtime_sources", "expected_sources"):
            policy[key] = relocate_paths(policy[key], old_cache, new_cache)
        for name in MODEL_MODULES:
            sha = reference["prepared"]["copied"][name]["sha256"]
            path = str(package / name)
            if any(policy[key].get(path) != sha for key in ("runtime_sources", "expected_sources")):
                raise ValueError("Original dynamic model source would change under relocation")
            dynamic[path] = sha

        book, _ = build_book(package)
        book["sources"].pop(ARCHIVED_MANIFEST_TOOL, None)
        sources = {**policy["expected_sources"], **book["sources"], NUMPY_SOURCE: NUMPY_SHA256}
        worker_paths = (
            "analysis/stage1_actual_policy_gpu_initialization_launch.py",
            OVERLAY_BOOTSTRAP,
            "analysis/stage1_matched_case_worker.py",
            "analysis/stage1_matched_case_inputs.py",
            "analysis/stage1_matched_case_observation.py",
            "analysis/stage1_matched_case_receipt.py",
            "analysis/stage1_matched_gpu_supervisor.py",
            "analysis/stage1_matched_memory.py",
            "analysis/stage1_matched_timing_report.py",
            "baselines/vla_cache/run_libero_matched_policy.py",
        )
        sources.update({str(repo / rel): _sha((ROOT / rel).read_bytes()) for rel in worker_paths})
        if observer_control:
            sources[str(repo / control_launcher)] = _sha((ROOT / control_launcher).read_bytes())
        relocations = {}
        for name in sorted(audited_differences):
            relative = Path(name).relative_to(repo).as_posix()
            raw = (ROOT / relative).read_bytes()
            if _sha(raw) != sources[name]:
                raise ValueError(f"Planned overlay source differs from the packet pin: {name}")
            files["overlay/" + relative] = raw
            relocations[name] = str(overlay / relative)
        setup = {path: sources.get(path, digest) for path, digest in reference["expected_setup_sources"].items()}
        for rel in (
            "analysis/stage1_matched_case_worker.py",
            "baselines/vla_cache/run_libero_matched_connection.py",
            "baselines/vla_cache/run_libero_matched_policy.py",
        ):
            setup[str(repo / rel)] = sources[str(repo / rel)]

        endpoints = book["endpoints"]
        timing_roles = ["run_task", "run_episode", "load_initial_states", "get_action"]
        if geo:
            timing_roles += ["geometry_installer", "temporal_action_factory"]
        query_pins = {
            path: sources[path]
            for path in {endpoints[role]["origin"]["path"] for role in timing_roles}
        }
        entry_pins = {
            path: sources[path] for path in (
                str(repo / "baselines/vla_cache/run_libero_subset_eval.py"),
                str(repo / "baselines/vla_cache/run_libero_private_baseline.py"),
                endpoints["initialize"]["origin"]["path"],
            )
        }
        loader = {
            role: relocate_paths(paths, accepted_copy, target)
            for role, paths in reference["loader_requirements"].items()
        }
        consumption = copy.deepcopy(reference["consumption_reference"])
        consumption["loader_counts"] = {
            role: relocate_paths(paths, accepted_copy, target)
            for role, paths in consumption["loader_counts"].items()
        }
        if any(
            paths.keys() != consumption["loader_counts"][role].keys()
            or any(bounds != [consumption["loader_counts"][role][path]] * 2 for path, bounds in paths.items())
            for role, paths in loader.items()
        ):
            raise ValueError("Rebased loader expectations diverged from independently measured counts")
        case = {
            **shared, "label": label, "use_vla_cache": cache, "temporal_frame_protocol": temporal,
            "georeuse_cache_mode": mode, "defer_geometry_correspondence": geo,
        }
        argv = [
            "--openvla-oft-dir", str(upstream), "--pretrained-checkpoint", str(target),
            "--local-log-dir", str(evidence / "logs"), "--task-suite-name", shared["task_suite_name"],
            "--task-ids", "0", "--num-trials-per-task", "1", "--seed", "7",
            "--use-vla-cache", str(cache).lower(), "--temporal-frame-protocol", temporal,
            "--georeuse-cache-mode", mode, "--env-img-res", "256", "--num-steps-wait", "10",
            "--num-open-loop-steps", "8",
        ]
        if geo:
            case.update(
                geometry_depth_tolerance_m=0.03, kv_transport_start_layer=2, wrist_risk_policy=WRIST_POLICY,
            )
            argv += [
                "--defer-geometry-correspondence", "--vla-cache-geometry-trace", str(evidence / "geometry.jsonl"),
                "--vla-cache-geometry-trace-detail", "none", "--vla-cache-geometry-timing-trace-detail", "none",
                "--kv-transport-trace-detail", "none", "--vla-cache-selection-trace-detail", "none",
                "--geometry-depth-tolerance-m", "0.03", "--kv-transport-start-layer", "2",
            ]
            for key, value in WRIST_POLICY.items():
                argv += ["--wrist-risk-" + key.replace("_", "-"), str(value)]
        private_options = {
            "case": case, "evidence_root": str(evidence),
            "expected_entry_sources": entry_pins, "expected_setup_sources": setup,
            "expected_query_sources": query_pins, "expected_runtime_sources": policy["expected_sources"],
            "expected_init_config": {
                **reference["expected_config"], "use_vla_cache": cache, "num_trials_per_task": 1,
            },
            "initial_state_files": inputs["initial_state_files"], "expected_states": inputs["state_fingerprints"],
            "input_file_pins": {
                **inputs["initial_state_file_pins"],
                inputs["bddl_pin"]["path"]: inputs["bddl_pin"]["sha256"],
                **{str(target / n): item["sha256"] for n, item in accepted_plan["active_files"].items()},
            },
            "model_source_pins": reference["model_source_pins"],
        }
        runtime = {
            "python_reference": emit(f"{arm}/python-reference.json", _relocate_paths(book, relocations)),
            "policy_options": emit(f"{arm}/policy-options.json", _relocate_paths(policy, relocations)),
            "loader_requirements": emit(f"{arm}/loader-requirements.json", loader),
            "consumption_reference": emit(f"{arm}/consumption-reference.json", consumption),
            "tokenizer_state": {"path": str(packet / "tokenizer-state.json"), "sha256": _sha(files["tokenizer-state.json"])},
            "libero_config_seed": reference["libero_config"],
            "libero_config": {
                "path": str(job / CACHE_DIRECTORIES["LIBERO_CONFIG_PATH"] / "config.yaml"),
                "sha256": reference["libero_config"]["sha256"],
            },
            "dynamic_cache_files": dynamic, "preimport_sources": sources,
            "module_files": _module_pins(
                book, sources, reference["tokenizer_native_reference"],
                (Path(NUMPY_SOURCE).parents[1], upstream, repo, new_cache),
            ),
            "upstream_dir": str(upstream),
            "import_paths": [str(upstream), str(repo), str(new_cache),
                             str(PROJECT / "third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01")],
            "runner_argv": argv,
        }
        if with_overlay:
            runtime["source_overlay"] = str(overlay)
            runtime["import_paths"].insert(1, str(overlay))
        cases[arm] = {
            "case": case, "run_root": str(job), "private_checkpoint_root": str(private),
            "query_source_pins_sha256": _sha(_json(_relocate_paths(query_pins, relocations))),
            "expected_private_checkpoint": str(target),
            "private_options": emit(f"{arm}/private-options.json", _relocate_paths(private_options, relocations)),
            "runtime": emit(f"{arm}/runtime.json", _relocate_paths(runtime, relocations)),
        }
    draft = {
        "scope": ("unfrozen official-cache observer control draft" if observer_control
                  else "unfrozen single-pair engineering smoke draft"),
        "gpu_launch_authorized": False, "stage1_exit_certified": False,
        "checkpoint_manifest_sha256": _sha(files["checkpoint-manifest.json"]),
        "input_manifest_sha256": _sha(files["input-manifest.json"]),
        "packet_root": str(packet), "order": list(arm_names), "timing": TIMING, "cases": cases,
        "memory_scope": MEMORY_SCOPE,
        "required_private_copy_bytes": len(arm_names) * accepted_plan["copy_bytes"],
        "pending": ["fresh audited copies", "verified gate ledger", "measured duration and capacity",
                    "physical GPU inventory", "frozen run window and case budgets"],
    }
    if observer_control:
        draft["timing"] = {"capture_cache_query_indices": [0, 1], "timing_claim": False}
        draft["pending"] = ["fresh audited copies", "measured duration and capacity",
                            "physical GPU inventory", "separate guarded control launch and evidence mirror"]
    if with_overlay:
        draft["source_overlay"] = str(overlay)
        draft["overlay_source_files"] = len(audited_differences)
    emit("draft.json", draft)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-overlay", action="store_true")
    parser.add_argument("--observer-control", action="store_true")
    args = parser.parse_args()
    draft_files = build_draft(args.tag, with_overlay=args.with_overlay, observer_control=args.observer_control)
    output = args.output.resolve()
    if output == ROOT or not output.is_relative_to(ROOT):
        raise ValueError("Draft must stay in the project workspace")
    output.mkdir(exist_ok=False)
    for name, raw in draft_files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as sink:
            sink.write(raw)
    manifest = "".join(f"{_sha(raw)}  ./{name}\n" for name, raw in sorted(draft_files.items()))
    with (output / "SHA256SUMS").open("x", encoding="ascii") as sink:
        sink.write(manifest)
