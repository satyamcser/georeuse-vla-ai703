"""Separate fail-closed real-policy entry. No execution without --execute.

Readiness records are independent inputs, not certificates created by this
entry. Path checks are not an OS sandbox; the parent owns process-exit/GPU
release verification and sequential matched-condition orchestration.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import hashlib
import importlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
HOSTS = ("81", "79", "68", "80", "82", "28", "62")
END = dt.datetime(2026, 10, 12, 12, 56, 25, tzinfo=dt.timezone.utc).timestamp()
LAUNCH_END = END - 2400
MAX_JSON = 16 * 1024 * 1024
SCOPES = {
    "references": "independent-full-policy-reference-bindings",
    "cpu_validation": "original-runtime-tests-lint-format",
    "staging": "independent-private-copy-hashes-inodes-capacity",
    "duration": "complete-preparation-setup-observation-workload-duration-bound",
    "protocol": "predeclared-distinct-matched-baseline-cells",
    "containment": "preimport-contained-paths-and-file-effect-contract",
}
MODULES = (
    "torch",
    "numpy",
    "tokenizers",
    "tokenizers.tokenizers",
    "transformers.modeling_utils",
    "experiments.robot.openvla_utils",
    "experiments.robot.libero.run_libero_eval",
    "baselines.vla_cache.run_libero_subset_eval",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def contained(path, root=None):
    if root is None:
        root = ROOT
    require(type(path) is str and Path(path).is_absolute(), "Absolute project path required")
    value = Path(path)
    require(
        value == value.resolve() and value != root and value.is_relative_to(root),
        "Canonical contained path required",
    )
    return value


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checked_file(pin):
    require(type(pin) is dict and set(pin) == {"path", "sha256"}, "Explicit file pin required")
    path = contained(pin["path"])
    expected = pin["sha256"]
    require(
        type(expected) is str
        and len(expected) == 64
        and all(c in "0123456789abcdef" for c in expected),
        "Invalid SHA-256",
    )
    before = path.stat()
    require(path.is_file() and digest(path) == expected, "File content pin mismatch")
    after = path.stat()
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "File changed during pin check",
    )
    return path


def unique_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def read_json(pin):
    path = checked_file(pin)
    require(path.stat().st_size <= MAX_JSON, "Bounded JSON input required")
    with path.open("r", encoding="utf-8") as source:
        data = source.read(MAX_JSON + 1)
    require(len(data) <= MAX_JSON, "JSON input grew beyond bounded read")
    result = json.loads(
        data,
        object_pairs_hook=unique_pairs,
        parse_constant=lambda value: require(False, "Nonfinite JSON"),
    )
    checked_file(pin)
    return result


def write_json(path, value):
    with path.open("x") as sink:
        json.dump(value, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")


def validate_readiness(book, now):
    require(
        type(book) is dict and book.get("schema") == "georeuse-full-policy-launch-v1",
        "Independent real-policy launch book required",
    )
    require(
        book.get("evidence_valid") is True and book.get("scope") == "engineering-only",
        "Evidence-valid engineering readiness required",
    )
    declared = book.get("declared_at_epoch")
    require(
        type(declared) in (int, float) and declared <= now, "Prior reference declaration required"
    )
    seconds = book.get("whole_job_upper_bound_seconds")
    require(
        type(seconds) is int
        and 0 < seconds <= 3600
        and now < LAUNCH_END
        and now + seconds + 120 < END,
        "Full job duration/window does not fit",
    )
    require(
        type(book.get("proofs")) is dict and set(book["proofs"]) == set(SCOPES),
        "All required prelaunch evidence records required",
    )
    records = {}
    for role, scope in SCOPES.items():
        record = read_json(book["proofs"][role])
        require(
            type(record) is dict
            and record.get("evidence_valid") is True
            and record.get("scope") == scope
            and record.get("failed_gates") == []
            and record.get("unknown_gates") == []
            and record.get("launch_book_declaration") == declared,
            "Required gate failed/unknown or declaration mismatch: " + role,
        )
        records[role] = record
    require(
        records["duration"].get("whole_job_upper_bound_seconds") == seconds,
        "Duration bound association mismatch",
    )
    duration = records["duration"]
    phases = duration.get("phases")
    require(
        duration.get("bound_basis") == "measured-phase-upper-bounds"
        and type(phases) is dict
        and set(phases)
        == {"preparation", "pin_checks", "setup", "observation", "workload", "cleanup", "mirror"},
        "All measured duration phases required, not query-only extrapolation",
    )
    total = 0
    for name, phase in phases.items():
        require(
            type(phase) is dict
            and type(phase.get("upper_bound_seconds")) is int
            and phase["upper_bound_seconds"] > 0
            and type(phase.get("measurement")) is dict,
            "Measured positive phase upper bound required",
        )
        measurement = read_json(phase["measurement"])
        require(
            measurement.get("evidence_valid") is True
            and measurement.get("scope") == "measured-duration-phase"
            and measurement.get("phase_name") == name
            and type(measurement.get("elapsed_seconds")) in (int, float)
            and 0 < measurement["elapsed_seconds"] <= phase["upper_bound_seconds"],
            "Duration measurement does not substantiate phase bound",
        )
        total += phase["upper_bound_seconds"]
    require(total <= seconds, "Complete phase duration exceeds declared bound")
    cpu = records["cpu_validation"]
    require(
        cpu.get("actual_runtime") is True
        and all(
            type(cpu.get(name)) is dict and cpu[name].get("returncode") == 0
            for name in ("remote_tests", "ruff", "format")
        ),
        "Actual original-runtime tests/lint/format evidence required",
    )
    require(
        cpu.get("launcher_sha256") == digest(Path(__file__).resolve()),
        "CPU validation is stale for this actual launcher source",
    )
    require(book.get("device") == "cuda:0", "One explicitly visible logical GPU required")
    require(
        type(book.get("physical_index")) is int
        and book["physical_index"] >= 0
        and type(book.get("physical_uuid")) is str
        and book["physical_uuid"].startswith("GPU-"),
        "Physical GPU binding required",
    )
    require(
        type(book.get("module_files")) is dict and set(book["module_files"]) == set(MODULES),
        "Required actual import module pins missing",
    )
    require(
        type(book.get("preimport_sources")) is dict and book["preimport_sources"],
        "Complete preimport source book required",
    )
    require(
        type(book.get("import_paths")) is list
        and 1 <= len(book["import_paths"]) <= 8
        and all(type(p) is str for p in book["import_paths"])
        and len(set(book["import_paths"])) == len(book["import_paths"])
        and book.get("upstream_dir") in book["import_paths"]
        and records["containment"].get("import_paths") == book["import_paths"],
        "Independent preimport library search-path association required",
    )
    for path in book["import_paths"]:
        contained(path)
    for path, sha in book["preimport_sources"].items():
        checked_file({"path": path, "sha256": sha})
    for pin in book["module_files"].values():
        require(
            book["preimport_sources"].get(pin["path"]) == pin["sha256"],
            "Import module absent from source book",
        )
    require(
        book["preimport_sources"].get(str(Path(__file__).resolve()))
        == digest(Path(__file__).resolve()),
        "Actual launcher source not pinned",
    )
    require(
        type(book.get("runner_argv")) is list and all(type(v) is str for v in book["runner_argv"]),
        "Explicit original argv required",
    )
    require(book.get("label") in ("full-inference", "cache"), "Matched condition label required")
    for role in (
        "prepared",
        "policy_options",
        "private_options",
        "python_reference",
        "consumption_reference",
    ):
        records[role] = read_json(book[role])
    require(
        records["references"].get("python_reference_sha256") == book["python_reference"]["sha256"],
        "Independent references not bound to pre-initialize Python book",
    )
    require(
        records["references"].get("consumption_reference_sha256")
        == book["consumption_reference"]["sha256"],
        "Independent references not bound to checkpoint-consumption book",
    )
    consumption = records["consumption_reference"]
    require(
        type(consumption) is dict
        and set(consumption) == {"schema", "loader_counts", "installed_weights"}
        and consumption.get("schema") == "georeuse-checkpoint-consumption-reference-v1",
        "Independent checkpoint-consumption reference required",
    )
    python = records["python_reference"]
    require(
        python.get("schema") == "source-declared-preinitialize-python-v1"
        and type(python.get("sources")) is dict
        and python["sources"]
        and all(book["preimport_sources"].get(p) == h for p, h in python["sources"].items()),
        "Python declaration sources absent from independently pinned preimport book",
    )
    require(
        records["private_options"].get("case", {}).get("label") == book["label"],
        "Declared condition association mismatch",
    )
    require(
        records["protocol"].get("physical_uuid") == book["physical_uuid"]
        and records["protocol"].get("cases", {}).get(book["label"])
        == records["private_options"]["case"],
        "Independent protocol/case/GPU mismatch",
    )
    cases = records["protocol"]["cases"]
    require(
        set(cases) == {"full-inference", "cache"}
        and cases["full-inference"].get("use_vla_cache") is False
        and cases["cache"].get("use_vla_cache") is True
        and {
            k: v for k, v in cases["full-inference"].items() if k not in ("label", "use_vla_cache")
        }
        == {k: v for k, v in cases["cache"].items() if k not in ("label", "use_vla_cache")},
        "Exactly two sequential matched full/cache cases required",
    )
    require(
        records["prepared"].get("valid") is True
        and records["staging"].get("prepared_sha256") == book["prepared"]["sha256"],
        "Staging proof not bound to actual preparation",
    )
    if book["label"] == "cache":
        previous = read_json(book["previous_condition"])
        require(
            previous.get("evidence_valid") is True
            and previous.get("own_runner_exited") is True
            and previous.get("gpu_released") is True
            and previous.get("connection_evidence_valid") is True
            and previous.get("label") == "full-inference"
            and previous.get("physical_uuid") == book["physical_uuid"]
            and previous.get("matched_protocol_sha256") == book["proofs"]["protocol"]["sha256"],
            "Independent previous-condition exit/release/match evidence required",
        )
    return records


def validate_inventory(book, now):
    record = read_json(book["inventory"])
    observed = record.get("observed_at_epoch")
    require(
        type(observed) in (int, float) and 0 <= now - observed <= 120,
        "Fresh seven-host inventory required",
    )
    require(
        record.get("ssh_identity") == "/home/satyam/.ssh/mlxp_satyam"
        and type(record.get("hosts")) is dict
        and set(record["hosts"]) == set(HOSTS),
        "All seven nonexcluded hosts and explicit identity required",
    )
    require(
        all(
            type(host) is dict and host.get("read_only") is True and host.get("attempted") is True
            for host in record["hosts"].values()
        ),
        "Every nonexcluded host must have a read-only inventory attempt",
    )
    selected = book.get("host_suffix")
    require(selected in HOSTS, "Nonexcluded selected host required")
    host = record["hosts"][selected]
    require(
        host.get("hostname") == socket.gethostname() and host.get("project_writable") is True,
        "Selected host/project binding mismatch",
    )
    require(
        type(host.get("cpu_cores")) is int
        and host["cpu_cores"] > 0
        and type(host.get("load1")) in (float, int)
        and 0 <= host["load1"] <= 0.75 * host["cpu_cores"]
        and host.get("omp_unset") is True,
        "Inventory CPU readiness failed",
    )
    require(host.get("gpu_uuid") == book["physical_uuid"], "Inventory physical GPU mismatch")
    return record


def device_guard(book, *, allow_self=False):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == str(book["physical_index"])
        and os.environ.get("MUJOCO_EGL_DEVICE_ID") == str(book["physical_index"]),
        "Explicit physical CUDA/EGL visibility required",
    )
    require(
        os.getloadavg()[0] <= 0.75 * len(os.sched_getaffinity(0)), "Immediate CPU load guard failed"
    )

    def query(arguments):
        return subprocess.run(
            ["nvidia-smi", *arguments], check=True, capture_output=True, text=True, timeout=10
        ).stdout

    rows = list(
        csv.reader(
            io.StringIO(
                query(
                    [
                        "-i",
                        str(book["physical_index"]),
                        "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ]
                )
            )
        )
    )
    require(len(rows) == 1 and len(rows[0]) == 5, "Unambiguous physical GPU record required")
    index, uuid, name, free, util = (v.strip() for v in rows[0])
    require(
        index == str(book["physical_index"]) and uuid == book["physical_uuid"],
        "Immediate physical GPU identity changed",
    )
    minimum = 23000 if "RTX 3090" in name else 37000 if "A6000" in name else None
    require(minimum is not None, "Unsupported GPU model")
    apps = list(
        csv.reader(
            io.StringIO(
                query(
                    [
                        "--query-compute-apps=gpu_uuid,pid",
                        "--format=csv,noheader,nounits",
                    ]
                )
            )
        )
    )
    require(all(len(row) == 2 for row in apps), "Malformed compute occupant record")
    occupants = [int(row[1].strip()) for row in apps if row[0].strip() == uuid]
    require(
        not occupants if not allow_self else all(pid == os.getpid() for pid in occupants),
        "Selected GPU has foreign compute occupants",
    )
    if not allow_self:
        require(int(free) >= minimum and int(util) <= 5, "Immediate GPU capacity/idle guard failed")
    return {
        "physical_uuid": uuid,
        "occupants": occupants,
        "free_mib": int(free),
        "utilization_percent": int(util),
        "observed_at_epoch": time.time(),
    }


def configure_environment(job, book):
    require(
        not any(
            name.split(".", 1)[0]
            in {"torch", "numpy", "transformers", "tokenizers", "libero", "robosuite", "matplotlib"}
            for name in sys.modules
        ),
        "Heavy modules imported before containment",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == str(book["physical_index"]),
        "Caller must explicitly bind the physical GPU",
    )
    paths = {
        "TMPDIR": "tmp",
        "PYTHONPYCACHEPREFIX": "cache/pycache",
        "XDG_CACHE_HOME": "cache/xdg",
        "XDG_CONFIG_HOME": "cache/config",
        "HF_HOME": "cache/huggingface",
        "HF_HUB_CACHE": "cache/huggingface/hub",
        "HF_MODULES_CACHE": "cache/huggingface/modules",
        "TRANSFORMERS_CACHE": "cache/huggingface/transformers",
        "MPLCONFIGDIR": "cache/matplotlib",
        "TORCH_HOME": "cache/torch",
    }
    # Original HF local-model imports need their independently prepared source
    # files to exist before PrivateSetup validates the complete source book.
    paths.pop("HF_MODULES_CACHE")
    for name, relative in paths.items():
        path = job / relative
        path.mkdir(parents=True, exist_ok=False)
        os.environ[name] = str(path)
    # Python and tempfile cache startup settings; environment assignment alone
    # does not redirect their already-running interpreter state.
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    sys.dont_write_bytecode = True
    tempfile.tempdir = os.environ["TMPDIR"]
    dynamic = contained(book["dynamic_cache_root"])
    require(
        dynamic.is_dir() and not dynamic.is_relative_to(job) and not job.is_relative_to(dynamic),
        "Separate independently prepared dynamic source cache required",
    )
    require(
        not dynamic.is_relative_to(contained(book["upstream_dir"])),
        "Dynamic cache must not write into pinned upstream",
    )
    dynamic_cache_guard(book)
    os.environ["HF_MODULES_CACHE"] = str(dynamic)
    # LIBERO's prepared config is a pinned input, not generated by its import.
    config = checked_file(book["libero_config"])
    require(config.name == "config.yaml", "Original LIBERO config filename required")
    os.environ["LIBERO_CONFIG_PATH"] = str(config.parent)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID=str(book["physical_index"]),
        WANDB_MODE="disabled",
    )


def dynamic_cache_guard(book):
    dynamic = contained(book["dynamic_cache_root"])
    cache_pins = book["dynamic_cache_files"]
    require(
        type(cache_pins) is dict and cache_pins, "Complete prepared dynamic-cache pins required"
    )
    require(
        {str(p) for p in dynamic.rglob("*") if p.is_file()} == set(cache_pins)
        and not any(p.is_symlink() for p in dynamic.rglob("*")),
        "Dynamic-cache membership changed",
    )
    for path, sha in cache_pins.items():
        require(contained(path).is_relative_to(dynamic), "Dynamic cache file escaped root")
        checked_file({"path": path, "sha256": sha})


def owned_python_wrappers(modules, guarded, originals):
    from baselines.vla_cache.run_libero_private_baseline import PrivateSetup
    from georeuse.experiments.baseline_checkpoint_calls import CheckpointCallCapture
    from georeuse.experiments.baseline_query_timing import BaselineQueryTiming
    from georeuse.experiments.baseline_runtime_capture import BaselineRuntimeCapture

    def nested_codes(function, name):
        return tuple(
            value
            for value in function.__code__.co_consts
            if isinstance(value, type(function.__code__)) and value.co_name == name
        )

    declared = (
        (PrivateSetup, nested_codes(PrivateSetup.__init__, "guarded"), "_guard"),
        (
            BaselineRuntimeCapture,
            nested_codes(BaselineRuntimeCapture.__init__, "observed"),
            "_wrapper",
        ),
        (
            CheckpointCallCapture,
            nested_codes(CheckpointCallCapture._observed, "observed"),
            "_hooks",
        ),
        (BaselineQueryTiming, nested_codes(BaselineQueryTiming.__init__, "wrapped"), "_wrappers"),
    )
    upstream = modules["experiments.robot.libero.run_libero_eval"]
    values = [
        getattr(upstream, name)
        for name in (
            "initialize_model",
            "get_action",
            "run_task",
            "run_episode",
            "load_initial_states",
        )
    ]
    values += [
        modules["transformers.modeling_utils"].load_state_dict,
        modules["experiments.robot.openvla_utils"].load_component_state_dict,
    ]
    wrappers = []
    for value in values:
        seen = set()
        while (
            isinstance(value, type(owned_python_wrappers))
            and "__wrapped__" in vars(value)
            and not any(value is original for original in originals)
        ):
            require(id(value) not in seen and len(seen) < 16, "Owned wrapper chain cycle/budget")
            seen.add(id(value))
            matched = value is guarded
            for cls, codes, field in declared:
                if not any(value.__code__ is code for code in codes):
                    continue
                for cell in value.__closure__ or ():
                    owner = cell.cell_contents
                    if type(owner) is not cls:
                        continue
                    state = vars(owner)
                    require(
                        state.get("closed") is False and state.get("valid") is True,
                        "Owned Python wrapper controller closed/invalid",
                    )
                    binding = state.get(field)
                    if field == "_hooks":
                        matched |= any(
                            hook[3] is value and hook[2] is value.__wrapped__ for hook in binding
                        )
                    elif field == "_wrappers":
                        matched |= any(
                            wrapper is value and state["_originals"][name] is value.__wrapped__
                            for name, wrapper in binding.items()
                        )
                    else:
                        matched |= binding is value and state.get("_original") is value.__wrapped__
            require(matched, "Unowned Python wrapper cannot replace declared export/global")
            wrappers.append(value)
            value = value.__wrapped__
    return tuple(wrappers)


def run_connected(book, records, job):
    from georeuse.experiments.contained_import_logging import (
        contained_robosuite_logging,
        validate_loaded_robosuite_logger,
    )

    cwd, argv, paths = Path.cwd(), sys.argv, list(sys.path)
    reader = python = None
    raised = None
    upstream = original_initialize = guarded_initialize = None
    try:
        upstream_dir = contained(book["upstream_dir"])
        os.chdir(upstream_dir)
        search = [contained(path) for path in book["import_paths"]]
        require(all(path.is_dir() for path in search), "Declared original import directory absent")
        sys.path[:0] = [str(path) for path in search]
        with contained_robosuite_logging(job / "import-logs"):
            modules = {name: importlib.import_module(name) for name in MODULES}
        for name, module in modules.items():
            require(
                str(Path(module.__file__).resolve()) == book["module_files"][name]["path"],
                "Actual loaded module path mismatch: " + name,
            )
            checked_file(book["module_files"][name])
        validate_loaded_robosuite_logger(job / "import-logs")
        dynamic_cache_guard(book)
        checked_file(book["libero_config"])
        from baselines.vla_cache.run_libero_private_baseline import (
            PrivateSetup,
            run_private_baseline_case,
        )
        from georeuse.experiments.baseline_checkpoint_calls import CheckpointCallCapture
        from georeuse.experiments.baseline_full_policy import FullPolicyReader
        from georeuse.experiments.baseline_prismatic_runtime import CLASSES, resolve_roles
        from georeuse.experiments.baseline_python_reference import PythonReferenceWitness
        from georeuse.experiments.baseline_query_timing import BaselineQueryTiming
        from georeuse.experiments.baseline_runtime_capture import BaselineRuntimeCapture

        controllers = {
            "owner_private_setup": PrivateSetup,
            "owner_runtime_capture": BaselineRuntimeCapture,
            "owner_checkpoint_calls": CheckpointCallCapture,
            "owner_query_timing": BaselineQueryTiming,
        }
        require(
            set(CLASSES) | {"cfg"} | set(controllers)
            <= records["python_reference"]["classes"].keys(),
            "All required policy role classes must be declared before initialize",
        )
        python = PythonReferenceWitness(records["python_reference"])
        require(
            all(python.classes.get(k) is v for k, v in controllers.items()),
            "Concrete owned wrapper controller class references required before hooks",
        )
        originals = {
            name: getattr(modules["experiments.robot.libero.run_libero_eval"], export)
            for name, export in (
                ("initialize", "initialize_model"),
                ("get_action", "get_action"),
                ("run_task", "run_task"),
                ("run_episode", "run_episode"),
                ("load_initial_states", "load_initial_states"),
            )
        }
        originals.update(
            model_loader=modules["transformers.modeling_utils"].load_state_dict,
            component_loader=modules["experiments.robot.openvla_utils"].load_component_state_dict,
        )
        originals["owned_wrapper_reader"] = owned_python_wrappers
        require(
            all(python.endpoints.get(k) is v for k, v in originals.items()),
            "Python book must bind original initialize/query/loader exports before owned hooks",
        )

        torch = modules["torch"]
        tokenizer = modules["tokenizers"]
        options = dict(records["policy_options"])
        require(
            not {"torch", "numpy", "tokenizer_bindings", "device", "generated_bindings"}
            & options.keys(),
            "Policy book cannot override actual module/device bindings",
        )
        options["tokenizer_state_reference"] = checked_file(book["tokenizer_state"]).read_text()
        reader = FullPolicyReader(
            **options,
            torch=torch,
            numpy=modules["numpy"],
            device="cuda:0",
            generated_bindings=python.generated_bindings,
            tokenizer_bindings={
                "tokenizer": (
                    tokenizer,
                    "Tokenizer",
                    modules["tokenizers.tokenizers"],
                    ("Tokenizer",),
                )
            },
        )
        runner = modules["baselines.vla_cache.run_libero_subset_eval"]
        upstream = modules["experiments.robot.libero.run_libero_eval"]
        sys.argv = [str(Path(runner.__file__).resolve()), *book["runner_argv"]]
        args = runner.parse_args()
        require(
            Path(args.openvla_oft_dir).resolve() == upstream_dir, "Original runner upstream changed"
        )
        entry = dict(records["private_options"])
        require(
            not {
                "enabled",
                "prepared",
                "runtime_reader",
                "runtime_status",
                "consumption_reference",
                "loader_endpoints",
                "synchronize",
            }
            & entry.keys(),
            "Private book cannot replace owned connection endpoints",
        )
        requirements = entry.pop("loader_requirements")
        endpoints = {
            "model": (modules["transformers.modeling_utils"], "load_state_dict", "checkpoint_file"),
            "components": (
                modules["experiments.robot.openvla_utils"],
                "load_component_state_dict",
                "checkpoint_path",
            ),
        }
        require(set(requirements) == set(endpoints), "Exact original loader roles required")
        requirements = {
            role: {path: tuple(bounds) for path, bounds in files.items()}
            for role, files in requirements.items()
        }
        device_guard(book)

        def guarded_read(values, cfg):
            device_guard(book, allow_self=True)
            dynamic_cache_guard(book)
            checked_file(book["libero_config"])
            roles = resolve_roles(values, cfg, options["contract"])[0]
            wrappers = owned_python_wrappers(modules, guarded_initialize, tuple(originals.values()))
            python.validate(roles, owned_wrappers=wrappers)
            result = reader.read(values, cfg)
            python.validate(
                roles,
                owned_wrappers=owned_python_wrappers(
                    modules, guarded_initialize, tuple(originals.values())
                ),
            )
            return result

        from baselines.vla_cache.run_libero_private_baseline import private_source_pins

        require(
            private_source_pins(upstream, endpoints, guarded_read, reader.summary)
            == entry["expected_setup_sources"],
            "Actual original setup source book changed before launch guard installation",
        )
        original_initialize = upstream.initialize_model

        @functools.wraps(original_initialize)
        def guarded_initialize(*args, **kwargs):
            require(
                time.time() < LAUNCH_END
                and time.time() + book["whole_job_upper_bound_seconds"] + 120 < END,
                "Initialization no longer fits launch/deadline bound",
            )
            validate_inventory(book, time.time())
            device_guard(book)
            python.validate(
                owned_wrappers=owned_python_wrappers(
                    modules, guarded_initialize, tuple(originals.values())
                )
            )
            return original_initialize(*args, **kwargs)

        upstream.initialize_model = guarded_initialize
        write_json(
            job / "pre-initialize.json",
            {
                "pid": os.getpid(),
                "physical_uuid": book["physical_uuid"],
                "stage1_exit_certified": False,
            },
        )
        result = run_private_baseline_case(
            runner,
            upstream,
            args,
            enabled=True,
            prepared=records["prepared"],
            runtime_reader=guarded_read,
            runtime_status=reader.summary,
            consumption_reference=records["consumption_reference"],
            loader_endpoints=endpoints,
            loader_requirements=requirements,
            synchronize=torch.cuda.synchronize,
            **entry,
        )
        if result is None or type(result) is int and result == 0:
            connection = Path(entry["evidence_root"]) / "private-entry-status.json"
            with connection.open() as source:
                require(
                    (status := json.load(source)).get("connection_evidence_valid") is True
                    and status.get("checkpoint_consumption_verified") is True,
                    "Private checkpoint-consumption connection completed with invalid evidence",
                )
        return result
    except BaseException as error:
        raised = error
        raise
    finally:
        cleanup = []
        if guarded_initialize is not None:
            if upstream.initialize_model is guarded_initialize:
                upstream.initialize_model = original_initialize
            else:
                cleanup.append("Initialization guard ownership changed")
                if raised is None:
                    raised = ValueError(cleanup[-1])
        if reader is not None:
            try:
                reader.close()
            except BaseException as error:
                cleanup.append(type(error).__name__)
                if raised is None:
                    raised = error
            try:
                write_json(
                    job / "policy-reader-status.json",
                    {"reader": reader.summary(), "cleanup_errors": cleanup},
                )
            except BaseException as error:
                cleanup.append(type(error).__name__)
                if raised is None:
                    raised = error
        if python is not None:
            try:
                python.close()
                write_json(job / "python-reference-status.json", python.summary())
            except BaseException as error:
                cleanup.append(type(error).__name__)
                if raised is None:
                    raised = error
        os.chdir(cwd)
        sys.argv = argv
        sys.path[:] = paths
        if cleanup and raised is not None and sys.exc_info()[0] is None:
            raise raised


def execute(pin):
    require(time.time() < LAUNCH_END, "No new project launch actions after cutoff")
    book = read_json(pin)
    require(type(book) is dict, "Structured independent launch book required")
    require(os.access(ROOT, os.W_OK), "Writable owned project required")
    job = contained(book["job_root"])
    require(
        job.parent == ROOT / "runs" and not job.exists(),
        "Unique direct owned run root required even for refusal evidence",
    )
    job.mkdir(parents=True, exist_ok=False)
    status = {
        "pid": os.getpid(),
        "physical_uuid": book.get("physical_uuid"),
        "label": book.get("label"),
        "launch_book": pin,
        "completed": False,
        "stage1_exit_certified": False,
        "own_runner_exited": False,
        "gpu_released": False,
    }
    original_error = None
    try:
        records = validate_readiness(book, time.time())
        inventory = validate_inventory(book, time.time())
        condition = contained(records["private_options"]["evidence_root"])
        require(
            condition.is_relative_to(job) and condition != job and not condition.exists(),
            "Separate unique condition evidence required",
        )
        dynamic = contained(book["dynamic_cache_root"])
        require(
            dynamic.parent == ROOT / "runs" and dynamic != job,
            "Independent owned run-root dynamic source cache required",
        )
        for role in ("source", "checkpoint", "staging_root"):
            require(
                not dynamic.is_relative_to(contained(records["prepared"]["plan"][role])),
                "Dynamic cache must not modify source/checkpoint/staging trees",
            )
        write_json(job / "inventory.json", inventory)
        write_json(job / "initial-device.json", device_guard(book))
        configure_environment(job, book)
        # Pin validation may be lengthy; reject stale inventory/time before imports.
        validate_inventory(book, time.time())
        require(
            time.time() < LAUNCH_END
            and time.time() + book["whole_job_upper_bound_seconds"] + 120 < END,
            "Readiness processing exhausted launch/window bound",
        )
        result = run_connected(book, records, job)
        status["completed"] = result is None or type(result) is int and result == 0
        return result
    except BaseException as error:
        original_error = error
        status["raised_type"] = type(error).__name__
        raise
    finally:
        try:
            write_json(job / "launcher-status.json", status)
        except BaseException:
            if original_error is None:
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--launch-book", type=str)
    parser.add_argument("--launch-book-sha256", type=str)
    args = parser.parse_args(argv)
    if not args.execute:
        return 0
    require(
        args.launch_book is not None and args.launch_book_sha256 is not None,
        "Explicit independently pinned launch book required",
    )
    return execute({"path": args.launch_book, "sha256": args.launch_book_sha256})


if __name__ == "__main__":
    raise SystemExit(main())
