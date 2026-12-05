"""Separate private-setup connection; no GPU CLI or backend certification."""

from __future__ import annotations

import copy
import functools
import inspect
import json
from pathlib import Path

from analysis.stage1_baseline_input_audit import contained, file_pin, identity
from baselines.vla_cache.run_libero_baseline_timing import (
    checked_pins,
    function_pins,
    run_baseline_case,
    validate_options,
    write_json,
)
from georeuse.experiments.baseline_checkpoint_calls import (
    install_checkpoint_calls,
    loader_source_pins,
)
from georeuse.experiments.baseline_checkpoint_layout import (
    MODEL_SOURCES,
    ROOTS,
    checked_source_tree,
    checkpoint_plan,
    setup_effect_report,
)
from georeuse.experiments.baseline_runtime_capture import (
    _inspect_callables,
    _same_bindings,
    callable_source_pins,
    initialization_source_pins,
    install_baseline_runtime_capture,
)


def private_source_pins(upstream, endpoints, runtime_reader, runtime_status=None):
    """Caller records these before hooks; observed setup is not a reference."""
    readers = (runtime_reader,) if runtime_status is None else (runtime_reader, runtime_status)
    return {
        **initialization_source_pins(upstream),
        **loader_source_pins(endpoints),
        **callable_source_pins(
            *readers,
            PrivateSetup,
            checked_consumption_reference,
            validate_consumption,
            checkpoint_plan,
            setup_effect_report,
            run_baseline_case,
        ),
    }


def checked_consumption_reference(reference, requirements, checkpoint):
    """Validate the independently declared loader/installed-state denominator."""
    if type(reference) is not dict or set(reference) != {
        "schema",
        "loader_counts",
        "installed_weights",
    }:
        raise ValueError("Exact checkpoint-consumption reference required")
    if reference["schema"] != "georeuse-checkpoint-consumption-reference-v1":
        raise ValueError("Unsupported checkpoint-consumption reference")
    counts = reference["loader_counts"]
    if type(counts) is not dict or set(counts) != set(requirements):
        raise ValueError("Exact loader-role count reference required")
    for role, paths in requirements.items():
        if type(counts[role]) is not dict or set(counts[role]) != set(paths):
            raise ValueError("Exact private loader-path denominator required")
        for path, bounds in paths.items():
            count = counts[role][path]
            if (
                not Path(path).is_relative_to(checkpoint)
                or type(count) is not int
                or count < 1
                or tuple(bounds) != (count, count)
            ):
                raise ValueError("Exact positive private loader count required")
    installed = reference["installed_weights"]
    fields = {"matched_entries", "bfloat16_bytes", "device"}
    if type(installed) is not dict or set(installed) != {"model", "head", "proprio"}:
        raise ValueError("All installed policy weight roles required")
    for row in installed.values():
        if (
            type(row) is not dict
            or set(row) != fields
            or type(row["matched_entries"]) is not int
            or row["matched_entries"] < 1
            or type(row["bfloat16_bytes"]) is not int
            or row["bfloat16_bytes"] < 1
            or type(row["device"]) is not str
            or not row["device"]
        ):
            raise ValueError("Exact installed weight denominator required")
    return copy.deepcopy(reference)


def validate_consumption(reference, loader, policy, sources):
    """Join loader completion to the exact installed policy observed by one reader."""
    if (
        loader.get("call_associations_valid") is not True
        or loader.get("counts") != reference["loader_counts"]
    ):
        raise ValueError("Actual loader calls differ from consumption reference")
    if (
        type(policy) is not dict
        or policy.get("valid") is not True
        or policy.get("closed") is not False
        or type(policy.get("reads")) is not int
        or policy["reads"] < 1
        or policy.get("source_pins") != sources
    ):
        raise ValueError("Actual full-policy reader status is not evidence-valid")
    components = policy.get("components")
    if type(components) is not dict or set(components) != {
        "runtime",
        "weights",
        "tokenizer",
        "native",
    }:
        raise ValueError("Complete full-policy component status required")
    if any(
        type(component) is not dict
        or component.get("valid") is not True
        or component.get("closed") is not False
        for component in components.values()
    ):
        raise ValueError("A full-policy component is closed or invalid")
    weights = components["weights"]
    if (
        weights.get("installed_weight_bytes_verified") is not True
        or weights.get("matched") != reference["installed_weights"]
    ):
        raise ValueError("Installed policy weights differ from consumption reference")
    if (
        components["runtime"].get("required_python_roles_bound") is not True
        or components["tokenizer"].get("tokenizer_state_verified") is not True
    ):
        raise ValueError("Required runtime/tokenizer bindings are not verified")
    return {
        "schema": reference["schema"],
        "loader_counts": copy.deepcopy(loader["counts"]),
        "installed_weights": copy.deepcopy(weights["matched"]),
        "policy_reader_reads": policy["reads"],
        "checkpoint_consumption_verified": True,
    }


def checked_prepared(prepared, evidence_root):
    if type(prepared) is not dict or prepared.get("valid") is not True:
        raise ValueError("Valid private-copy preparation required")
    plan = prepared["plan"]
    if (
        checkpoint_plan(plan["source"], plan["source_files"], plan["staging_root"], plan["root"])
        != plan
    ):
        raise ValueError("Private preparation plan changed")
    root, checkpoint = Path(plan["root"]), Path(plan["checkpoint"])
    evidence = contained(evidence_root, root)
    for other in (Path(plan["source"]), Path(plan["staging_root"])):
        if evidence == other or evidence.is_relative_to(other) or other.is_relative_to(evidence):
            raise ValueError("Evidence and checkpoint/staging roots must be separate")
    expected = {
        name: {**pin, "path": str(checkpoint / name)} for name, pin in plan["active_files"].items()
    }
    if prepared["copied"] != expected:
        raise ValueError("Private copies differ from independent plan")
    checked_source_tree(plan)
    paths = list(checkpoint.rglob("*"))
    if any(path.is_symlink() for path in paths) or {
        str(path.relative_to(checkpoint)) for path in paths if path.is_file()
    } != set(expected):
        raise ValueError("Private copy membership/symlinks changed before initialization")
    for name, pin in expected.items():
        target, original = checkpoint / name, Path(plan["source"]) / name
        if (
            file_pin(target, root) != pin
            or target.stat().st_nlink != 1
            or (target.stat().st_dev, target.stat().st_ino)
            == (original.stat().st_dev, original.stat().st_ino)
        ):
            raise ValueError("Private copy changed or shares a storage inode")
    return evidence


def checked_model_sources(prepared, pins):
    if type(pins) is not dict or set(pins) != set(MODEL_SOURCES):
        raise ValueError("Independent model-source roles required before hooks")
    for name, pin in pins.items():
        path = Path(pin["path"]).resolve()
        if path.name != name or any(
            path.is_relative_to(Path(prepared["plan"][role])) for role in ("checkpoint", "source")
        ):
            raise ValueError("Model sources must be outside both checkpoints")
        if file_pin(path, prepared["plan"]["root"]) != pin:
            raise ValueError("Model-source content changed before hooks")


def effect_identities(prepared):
    """Cheap reader-side file-effect witness, not an atomic filesystem sandbox."""
    trees = {}
    for role in ("source", "checkpoint"):
        root = Path(prepared["plan"][role])
        paths = list(root.rglob("*"))
        if root.is_symlink() or any(path.is_symlink() for path in paths):
            raise ValueError("Checkpoint/source acquired a symlink")
        trees[role] = {
            str(path.relative_to(root)): (*identity(path.stat()), path.stat().st_nlink)
            for path in paths
            if path.is_file()
        }
    return trees


class PrivateSetup:
    """Guard before original setup, then observe returned roots and loader calls.

    Path checks are not an OS sandbox. The supplied runtime reader must provide
    its own independent role/native/config bindings; this connection does not.
    """

    def __init__(
        self,
        upstream,
        prepared,
        model_sources,
        endpoints,
        requirements,
        runtime_reader,
        expected_sources,
        expected_runtime_sources,
        expected_config,
        evidence_root,
        runtime_status=None,
        consumption_reference=None,
    ):
        if (runtime_status is None) != (consumption_reference is None):
            raise ValueError("Runtime status and consumption reference must be supplied together")
        if (
            not callable(runtime_reader)
            or (runtime_status is not None and not callable(runtime_status))
            or private_source_pins(upstream, endpoints, runtime_reader, runtime_status)
            != expected_sources
        ):
            raise ValueError("Independent private-setup source pins required")
        checked_pins(expected_sources)
        checked_pins(expected_runtime_sources)
        self.root = checked_prepared(prepared, evidence_root)
        checked_model_sources(prepared, model_sources)
        required = {
            "model_family": "openvla",
            "use_wandb": False,
            "load_in_8bit": False,
            "load_in_4bit": False,
        }
        if type(expected_config) is not dict or not required.keys() <= expected_config.keys():
            raise ValueError("Independent initialization config fields required")
        for name, value in expected_config.items():
            if type(name) is not str or type(value) not in (str, int, bool, type(None)):
                raise ValueError("Only explicit scalar initialization fields supported")
        if any(
            type(expected_config[name]) is not type(value) or expected_config[name] != value
            for name, value in required.items()
        ):
            raise ValueError("Unsupported baseline initialization config")
        checkpoint = Path(prepared["plan"]["checkpoint"])
        for paths in requirements.values():
            if any(not Path(path).is_relative_to(checkpoint) for path in paths):
                raise ValueError("Loader requirements must use the private checkpoint")
        self._upstream = upstream
        self._prepared = copy.deepcopy(prepared)
        self._model_sources = copy.deepcopy(model_sources)
        self._reader = runtime_reader
        self._reader_status = runtime_status
        readers = (runtime_reader,) if runtime_status is None else (runtime_reader, runtime_status)
        self._reader_pins = callable_source_pins(*readers)
        self._reader_bindings = _inspect_callables(readers)[1]
        self._runtime_sources = dict(expected_runtime_sources)
        self._config = dict(expected_config)
        self._consumption_reference = (
            None
            if consumption_reference is None
            else checked_consumption_reference(consumption_reference, requirements, checkpoint)
        )
        self._consumption = None
        self._original = upstream.initialize_model
        self._capture = None
        self._loaders = None
        self._active = 0
        self._post = None
        self.closed = False
        self.valid = True
        self.errors = []
        self.reads = 0
        original = self._original

        @functools.wraps(original)
        def guarded(*args, **kwargs):
            if self.closed:
                return original(*args, **kwargs)
            self._active += 1
            try:
                bound = inspect.signature(original).bind(*args, **kwargs)
                bound.apply_defaults()
                self._check_config(bound.arguments["cfg"])
                checked_prepared(self._prepared, self.root)
                return original(*args, **kwargs)
            except BaseException:
                self.valid = False
                raise
            finally:
                self._active -= 1

        self._guard = guarded
        init_sources = {
            **initialization_source_pins(upstream),
            **callable_source_pins(PrivateSetup),
        }
        try:
            upstream.initialize_model = guarded
            self._capture = install_baseline_runtime_capture(
                upstream,
                enabled=True,
                expected_sources=init_sources,
            )
            self._loaders = install_checkpoint_calls(
                endpoints,
                enabled=True,
                requirements=requirements,
                root=prepared["plan"]["root"],
                expected_sources=loader_source_pins(endpoints),
            )
        except BaseException:
            try:
                self.close()
            except BaseException:
                pass  # Preserve the original installation failure, never claim successful cleanup.
            raise

    def _check_config(self, cfg):
        values = vars(cfg)
        if Path(values["pretrained_checkpoint"]).resolve() != Path(
            self._prepared["plan"]["checkpoint"]
        ):
            raise ValueError("Initialization must use the independent private checkpoint")
        for name, expected in self._config.items():
            actual = values.get(name)
            if name not in values or type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"Initialization config mismatch: {name}")

    def sources(self):
        if self.closed or not self.valid or self._active:
            raise ValueError("Private setup is closed/invalid")
        self._active += 1
        try:
            values, cfg = self._capture.initialized()
            roots = self._capture.sources()
            if any(self._runtime_sources.get(path) != digest for path, digest in roots.items()):
                raise ValueError("Independent runtime manifest omits initialized root sources")
            self._check_config(cfg)
            loader_status = self._loaders.validate()
            effects = setup_effect_report(self._prepared, self._model_sources, enabled=True)
            before_reader = effect_identities(self._prepared)
            readers = (
                (self._reader,)
                if self._reader_status is None
                else (self._reader, self._reader_status)
            )
            if callable_source_pins(*readers) != self._reader_pins or not _same_bindings(
                self._reader_bindings, _inspect_callables(readers)[1]
            ):
                raise ValueError("Runtime reader sources changed")
            sources = self._reader(values, cfg)
            if effect_identities(self._prepared) != before_reader:
                raise ValueError("Runtime reader changed checkpoint/source file effects")
            self._check_config(cfg)
            self._capture.sources()
            self._loaders.validate()
            if sources != self._runtime_sources:
                raise ValueError("Actual initialized runtime sources differ")
            checked_pins(sources)
            policy_status = None
            if self._consumption_reference is not None:
                policy_status = self._reader_status()
                self._consumption = validate_consumption(
                    self._consumption_reference, loader_status, policy_status, sources
                )
            self._post = {
                "file_effects": effects,
                "loader_calls": self._loaders.summary(),
                "root_capture": self._capture.summary(),
                "runtime_source_pins": dict(sources),
                "policy_reader_status": policy_status,
                "consumption": copy.deepcopy(self._consumption),
            }
            self.reads += 1
            return dict(sources)
        except BaseException as error:
            self.valid = False
            self.errors.append(f"Post-setup verification failed: {type(error).__name__}: {error}")
            raise
        finally:
            self._active -= 1

    def summary(self):
        return copy.deepcopy(
            {
                "valid": self.valid,
                "closed": self.closed,
                "reads": self.reads,
                "errors": self.errors,
                "post_setup": self._post,
                "root_capture": self._capture.summary() if self._capture is not None else None,
                "loader_calls": self._loaders.summary() if self._loaders is not None else None,
                "scope": "private setup/loader-call/installed-policy connection",
                "checkpoint_consumption_verified": self._consumption is not None and self.valid,
                "full_backend_verified": False,
                "gpu_launch_authorized": False,
                "stage1_exit_certified": False,
            }
        )

    def close(self):
        if self.closed:
            return
        if self._active:
            raise ValueError("Cannot close during original initialization")
        first_error = None
        for controller in (self._loaders, self._capture):
            if controller is not None:
                try:
                    controller.close()
                    if not controller.summary()["valid"]:
                        self.valid = False
                except BaseException as error:
                    self.valid = False
                    self.errors.append(f"Owned cleanup failed: {type(error).__name__}")
                    if first_error is None:
                        first_error = error
        if getattr(self._upstream, "initialize_model", None) is self._guard:
            try:
                self._upstream.initialize_model = self._original
            except BaseException as error:
                self.valid = False
                self.errors.append(f"Guard restoration failed: {type(error).__name__}")
                if first_error is None:
                    first_error = error
        elif getattr(self._upstream, "initialize_model", None) is not self._original:
            self.valid = False
            self.errors.append("Initialization guard ownership changed")
        self.closed = True
        self._reader = None
        self._reader_status = None
        self._reader_bindings = None
        self._upstream = None
        if first_error is not None:
            raise first_error


def run_private_baseline_case(
    runner,
    upstream=None,
    args=None,
    *,
    enabled=False,
    prepared=None,
    model_source_pins=None,
    loader_endpoints=None,
    loader_requirements=None,
    runtime_reader=None,
    runtime_status=None,
    consumption_reference=None,
    expected_setup_sources=None,
    expected_init_config=None,
    allow_georeuse=False,
    **entry_options,
):
    """CPU-tested connection to a supplied reader, not a validated GPU launcher."""
    if enabled is False or enabled is None:
        return runner.main()
    if enabled is not True:
        raise ValueError("Private entry requires explicit boolean opt-in")
    root = Path(entry_options["evidence_root"]).resolve()
    validate_options(args, entry_options["case"], root, allow_georeuse=allow_georeuse)
    if root.exists() or not any(
        root != allowed and root.is_relative_to(allowed) for allowed in ROOTS
    ):
        raise ValueError("Unique authorized evidence root required")
    if Path(args.pretrained_checkpoint).resolve() != Path(prepared["plan"]["checkpoint"]):
        raise ValueError("Entry must use the private checkpoint")
    if "loaded_runtime_sources" in entry_options or "enabled" in entry_options:
        raise ValueError("Private connection owns the runtime callback and opt-in")
    if (
        function_pins(runner.main, upstream.setup_logging, run_private_baseline_case)
        != (entry_options["expected_entry_sources"])
    ):
        raise ValueError("Private entry source pins changed")
    for name, expected in (
        ("use_vla_cache", entry_options["case"]["use_vla_cache"]),
        ("seed", entry_options["case"]["seed"]),
        ("task_suite_name", "libero_spatial"),
        ("num_trials_per_task", entry_options["case"]["num_trials_per_task"]),
    ):
        if (
            type(expected_init_config.get(name)) is not type(expected)
            or expected_init_config[name] != expected
        ):
            raise ValueError("Initialization config must bind the predeclared case")
    controller = PrivateSetup(
        upstream,
        prepared,
        model_source_pins,
        loader_endpoints,
        loader_requirements,
        runtime_reader,
        expected_setup_sources,
        entry_options["expected_runtime_sources"],
        expected_init_config,
        root,
        runtime_status=runtime_status,
        consumption_reference=consumption_reference,
    )
    raised = None
    errors = []
    completed = False
    result = None

    def loaded_runtime_sources():
        sources = controller.sources()
        write_json(root / "private-post-setup.json", controller.summary())
        return sources

    try:
        result = run_baseline_case(
            runner,
            upstream,
            args,
            enabled=True,
            loaded_runtime_sources=loaded_runtime_sources,
            allow_georeuse=allow_georeuse,
            **entry_options,
        )
        completed = result is None or (type(result) is int and result == 0)
        if completed:
            try:
                controller.sources()
            except Exception as error:
                errors.append(f"Final private verification failed: {type(error).__name__}: {error}")
        return result
    except BaseException as error:
        raised = type(error).__name__
        raise
    finally:
        try:
            controller.close()
        except Exception as error:
            errors.append(f"Private cleanup failed: {type(error).__name__}: {error}")
        if root.is_dir():
            entry_status = None
            try:
                entry_status = json.loads((root / "entry-status.json").read_bytes())
            except Exception as error:
                errors.append(f"Entry status unavailable: {type(error).__name__}")
            status = controller.summary()
            status.update(
                {
                    "evaluation_completed": completed,
                    "raised_type": raised,
                    "entry_evidence_valid": entry_status is not None
                    and entry_status.get("evidence_valid") is True,
                    "connection_errors": errors,
                    "connection_evidence_valid": completed
                    and not errors
                    and status["valid"]
                    and status["closed"]
                    and status["reads"] == 2
                    and entry_status is not None
                    and entry_status.get("evidence_valid") is True,
                }
            )
            try:
                write_json(root / "private-entry-status.json", status)
            except Exception:
                if raised is None:
                    raise


if __name__ == "__main__":
    raise SystemExit("Private setup connection has no GPU launch CLI or backend certification")
