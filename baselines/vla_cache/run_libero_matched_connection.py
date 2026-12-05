"""Join the matched evaluator's ownership phases to its private policy reader."""

from __future__ import annotations

import functools
from pathlib import Path
from types import SimpleNamespace

from analysis.stage1_baseline_timing_report import require, strict_json
from baselines.vla_cache.matched_python_ownership import validate_python_ownership
from baselines.vla_cache.run_libero_baseline_timing import write_json
from baselines.vla_cache.run_libero_private_baseline import run_private_baseline_case
from georeuse.experiments.baseline_checkpoint_layout import ROOTS

OWNED_OPTIONS = frozenset({
    "enabled", "allow_georeuse", "candidate_python_validator",
    "runtime_reader", "runtime_status",
})


def run_matched_private_case(
    modules, args, private_options, *, witness, reader, read_roles, guard_initialize, guard_runtime,
):
    """Connect a declared evaluator case inside an already guarded process.

    The supervisor owns launch authorization, module imports, reference
    construction, native/device guards and the two witness objects. This
    function owns only the evaluator hooks and their phase checks.
    """
    require(not (OWNED_OPTIONS & private_options.keys()), "Matched connection owns observer options")
    upstream = modules["experiments.robot.libero.run_libero_eval"]
    runner = modules["baselines.vla_cache.run_libero_subset_eval"]
    georeuse = private_options["case"]["label"] == "georeuse"
    evidence_root = Path(private_options["evidence_root"])
    require(
        evidence_root == evidence_root.resolve() and not evidence_root.exists()
        and any(evidence_root != root and evidence_root.is_relative_to(root) for root in ROOTS),
        "Unique authorized matched evidence root required",
    )
    original = upstream.initialize_model
    require(witness.endpoints.get("initialize") is original, "Original initialize endpoint differs")
    validate_python_ownership(witness, modules, None)
    scope = None
    owned = SimpleNamespace()
    reads = 0
    init_calls = 0
    errors = []
    raised = None

    def bind_hooks(hooks):
        nonlocal scope
        require(
            (scope is None or hooks is scope) and hooks.georeuse is georeuse,
            "Declared hook controller changed",
        )
        scope = hooks
        validate_python_ownership(witness, modules, owned.initialize, candidate_hooks=scope)

    @functools.wraps(original)
    def guarded_initialize(*init_args, **init_kwargs):
        nonlocal init_calls
        require(scope is not None and init_calls == 0, "Exactly one owned initializer required")
        guard_initialize()
        validate_python_ownership(witness, modules, owned.initialize, candidate_hooks=scope)
        init_calls += 1
        return original(*init_args, **init_kwargs)

    def joined_read(values, cfg):
        nonlocal reads
        require(
            init_calls == 1 and reads in (0, 1) and scope is not None
            and bool(scope.names) is (reads == 0),
            "Private reads must bracket the owned evaluator hooks",
        )
        active = scope if reads == 0 else None
        guard_runtime()
        roles = read_roles(values, cfg)
        validate_python_ownership(
            witness, modules, owned.initialize, candidate_hooks=active, roles=roles,
        )
        result = reader.read(values, cfg)
        validate_python_ownership(
            witness, modules, owned.initialize, candidate_hooks=active, roles=roles,
        )
        reads += 1
        return result

    # Keep its reflective identity in the owner without making the function
    # close over itself, which would fail the callable provenance graph.
    owned.initialize = guarded_initialize
    try:
        upstream.initialize_model = guarded_initialize
        result = run_private_baseline_case(
            runner, upstream, args,
            enabled=True, allow_georeuse=georeuse, candidate_python_validator=bind_hooks,
            runtime_reader=joined_read, runtime_status=reader.summary,
            **private_options,
        )
        if result is None or (type(result) is int and result == 0):
            status = strict_json((evidence_root / "private-entry-status.json").read_bytes())
            require(
                init_calls == 1 and reads == 2
                and status.get("connection_evidence_valid") is True
                and status.get("checkpoint_consumption_verified") is True,
                "Matched private policy evidence is incomplete",
            )
        return result
    except BaseException as error:
        raised = error
        raise
    finally:
        if upstream.initialize_model is guarded_initialize:
            upstream.initialize_model = original
        else:
            errors.append("Initializer guard ownership changed")
        try:
            validate_python_ownership(witness, modules, None)
        except Exception as error:  # Preserve the evaluator's original exception.
            errors.append(f"Final Python ownership check failed: {type(error).__name__}: {error}")
        if evidence_root.is_dir():
            try:
                write_json(evidence_root / "matched-ownership-status.json", {
                    "initializer_calls": init_calls,
                    "private_reads_verified": reads,
                    "errors": errors,
                    "raised_type": type(raised).__name__ if raised is not None else None,
                    "python_status": witness.summary(),
                })
            except Exception as error:
                errors.append(f"Ownership evidence write failed: {type(error).__name__}: {error}")
        if errors and raised is None:
            raise ValueError("; ".join(errors))
