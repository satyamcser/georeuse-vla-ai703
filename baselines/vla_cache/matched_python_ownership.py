"""Share one independent Python witness across the matched comparison hooks."""

from baselines.vla_cache.run_libero_full_policy_baseline import owned_python_wrappers
from baselines.vla_cache.run_libero_subset_eval import CandidateHooks
from georeuse.experiments.baseline_python_reference import PythonReferenceWitness


def validate_python_ownership(witness, modules, initializer_guard, *, candidate_hooks=None, roles=None):
    """Verify original exports, plus exactly the installed and proven wrapper chains.

    The caller supplies the original imported modules and its own initializer
    guard. The candidate scope is available during the pre-initialize and
    pre-prediction phases. Closed or replaced hooks fail their identity checks.
    """
    if type(witness) is not PythonReferenceWitness:
        raise ValueError("Independent Python reference witness required")
    candidate = ()
    if candidate_hooks is not None:
        if type(candidate_hooks) is not CandidateHooks:
            raise ValueError("Actual candidate hook controller required")
        candidate = candidate_hooks.source_bound_wrappers(
            modules["experiments.robot.libero.run_libero_eval"],
            modules["experiments.robot.openvla_utils"],
            witness,
        )
    # The historical verifier walks up to an independently checked endpoint.
    # Candidate hooks qualify only after their real slots, code and complete
    # predecessor chains were checked above. The witness checks the joined path.
    baseline = owned_python_wrappers(
        modules, initializer_guard, (*witness.endpoints.values(), *candidate),
    )
    return witness.validate(roles, owned_wrappers=(*baseline, *candidate))
