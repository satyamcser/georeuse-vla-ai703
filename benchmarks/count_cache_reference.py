"""Scanning-count ablation; this is a semantic reference, not an archived revision."""

from __future__ import annotations

import ast
import copy
import inspect
from dataclasses import dataclass
from typing import Any

from georeuse.transport import geometric_plan
from georeuse.transport.geometric_plan import TokenTransportDecision, TransportAction


@dataclass(frozen=True)
class ScanningTransportPlan:
    source_token_count: int
    candidate_count: int
    decisions: tuple[TokenTransportDecision, ...]

    @property
    def same_token_reuse_count(self) -> int:
        return sum(d.action == TransportAction.SAME_TOKEN_REUSE for d in self.decisions)

    @property
    def transported_token_count(self) -> int:
        return sum(d.action == TransportAction.TRANSPORT for d in self.decisions)

    @property
    def collision_recompute_count(self) -> int:
        return sum(d.action == TransportAction.COLLISION_RECOMPUTE for d in self.decisions)

    @property
    def recompute_count(self) -> int:
        return sum(
            d.action in (TransportAction.RECOMPUTE, TransportAction.COLLISION_RECOMPUTE)
            for d in self.decisions
        )

    @property
    def reusable_count(self) -> int:
        return sum(d.reusable for d in self.decisions)

    @property
    def reuse_rate(self) -> float:
        return self.reusable_count / self.candidate_count if self.candidate_count else 0.0

    @property
    def transport_rate(self) -> float:
        return self.transported_token_count / self.candidate_count if self.candidate_count else 0.0

    @property
    def recompute_rate(self) -> float:
        return self.recompute_count / self.candidate_count if self.candidate_count else 0.0


def scanning_builder() -> Any:
    """Keep the production builder AST except for count accumulation/construction."""
    tree = ast.parse(inspect.getsource(geometric_plan.build_georeuse_transport_plan))
    function = copy.deepcopy(tree.body[0])
    if not isinstance(function, ast.FunctionDef):
        raise RuntimeError("Expected the transport-plan builder function")
    count_assignments = [
        node for node in function.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "counts" for target in node.targets)
    ]
    if len(count_assignments) != 1:
        raise RuntimeError("Production builder changed; review the scanning ablation")
    function.body.remove(count_assignments[0])
    result = function.body[-1]
    if not isinstance(result, ast.Return) or not isinstance(result.value, ast.Call):
        raise RuntimeError("Expected the transport-plan constructor return")
    result.value.keywords = [
        keyword for keyword in result.value.keywords
        if keyword.arg in {"source_token_count", "candidate_count", "decisions"}
    ]
    if len(result.value.keywords) != 3:
        raise RuntimeError("Expected three shared transport-plan fields")
    namespace = dict(geometric_plan.__dict__)
    namespace["GeoReuseTransportPlan"] = ScanningTransportPlan
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, "<scanning-count-ablation>", "exec"), namespace)
    return namespace[function.name]


def install_scanning_reference() -> None:
    """Install only in a dedicated benchmark/evaluation process before rollout."""
    import georeuse.transport as transport
    from georeuse.experiments import vla_cache_geometry_join

    builder = scanning_builder()
    geometric_plan.build_georeuse_transport_plan = builder
    transport.build_georeuse_transport_plan = builder
    vla_cache_geometry_join.build_georeuse_transport_plan = builder
