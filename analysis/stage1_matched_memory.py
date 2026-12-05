"""Associate a worker's process-lifetime Torch CUDA allocator peaks."""

from analysis.stage1_baseline_timing_report import integer, require, strict_json
from analysis.stage1_matched_case_handoff import _same_fields

MEMORY_SCOPE = "process-lifetime-torch-cuda-allocator"
MEMORY_FILE = "matched-memory.json"


def validate_memory_record(raw, *, label, protocol_sha256, physical_uuid, runner_pid):
    record = strict_json(raw)
    require(
        type(record) is dict
        and _same_fields(record, {
            "scope": MEMORY_SCOPE, "device": "cuda:0", "label": label,
            "protocol_sha256": protocol_sha256, "physical_uuid": physical_uuid,
            "runner_pid": runner_pid,
        }),
        "Worker CUDA memory record differs from the frozen case identity",
    )
    allocated = record.get("peak_allocated_bytes")
    reserved = record.get("peak_reserved_bytes")
    require(
        integer(allocated, minimum=1) and integer(reserved, minimum=allocated),
        "Invalid worker CUDA allocator peak bytes",
    )
    return record
