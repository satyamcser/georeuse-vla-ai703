"""Standalone probe of a two-launch KV gather/scatter across decoder layers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from itertools import product
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 256


@triton.jit
def transfer(
    addresses, slots, snapshot, element_count,
    HEADS: tl.constexpr, WIDTH: tl.constexpr,
    STRIDE_HEAD: tl.constexpr, STRIDE_TOKEN: tl.constexpr, STRIDE_WIDTH: tl.constexpr,
    WORD_BITS: tl.constexpr, GATHER: tl.constexpr, TILE: tl.constexpr,
):
    tensor_index = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    lane = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = lane < element_count
    token = tl.load(slots + lane // WIDTH, valid, other=0)
    address = tl.load(addresses + tensor_index)
    if WORD_BITS == 16:
        pointer = address.to(tl.pointer_type(tl.int16))
    else:
        pointer = address.to(tl.pointer_type(tl.int32))
    cache_offset = head * STRIDE_HEAD + token * STRIDE_TOKEN + (lane % WIDTH) * STRIDE_WIDTH
    snapshot_offset = tl.program_id(1) * element_count + lane
    if GATHER:
        data = tl.load(pointer + cache_offset, valid, other=0)
        tl.store(snapshot + snapshot_offset, data, valid)
    else:
        data = tl.load(snapshot + snapshot_offset, valid, other=0)
        tl.store(pointer + cache_offset, data, valid)


def batched_copy(keys, values, moves, start):
    """Copy a homogeneous batch-one cache on its owning CUDA stream.

    This isolated candidate accepts contiguous or transposed dense tensors with
    matching strides and independent storage for each key and value tensor.
    Integer loads preserve BF16/FP32 bits, including signed zero and NaN payloads.
    """
    if not 0 <= start <= len(keys) or len(keys) != len(values):
        raise ValueError("Invalid layer layout")
    if not moves or start == len(keys):
        return
    tensors = [*keys[start:], *values[start:]]
    first = tensors[0]
    if (
        first.ndim != 4 or first.shape[0] != 1 or not first.is_cuda
        or first.dtype not in (torch.bfloat16, torch.float32) or not first.numel()
    ):
        raise ValueError("Expected batch-one CUDA BF16 or FP32 tensors")
    stores = set()
    for tensor in tensors:
        if (
            tensor.shape != first.shape or tensor.stride() != first.stride()
            or tensor.device != first.device or tensor.dtype != first.dtype
            or tensor.requires_grad
            or not (tensor.is_contiguous() or tensor.transpose(1, 2).is_contiguous())
        ):
            raise ValueError("Unsupported cache layout")
        address = tensor.untyped_storage().data_ptr()
        if address in stores:
            raise ValueError("Cache storage aliases another active tensor")
        stores.add(address)
    _, heads, seq, width = first.shape
    source, target = zip(*moves, strict=True)
    if len(set(target)) != len(target) or any(
        not 0 <= slot < seq for slot in (*source, *target)
    ):
        raise ValueError("Invalid token indices")
    addresses = torch.tensor([t.data_ptr() for t in tensors], device=first.device)
    source_ids = torch.tensor(source, device=first.device, dtype=torch.int32)
    target_ids = torch.tensor(target, device=first.device, dtype=torch.int32)
    element_count = len(moves) * width
    word_bits, scratch_dtype = (
        (16, torch.int16) if first.dtype == torch.bfloat16 else (32, torch.int32)
    )
    snapshot = torch.empty(
        (len(tensors), heads, element_count), device=first.device, dtype=scratch_dtype
    )
    launch = transfer[(triton.cdiv(element_count, BLOCK), len(tensors) * heads)]
    meta = (heads, width, *first.stride()[1:], word_bits)
    launch(addresses, source_ids, snapshot, element_count, *meta, True, BLOCK)
    launch(addresses, target_ids, snapshot, element_count, *meta, False, BLOCK)


def compile_matrix():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    compiled = []
    layouts = {"contiguous": (605 * 128, 128), "token_major": (128, 32 * 128)}
    for arch, (signature_type, word_bits), gather, layout in product(
        (75, 80, 86), (("i16", 16), ("i32", 32)), (True, False), layouts
    ):
        head_stride, token_stride = layouts[layout]
        constants = {
            "HEADS": 32, "WIDTH": 128,
            "STRIDE_HEAD": head_stride, "STRIDE_TOKEN": token_stride, "STRIDE_WIDTH": 1,
            "WORD_BITS": word_bits, "GATHER": gather, "TILE": BLOCK,
        }
        signature = {
            "addresses": "*i64", "slots": "*i32", "snapshot": "*" + signature_type,
            "element_count": "i32", **dict.fromkeys(constants, "constexpr"),
        }
        kernel = triton.compile(
            ASTSource(transfer, signature, constexprs=constants),
            target=GPUTarget("cuda", arch, 32),
        )
        compiled.append({
            "target": f"sm{arch}", "word": signature_type, "gather": gather, "layout": layout,
            "cubin_sha256": hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
        })
    return compiled


def make_cache(shape, layers, dtype, strided):
    def tensor():
        base = (shape[0], shape[2], shape[1], shape[3]) if strided else shape
        word, bits = (torch.int16, 16) if dtype == torch.bfloat16 else (torch.int32, 32)
        bound = 1 << (bits - 1)
        value = torch.randint(-bound, bound, base, device="cuda", dtype=word).view(dtype)
        return value.transpose(1, 2) if strided else value

    return [tensor() for _ in range(layers)], [tensor() for _ in range(layers)]


def reference_copy(keys, values, moves, start):
    from types import SimpleNamespace

    from georeuse.cache import CacheTokenMove, apply_dynamic_cache_token_transport

    apply_dynamic_cache_token_transport(
        SimpleNamespace(key_cache=keys, value_cache=values),
        (CacheTokenMove(*move) for move in moves),
        start_layer_idx=start,
    )


def check_outputs():
    cases = 0
    patterns = (
        (),
        ((1, 5),),
        ((1, 2), (2, 1), (1, 4)),
        tuple((index, (index + 1) % 17) for index in range(17)),
    )
    for dtype, word in ((torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
        for strided in (False, True):
            for moves in patterns:
                for start in (0, 2, 4):
                    keys, values = make_cache((1, 4, 20, 32), 4, dtype, strided)
                    expected_k, expected_v = [t.clone() for t in keys], [t.clone() for t in values]
                    reference_copy(expected_k, expected_v, moves, start)
                    batched_copy(keys, values, moves, start)
                    for expected, actual in zip(
                        (*expected_k, *expected_v), (*keys, *values), strict=True
                    ):
                        if not torch.equal(expected.view(word), actual.view(word)):
                            raise ValueError(
                                f"KV differs for {dtype}, strided={strided}, "
                                f"moves={len(moves)}, start_layer={start}"
                            )
                    cases += 1
    return cases


def check_gpu(uuid, *, before_cuda=False):
    def query(*options):
        return subprocess.check_output(
            ("nvidia-smi", *options, "--format=csv,noheader,nounits"),
            text=True,
            timeout=10,
        ).splitlines()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or not uuid.startswith("GPU-"):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the exact approved GPU UUID")
    cores = len(os.sched_getaffinity(0))
    if os.getloadavg()[0] > 0.75 * cores:
        raise RuntimeError("Host CPU load crossed the approved limit")
    devices = query("-i", uuid, "--query-gpu=uuid,memory.free,utilization.gpu")
    if len(devices) != 1:
        raise RuntimeError("Expected one GPU in the inventory")
    observed, free_mib, utilization = [field.strip() for field in devices[0].split(",")]
    if observed != uuid or (before_cuda and (int(free_mib) < 2048 or int(utilization) > 5)):
        raise RuntimeError("GPU identity or idle capacity changed")
    for row in query("--query-compute-apps=gpu_uuid,pid"):
        if not row.strip() or row.strip() == "No running processes found":
            continue
        device, pid = [field.strip() for field in row.split(",")]
        if device == uuid and (before_cuda or pid != str(os.getpid())):
            raise RuntimeError("Selected GPU has a foreign compute process")


def measure(uuid):
    check_gpu(uuid, before_cuda=True)
    cases = check_outputs()
    rows = []
    for count in (1, 8, 48, 128):
        check_gpu(uuid)
        references = make_cache((1, 32, 605, 128), 32, torch.bfloat16, False)
        candidates = make_cache((1, 32, 605, 128), 32, torch.bfloat16, False)
        moves = tuple((index, (index + 1) % (count + 1)) for index in range(count))
        operations = ((reference_copy, references), (batched_copy, candidates))
        samples = [[], []]
        for iteration in range(40):
            for condition in ((0, 1) if iteration % 2 == 0 else (1, 0)):
                operation, cache = operations[condition]
                torch.cuda.synchronize()
                start = time.perf_counter()
                operation(*cache, moves, 2)
                torch.cuda.synchronize()
                if iteration >= 10:
                    samples[condition].append(1000.0 * (time.perf_counter() - start))
        rows.append({
            "moves": count, "reference_ms": samples[0], "batched_ms": samples[1],
            "median_paired_delta_ms": statistics.median(
                new - old for old, new in zip(*samples, strict=True)
            ),
        })
        check_gpu(uuid)
    return {"gpu": torch.cuda.get_device_name(), "exact_cases": cases, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "gpu"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "runs"):
        parser.error("Output must be under the project runs directory")
    with args.output.open("x") as result:
        report = {
            "mode": args.mode, "torch": torch.__version__, "triton": triton.__version__,
            "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        try:
            if args.mode == "gpu" and args.gpu_uuid is None:
                raise ValueError("GPU mode requires --gpu-uuid")
            report["results"] = (
                compile_matrix() if args.mode == "compile" else measure(args.gpu_uuid)
            )
            report["status"] = "complete"
        except Exception as error:
            report.update(status="failed", error=repr(error))
            raise
        finally:
            json.dump(report, result, indent=2)
            result.write("\n")


if __name__ == "__main__":
    main()
