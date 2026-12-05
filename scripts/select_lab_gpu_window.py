#!/usr/bin/env python3
"""Summarize read-only lab inventory into GeoReuse launch candidates."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field

DEFAULT_EXCLUDED_HOSTS = {"143.248.201.66"}
PROBE_HOST = "143.248.201.80"
PROBE_GPU_INDEX = 0
PROBE_FREE_MIB = 23_000
FULL_FREE_MIB = 37_000
MAX_UTILIZATION = 5
MAX_LOAD_FRACTION = 0.75


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    utilization: int


@dataclass(frozen=True)
class Process:
    gpu_uuid: str
    pid: str
    name: str
    used_mib: int


@dataclass
class HostInventory:
    host: str
    ssh_failed: bool = False
    cpu_cores: int | None = None
    load1: float | None = None
    writable: bool = False
    gpus: list[Gpu] = field(default_factory=list)
    processes: list[Process] = field(default_factory=list)

    def processes_for(self, gpu: Gpu) -> list[Process]:
        return [process for process in self.processes if process.gpu_uuid == gpu.uuid]

    @property
    def load_gate(self) -> float | None:
        if self.cpu_cores is None:
            return None
        return self.cpu_cores * MAX_LOAD_FRACTION


def parse_inventory(text: str) -> list[HostInventory]:
    hosts: list[HostInventory] = []
    current: HostInventory | None = None
    table: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = re.match(r"^===== .+@([0-9.]+) =====$", line)
        if match:
            current = HostInventory(match.group(1))
            hosts.append(current)
            table = None
            continue
        if current is None or not line:
            continue
        if line.startswith("SSH_FAILED"):
            current.ssh_failed = True
            table = None
            continue
        if line.startswith("CPU_CORES "):
            value = line.split(maxsplit=1)[1]
            current.cpu_cores = int(value) if value.isdigit() else None
            continue
        if line.startswith("LOAD "):
            parts = line.split()
            current.load1 = float(parts[1]) if len(parts) > 1 else None
            continue
        if line.startswith("PROJECT "):
            current.writable = "PROJECT_OK_WRITABLE" in line
            continue
        if line == "GPU_TABLE":
            table = "gpu"
            continue
        if line == "GPU_PROCESSES":
            table = "process"
            continue
        if table == "gpu" and "," in line and "NO_NVIDIA_SMI" not in line:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 8 and parts[0].isdigit():
                current.gpus.append(
                    Gpu(
                        index=int(parts[0]),
                        uuid=parts[1],
                        name=parts[2],
                        total_mib=int(parts[3]),
                        used_mib=int(parts[4]),
                        free_mib=int(parts[5]),
                        utilization=int(parts[6]),
                    )
                )
            continue
        if table == "process" and "," in line:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 4:
                current.processes.append(
                    Process(parts[0], parts[1], parts[2], int(parts[3]))
                )

    return hosts


def host_blockers(host: HostInventory, excluded_hosts: set[str]) -> list[str]:
    blockers: list[str] = []
    if host.host in excluded_hosts:
        blockers.append("host excluded")
    if host.ssh_failed:
        blockers.append("ssh failed")
    if not host.writable:
        blockers.append("project not writable")
    if host.load1 is None or host.load_gate is None:
        blockers.append("unknown cpu load")
    elif host.load1 > host.load_gate:
        blockers.append(f"cpu load {host.load1:.2f}>{host.load_gate:.2f}")
    return blockers


def gpu_blockers(
    host: HostInventory,
    gpu: Gpu,
    *,
    minimum_free_mib: int,
    require_name: str | None = None,
) -> list[str]:
    blockers: list[str] = []
    if require_name and require_name not in gpu.name:
        blockers.append(f"not {require_name}")
    if gpu.free_mib < minimum_free_mib:
        blockers.append(f"free {gpu.free_mib}<{minimum_free_mib} MiB")
    if gpu.utilization > MAX_UTILIZATION:
        blockers.append(f"util {gpu.utilization}>{MAX_UTILIZATION}%")
    occupants = host.processes_for(gpu)
    if occupants:
        blockers.append(f"{len(occupants)} resident process(es)")
    return blockers


def full_candidates(hosts: Iterable[HostInventory], excluded_hosts: set[str]) -> list[str]:
    rows: list[str] = []
    for host in hosts:
        base_blockers = host_blockers(host, excluded_hosts)
        for gpu in host.gpus:
            blockers = [
                *base_blockers,
                *gpu_blockers(host, gpu, minimum_free_mib=FULL_FREE_MIB, require_name="A6000"),
            ]
            if not blockers:
                rows.append(
                    f"FULL_OK {host.host} GPU {gpu.index} {gpu.name} "
                    f"free={gpu.free_mib}MiB util={gpu.utilization}%"
                )
    return rows


def probe_candidates(hosts: Iterable[HostInventory], excluded_hosts: set[str]) -> list[str]:
    rows: list[str] = []
    for host in hosts:
        if host.host != PROBE_HOST:
            continue
        base_blockers = host_blockers(host, excluded_hosts)
        for gpu in host.gpus:
            if gpu.index != PROBE_GPU_INDEX:
                continue
            blockers = [
                *base_blockers,
                *gpu_blockers(
                    host, gpu, minimum_free_mib=PROBE_FREE_MIB, require_name="RTX 3090",
                ),
            ]
            if blockers:
                rows.append(
                    f"PROBE_BLOCKED {host.host} GPU {gpu.index}: " + "; ".join(blockers)
                )
            else:
                rows.append(
                    f"PROBE_OK {host.host} GPU {gpu.index} {gpu.name} "
                    f"free={gpu.free_mib}MiB util={gpu.utilization}%"
                )
    return rows


def best_blockers(hosts: Iterable[HostInventory], excluded_hosts: set[str]) -> list[str]:
    rows: list[str] = []
    for host in hosts:
        base_blockers = host_blockers(host, excluded_hosts)
        for gpu in host.gpus:
            if "A6000" not in gpu.name and not (host.host == PROBE_HOST and gpu.index == 0):
                continue
            minimum = (
                PROBE_FREE_MIB if host.host == PROBE_HOST and gpu.index == 0 else FULL_FREE_MIB
            )
            blockers = [*base_blockers, *gpu_blockers(host, gpu, minimum_free_mib=minimum)]
            rows.append(
                f"BLOCKED {host.host} GPU {gpu.index} {gpu.name} "
                f"free={gpu.free_mib}MiB util={gpu.utilization}%: "
                + "; ".join(blockers or ["passes generic checks"])
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-excluded-hosts", action="store_true")
    args = parser.parse_args(argv)

    excluded_hosts = set() if args.include_excluded_hosts else DEFAULT_EXCLUDED_HOSTS
    hosts = parse_inventory(sys.stdin.read())
    probe = probe_candidates(hosts, excluded_hosts)
    full = full_candidates(hosts, excluded_hosts)

    for row in [*probe, *full]:
        print(row)
    if not any(row.endswith("_OK") or "_OK " in row for row in [*probe, *full]):
        print("NO_LAUNCH_WINDOW")
        for row in best_blockers(hosts, excluded_hosts):
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
