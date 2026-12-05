import unittest

from scripts.select_lab_gpu_window import (
    DEFAULT_EXCLUDED_HOSTS,
    full_candidates,
    parse_inventory,
    probe_candidates,
)


def inventory_text() -> str:
    return """
===== satyam@143.248.201.80 =====
HOST user-System-Product-Name
USER satyam
CPU_CORES 36
LOAD 10.00 10.00 10.00 1/100 123
PROJECT PROJECT_OK_WRITABLE
GPU_TABLE
0, GPU-probe, NVIDIA GeForce RTX 3090, 24576, 24, 24000, 0, 40
GPU_PROCESSES

===== satyam@143.248.201.28 =====
HOST user-ESC8000A-E11
USER satyam
CPU_CORES 64
LOAD 20.00 20.00 20.00 1/100 123
PROJECT PROJECT_OK_WRITABLE
GPU_TABLE
0, GPU-busy-a6000, NVIDIA RTX A6000, 49140, 24, 48527, 0, 35
1, GPU-free-a6000, NVIDIA RTX A6000, 49140, 24, 48527, 0, 35
GPU_PROCESSES
GPU-busy-a6000, 42, /rhome/michael/env/bin/python, 260

===== satyam@143.248.201.66 =====
HOST user-ESC8000A-E12
USER satyam
CPU_CORES 64
LOAD 10.00 10.00 10.00 1/100 123
PROJECT PROJECT_OK_WRITABLE
GPU_TABLE
4, GPU-excluded, NVIDIA RTX A6000, 49140, 24, 48527, 0, 35
GPU_PROCESSES
"""


class LabGpuWindowSelectionTests(unittest.TestCase):
    def test_probe_candidate_requires_empty_80_gpu0(self):
        hosts = parse_inventory(inventory_text())
        self.assertEqual(
            probe_candidates(hosts, DEFAULT_EXCLUDED_HOSTS),
            [
                "PROBE_OK 143.248.201.80 GPU 0 NVIDIA GeForce RTX 3090 "
                "free=24000MiB util=0%"
            ],
        )

    def test_full_candidate_blocks_resident_process_and_excluded_host(self):
        hosts = parse_inventory(inventory_text())
        self.assertEqual(
            full_candidates(hosts, DEFAULT_EXCLUDED_HOSTS),
            [
                "FULL_OK 143.248.201.28 GPU 1 NVIDIA RTX A6000 "
                "free=48527MiB util=0%"
            ],
        )
        self.assertIn(
            "FULL_OK 143.248.201.66",
            "\n".join(full_candidates(hosts, set())),
        )

    def test_cpu_overload_blocks_otherwise_clean_gpu(self):
        text = inventory_text().replace("LOAD 20.00 20.00 20.00", "LOAD 90.00 20.00 20.00")
        hosts = parse_inventory(text)
        self.assertEqual(full_candidates(hosts, DEFAULT_EXCLUDED_HOSTS), [])


if __name__ == "__main__":
    unittest.main()
