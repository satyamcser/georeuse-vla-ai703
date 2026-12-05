import io
import json
import unittest

import numpy as np

from baselines.vla_cache.run_libero_paired_profile import QueryTimingRecorder, cuda_memory_summary
from benchmarks.count_cache_reference import scanning_builder
from georeuse.geometry import TokenCorrespondence
from georeuse.transport.geometric_plan import build_georeuse_transport_plan


class CountCacheEquivalenceTests(unittest.TestCase):
    def test_candidates_collisions_invalid_and_disabled_transport(self):
        reference = scanning_builder()
        for size in (0, 4, 128, 256):
            source = np.arange(size, dtype=np.int64)
            target = (source + 1) % max(1, size)
            if size >= 4:
                target[:3] = 0
                target[-1] = -1
            valid = target >= 0
            correspondence = TokenCorrespondence(
                source, target, np.zeros((size, 2)), np.zeros((size, 2)),
                np.zeros((size, 3)), valid,
            )
            for transport in (True, False):
                for collisions in (True, False):
                    for candidates in (None, (), tuple(range(0, size, 2))):
                        with self.subTest(size=size, transport=transport, collisions=collisions):
                            kwargs = dict(
                                candidate_source_tokens=candidates, allow_transport=transport,
                                drop_target_collisions=collisions,
                            )
                            cached = build_georeuse_transport_plan(correspondence, **kwargs)
                            scan = reference(correspondence, **kwargs)
                            self.assertEqual(cached.decisions, scan.decisions)
                            for attribute in (
                                "same_token_reuse_count", "transported_token_count",
                                "collision_recompute_count", "recompute_count", "reusable_count",
                                "reuse_rate", "transport_rate", "recompute_rate",
                            ):
                                self.assertEqual(
                                    getattr(cached, attribute), getattr(scan, attribute)
                                )


class QueryTimingTests(unittest.TestCase):
    def test_memory_summary_keeps_completion_and_allocator_scope(self):
        class FakeCuda:
            def is_initialized(self):
                return True

            def mem_get_info(self):
                return 5_000, 24_000

            def max_memory_allocated(self):
                return 18_000

            def max_memory_reserved(self):
                return 19_000

        row = cuda_memory_summary(FakeCuda(), completed=False, elapsed_seconds=12.5)
        self.assertFalse(row["completed"])
        self.assertEqual(row["runner_elapsed_seconds"], 12.5)
        self.assertEqual(row["peak_reserved_bytes"], 19_000)
        self.assertEqual(row["free_bytes_at_end"], 5_000)
        self.assertEqual(row["total_bytes"], 24_000)

    def test_records_warmup_and_full_action_without_record_io(self):
        sink = io.StringIO()
        ticks = iter(range(0, 20_000_000, 1_000_000))
        synchronization_calls = []
        recorder = QueryTimingRecorder(
            sink, lambda: synchronization_calls.append(True), clock=lambda: next(ticks),
        )
        wrapped = recorder.wrap(lambda value: value + 1)
        recorder.start_task(0)
        for _ in range(4):
            self.assertEqual(wrapped(4), 5)
        recorder.start_task(9)
        for _ in range(3):
            wrapped(4)
        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([row["excluded_warmup"] for row in rows],
                         [True, True, True, False, True, True, False])
        self.assertEqual([row["elapsed_ms"] for row in rows], [1.0] * 7)
        self.assertEqual(rows[-1]["task_id"], 9)
        self.assertEqual(rows[-1]["task_query_index"], 2)
        self.assertEqual(rows[-1]["process_query_index"], 6)
        self.assertEqual(len(synchronization_calls), 14)

    def test_task_context_is_required(self):
        recorder = QueryTimingRecorder(io.StringIO(), lambda: None)
        with self.assertRaises(RuntimeError):
            recorder.wrap(lambda: None)()


if __name__ == "__main__":
    unittest.main()
