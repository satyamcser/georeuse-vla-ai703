import unittest
from dataclasses import replace

from georeuse.experiments.cache_slot_provenance import (
    CacheSlotLedger,
    FrameReference,
    LayerLayout,
)


def layout(length=6, dtype="bfloat16"):
    return LayerLayout(length, (1, 32, 128), (1, 32, 128), dtype, dtype)


def frame(query=0, camera="primary", episode=0):
    return FrameReference(episode, query, camera, f"saved/{episode}/{query}/{camera}")


def initialized():
    ledger = CacheSlotLedger()
    ledger.reset(0)
    ledger.begin_query(0)
    for layer in range(3):
        ledger.observe_decoder_write(layer, range(6), layout(), frames={1: frame(), 4: frame(
            camera="wrist",
        )})
    ledger.finish_query(succeeded=True)
    return ledger


class TestCacheSlotLedger(unittest.TestCase):
    def test_initial_and_partial_layer_writes_preserve_source_age(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        ledger.observe_decoder_write(0, range(6), layout(), frames={1: frame(1)})
        ledger.observe_decoder_write(1, [0, 2, 4], layout(), frames={4: frame(1, "wrist")})
        self.assertEqual(ledger.snapshot(), before)
        ledger.finish_query(succeeded=True)
        self.assertEqual([state.computation_query for state in ledger.layers[0]], [1] * 6)
        self.assertEqual(
            [state.computation_query for state in ledger.layers[1]], [1, 0, 1, 0, 1, 0],
        )
        self.assertEqual(ledger.layers[2], before[2])
        self.assertEqual(ledger.layers[1][1].frame, frame())

    def test_reconstruction_requires_proof_and_does_not_refresh(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        ledger.observe_reconstruction(ledger.layouts, verified_alias=True)
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.snapshot(), before)
        ledger.begin_query(2)
        ledger.observe_reconstruction(ledger.layouts, verified_alias=False)
        ledger.finish_query(succeeded=True)
        self.assertTrue(all(not state.known for layer in ledger.layers for state in layer))

    def test_verified_alias_with_changed_layout_is_unknown(self):
        ledger = initialized()
        ledger.begin_query(1)
        ledger.observe_reconstruction([layout(5)] * 3, verified_alias=True)
        ledger.finish_query(succeeded=True)
        self.assertEqual(len(ledger.layers[0]), 5)
        self.assertFalse(ledger.layers[0][0].known)

    def test_cycles_repeated_sources_early_layers_and_frame_origin(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        ledger.observe_transport([(1, 4), (4, 1), (1, 3)], start_layer=1)
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.layers[0], before[0])
        for layer in (1, 2):
            self.assertEqual(ledger.layers[layer][4].frame, frame())
            self.assertEqual(ledger.layers[layer][1].frame, frame(camera="wrist"))
            self.assertEqual(ledger.layers[layer][3].computation_position, 1)
            self.assertEqual(ledger.layers[layer][4].computation_query, 0)
            self.assertEqual(ledger.layers[layer][4].copies[-1].query, 1)

    def test_only_observed_applied_layers_are_copied(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        ledger.observe_transport([(1, 2)], applied_layers=[2])
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.layers[:2], before[:2])
        self.assertEqual(ledger.layers[2][2].computation_position, 1)

    def test_duplicate_destinations_validate_before_any_mutation(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ledger.observe_transport([(1, 3), (2, 3)])
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.snapshot(), before)

    def test_transport_validates_every_layer_before_mutation(self):
        ledger = initialized()
        ledger.begin_query(1)
        ledger.observe_crop([6, 6, 3])
        with self.assertRaisesRegex(ValueError, "out of range"):
            ledger.observe_transport([(1, 4)])
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.layers[0][4].computation_position, 4)

    def test_append_uses_actual_destination_and_crop_removes_decode_slots(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        for layer in range(3):
            ledger.observe_decoder_write(layer, [6], layout(7))
        ledger.observe_crop([6, 6, 6])
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.snapshot(), before)

    def test_failed_query_invalidates_even_old_slots_and_keeps_observed_lengths(self):
        ledger = initialized()
        before = ledger.snapshot()
        ledger.begin_query(1)
        ledger.observe_decoder_write(0, [6], layout(7))
        ledger.finish_query(succeeded=False)
        self.assertEqual([len(layer) for layer in ledger.layers], [7, 6, 6])
        self.assertTrue(all(not state.known for layer in ledger.layers for state in layer))
        self.assertTrue(before[0][0].known)
        ledger.begin_query(2)
        ledger.observe_decoder_write(1, [0, 2], layout())
        ledger.finish_query(succeeded=True)
        self.assertTrue(ledger.layers[1][0].known)
        self.assertFalse(ledger.layers[1][1].known)

    def test_reset_clears_old_episode_and_allows_empty_cache(self):
        ledger = initialized()
        ledger.reset(1)
        self.assertEqual(ledger.snapshot(), ())
        ledger.begin_query(0)
        ledger.observe_decoder_write(0, range(6), layout(), frames={1: frame(0, episode=1)})
        ledger.finish_query(succeeded=True)
        self.assertEqual(ledger.layers[0][1].frame.episode, 1)

    def test_wrong_frame_epoch_and_unwritten_frame_fail_before_mutation(self):
        for frames in ({1: frame(0)}, {2: frame(1)}, {1: frame(1, episode=4)}):
            with self.subTest(frames=frames):
                ledger = initialized()
                before = ledger.snapshot()
                ledger.begin_query(1)
                with self.assertRaises(ValueError):
                    ledger.observe_decoder_write(0, [1], layout(), frames=frames)
                ledger.finish_query(succeeded=True)
                self.assertEqual(ledger.snapshot(), before)

    def test_dtype_change_does_not_assume_unwritten_states_preserved(self):
        ledger = initialized()
        ledger.begin_query(1)
        ledger.observe_decoder_write(0, [1], layout(dtype="float32"))
        ledger.finish_query(succeeded=True)
        self.assertFalse(ledger.layers[0][0].known)
        self.assertTrue(ledger.layers[0][1].known)
        self.assertEqual(ledger.layouts[0].key_dtype, "float32")

    def test_unknown_source_transport_stays_unknown(self):
        ledger = CacheSlotLedger()
        ledger.reset(0, [layout()])
        ledger.begin_query(0)
        ledger.observe_transport([(1, 3)])
        ledger.finish_query(succeeded=True)
        self.assertFalse(ledger.layers[0][3].known)
        self.assertEqual(len(ledger.layers[0][3].copies), 1)

    def test_order_active_query_and_index_contracts(self):
        ledger = CacheSlotLedger()
        with self.assertRaises(ValueError):
            ledger.begin_query(0)
        ledger = initialized()
        ledger.begin_query(1)
        with self.assertRaises(ValueError):
            ledger.begin_query(2)
        with self.assertRaises(ValueError):
            ledger.reset(1)
        ledger.finish_query(succeeded=True)
        with self.assertRaises(ValueError):
            ledger.begin_query(1)
        with self.assertRaises(ValueError):
            ledger.observe_crop([6] * 3)
        for index in (-1, 0.5, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ledger.begin_query(index)

    def test_pending_snapshot_is_immutable_provisional_not_a_commit(self):
        ledger = initialized()
        committed = ledger.snapshot()
        with self.assertRaises(ValueError):
            ledger.pending_snapshot()
        ledger.begin_query(1)
        ledger.observe_decoder_write(0, [0, 2], layout())
        pending = ledger.pending_snapshot()
        self.assertIs(ledger.snapshot(), committed)
        self.assertEqual(pending[0][0].computation_query, 1)
        ledger.observe_decoder_write(0, [3], layout())
        self.assertEqual(pending[0][3], committed[0][3])
        ledger.finish_query(succeeded=False)
        self.assertTrue(all(not state.known for layer in ledger.snapshot() for state in layer))
        self.assertEqual(pending[0][0].computation_query, 1)

    def test_shape_reference_and_crop_contracts(self):
        for bad in ((1, 32), (1, 32, 0), (1, 32, -1)):
            with self.subTest(shape=bad), self.assertRaises(ValueError):
                LayerLayout(6, bad, bad, "float32", "float32")
        with self.assertRaises(ValueError):
            replace(frame(), camera="unknown")
        ledger = initialized()
        ledger.begin_query(1)
        with self.assertRaises(ValueError):
            ledger.observe_crop([6, 6, 7])
        with self.assertRaises(ValueError):
            ledger.observe_decoder_write(4, [0], layout())
        with self.assertRaises(ValueError):
            ledger.observe_decoder_write(0, [1, 1], layout())
        with self.assertRaises(ValueError):
            ledger.observe_decoder_write(0, [1, 2], layout(5))
        with self.assertRaises(ValueError):
            ledger.observe_transport([(-1, -1)])
        ledger.finish_query(succeeded=True)


if __name__ == "__main__":
    unittest.main()
