import json

import pytest
import torch

from georeuse.experiments.vision_boundary_capture import install_vision_boundary_capture


class Vision(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.dtype = dtype
        self.calls = 0

    def forward(self, pixels):
        self.calls += 1
        return pixels.mean(dim=(2, 3)).reshape(1, 4, 3).to(self.dtype)


def fixture(tmp_path, dtype=torch.float32):
    vision = Vision(dtype).eval()
    projector = torch.nn.Identity().eval()
    path = tmp_path / "boundaries.jsonl"
    capture = install_vision_boundary_capture(vision, projector, path=path, patches_per_camera=2)
    return vision, projector, capture, path


def load(path, query=0):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = rows[query + 1]
    tensors = torch.load(path.parent / row["tensor_file"], map_location="cpu", weights_only=True)
    return row, tensors


def test_disabled_returns_before_module_inspection():
    assert install_vision_boundary_capture(object(), object()) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_private_snapshots_output_identity_rng_and_no_extra_forward(tmp_path, dtype):
    vision, projector, capture, path = fixture(tmp_path, dtype)
    pixels = torch.arange(48, dtype=torch.float32).reshape(1, 12, 2, 2)
    original = pixels.clone()
    rng = torch.random.get_rng_state().clone()
    with capture.query(0, 0):
        output = vision(pixels)
        result = projector(output)
        assert result is output
    assert vision.calls == 1
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(pixels, original)
    output.zero_()
    pixels.zero_()
    row, tensors = load(path)
    assert row["succeeded"]
    assert torch.equal(tensors["pixel_values"], original)
    assert tensors["vision"].dtype == dtype
    assert tensors["vision"].abs().sum() > 0
    assert torch.equal(tensors["vision"], tensors["projected"])
    capture.close()
    assert not vision._forward_hooks and not projector._forward_hooks
    capture.close()


def test_outside_scope_noop_and_reset_epochs(tmp_path):
    vision, projector, capture, path = fixture(tmp_path)
    pixels = torch.ones(1, 12, 2, 2)
    projector(vision(pixels))
    assert len(path.read_text().splitlines()) == 1
    for episode, query in ((0, 0), (0, 1), (1, 0)):
        with capture.query(episode, query):
            projector(vision(pixels))
    rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
    assert [(row["episode"], row["query"]) for row in rows] == [(0, 0), (0, 1), (1, 0)]
    capture.close()


def test_failed_query_preserves_partial_snapshots_and_original_error(tmp_path):
    vision, _, capture, path = fixture(tmp_path)
    with pytest.raises(RuntimeError, match="original failure"):
        with capture.query(0, 0):
            vision(torch.ones(1, 12, 2, 2))
            raise RuntimeError("original failure")
    row, tensors = load(path)
    assert not row["succeeded"]
    assert "original failure" in row["error"]
    assert set(tensors) == {"vision", "pixel_values"}
    capture.close()


def test_projector_mismatch_and_duplicate_capture_fail_closed(tmp_path):
    vision, projector, capture, path = fixture(tmp_path)
    with pytest.raises(ValueError, match="Projector input differs"):
        with capture.query(0, 0):
            value = vision(torch.ones(1, 12, 2, 2))
            projector(value + 1)
    assert not load(path)[0]["succeeded"]
    with pytest.raises(ValueError, match="already recorded"):
        with capture.query(0, 0):
            pass
    capture.close()


def test_nested_scope_and_incomplete_calls_rejected(tmp_path):
    _, _, capture, path = fixture(tmp_path)
    with pytest.raises(ValueError, match="non-nested"):
        with capture.query(0, 0):
            with capture.query(0, 1):
                pass
    assert not load(path)[0]["succeeded"]
    with pytest.raises(ValueError, match="Incomplete"):
        with capture.query(0, 1):
            pass
    capture.close()


def test_training_modules_rejected_before_file_open(tmp_path):
    path = tmp_path / "boundaries.jsonl"
    with pytest.raises(ValueError, match="evaluation-mode"):
        install_vision_boundary_capture(Vision(), torch.nn.Identity(), path=path)
    assert not path.exists()


def test_bad_layout_and_repeated_forward_preserved_as_failed(tmp_path):
    vision, _, capture, path = fixture(tmp_path)
    with pytest.raises(ValueError, match="repeated"):
        with capture.query(0, 0):
            vision(torch.ones(1, 12, 2, 2))
            vision(torch.ones(1, 12, 2, 2))
    assert not load(path)[0]["succeeded"]
    capture.patches = 3
    with pytest.raises(ValueError, match="layout"):
        with capture.query(0, 1):
            vision(torch.ones(1, 12, 2, 2))
    capture.close()
