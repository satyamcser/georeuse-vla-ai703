import copy

import pytest

from analysis.stage1_geometry_slot_age_join import join_record


def fixture(stream="primary"):
    references = [{"episode": 0, "query": 2, "camera": camera, "reference": camera}
                  for camera in ("primary", "wrist")]
    layers = []
    for origin in (2, 0):
        slots = [{}]
        for position in range(1, 9):
            camera = "primary" if position <= 4 else "wrist"
            frame = copy.deepcopy(references[0 if camera == "primary" else 1])
            frame["query"] = origin
            slots.append({"computation_query": origin, "computation_position": position,
                          "frame": frame, "copies": [], "unknown_reason": None})
        layers.append(slots)
    source = {"episode": 0, "query": 2, "succeeded": True,
              "frame_references": references, "slots": layers}
    record = {"query_index": 3, "stream": stream, "patch_count": 4,
              "source_attention_excluded_pairs_raw": [[0, 1], [3, 2]]}
    return record, source


def test_prequery_not_currentpostquery_and_layer_age():
    record, source = fixture()
    result = join_record(record, source, patches=4, candidates_raw={0})
    assert result["counts"]["previous_query_epoch"] == 2
    assert result["counts"]["older_epoch"] == 2
    assert result["counts"]["nonstatic_footprint:older_epoch"] == 1
    assert result["age_relative_to_geometry_source"] == {0: 2, 2: 2}
    source["query"] = 3
    with pytest.raises(ValueError, match="PRE-query"):
        join_record(record, source, patches=4, candidates_raw={0})


@pytest.mark.parametrize("stream,slot", [("primary", 4), ("wrist", 8)])
def test_bos_camera_offsets_and_existing_rotation(stream, slot):
    record, source = fixture(stream)
    source["slots"][0][slot] = {"unknown_reason": "test unknown"}
    result = join_record(record, source, patches=4, candidates_raw={0})
    assert result["counts"]["unknown"] == 1
    assert result["counts"]["selected_footprint:unknown"] == 1
    assert result["counts"]["previous_query_epoch"] == 1


@pytest.mark.parametrize("damage", ["future", "copy", "camera", "length", "patches", "target"])
def test_unsupported_source_contract_fails_closed(damage):
    record, source = fixture()
    if damage == "future":
        source["slots"][0][4]["computation_query"] = 3
    elif damage == "copy":
        source["slots"][0][4]["copies"] = [{}]
    elif damage == "camera":
        source["slots"][0][4]["frame"]["camera"] = "wrist"
    elif damage == "length":
        source["slots"][0] = source["slots"][0][:4]
    elif damage == "patches":
        record["patch_count"] = 16
    else:
        record["source_attention_excluded_pairs_raw"] = [[0, 1], [3, 1]]
    with pytest.raises(ValueError):
        join_record(record, source, patches=4, candidates_raw={0})
