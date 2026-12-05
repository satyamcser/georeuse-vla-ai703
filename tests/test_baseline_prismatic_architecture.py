import copy
from collections import Counter

import pytest

from georeuse.experiments.baseline_prismatic_architecture import declared_registered_graph


def test_exact_private_architecture_expands_without_policy_construction():
    graph = declared_registered_graph()
    nodes = graph["nodes"]
    assert len(nodes) == 1600
    assert len(graph["aliases"]) == 8
    assert len(graph["wrappers"]) == 48
    classes = Counter(node["class"] for node in nodes.values())
    assert classes["timm.models.vision_transformer.Block"] == 51
    assert classes["timm.models.vision_transformer.LayerScale"] == 48
    assert classes["timm.layers.attention_pool.AttentionPoolLatent"] == 1
    assert classes["transformers.models.llama.modeling_llama.LlamaDecoderLayer"] == 32
    assert sum(path.startswith("root:model.language_model") for path in nodes) == 454
    assert nodes["root:model.vision_backbone.featurizer.blocks"]["children"] == [
        str(index) for index in range(24)
    ]
    assert nodes["root:model.vision_backbone.fused_featurizer.blocks"]["children"] == [
        str(index) for index in range(27)
    ]
    assert nodes["root:model.language_model.model.layers"]["children"] == [
        str(index) for index in range(32)
    ]


def test_dino_layerscale_and_siglip_pool_are_distinct_declared_branches():
    nodes = declared_registered_graph()["nodes"]
    dino = "root:model.vision_backbone.featurizer.blocks.23"
    siglip = "root:model.vision_backbone.fused_featurizer.blocks.26"
    assert nodes[f"{dino}.ls2"]["class"] == "timm.models.vision_transformer.LayerScale"
    assert nodes[f"{siglip}.ls2"]["class"] == "torch.nn.modules.linear.Identity"
    pool = "root:model.vision_backbone.fused_featurizer.attn_pool"
    assert pool in nodes
    assert f"{pool}.mlp.fc2" in nodes
    assert "root:model.vision_backbone.featurizer.attn_pool" not in nodes


def test_aliases_reference_earlier_nodes_and_all_children_are_declared():
    graph = declared_registered_graph()
    nodes, aliases = graph["nodes"], graph["aliases"]
    assert all(target in nodes for target in aliases.values())
    for path, node in nodes.items():
        for name in node["children"]:
            child = f"{path}.{name}"
            assert (child in nodes) != (child in aliases)


def test_wrapper_owners_are_exact_dino_layerscales():
    graph = declared_registered_graph()
    owners = [item["owner"] for item in graph["wrappers"]]
    assert len(owners) == len(set(owners)) == 48
    assert all(graph["nodes"][owner]["class"].endswith(".LayerScale") for owner in owners)
    assert {item["callable"] for item in graph["wrappers"]} == {
        "modeling_prismatic._ls_new_forward"
    }


@pytest.mark.parametrize(
    ("kwargs"),
    ({"decoder_layers": 31}, {"vision_blocks": (24, 26)}),
)
def test_unpinned_architecture_variants_reject(kwargs):
    with pytest.raises(ValueError, match="pinned"):
        declared_registered_graph(**copy.deepcopy(kwargs))
