"""Source-declared registered graph for the pinned fused OpenVLA baseline."""

from __future__ import annotations


def _leaf(nodes, path, class_name):
    nodes[path] = {"class": class_name, "children": []}


def _module(nodes, path, class_name, children):
    nodes[path] = {"class": class_name, "children": list(children)}


def _vision_block(nodes, path, *, layer_scale):
    _module(
        nodes,
        path,
        "timm.models.vision_transformer.Block",
        ("norm1", "attn", "ls1", "drop_path1", "norm2", "mlp", "ls2", "drop_path2"),
    )
    _leaf(nodes, f"{path}.norm1", "torch.nn.modules.normalization.LayerNorm")
    attention = f"{path}.attn"
    _module(
        nodes,
        attention,
        "timm.models.vision_transformer.Attention",
        ("qkv", "q_norm", "k_norm", "attn_drop", "proj", "proj_drop"),
    )
    _leaf(nodes, f"{attention}.qkv", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{attention}.q_norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{attention}.k_norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{attention}.attn_drop", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{attention}.proj", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{attention}.proj_drop", "torch.nn.modules.dropout.Dropout")
    scale_class = (
        "timm.models.vision_transformer.LayerScale"
        if layer_scale
        else "torch.nn.modules.linear.Identity"
    )
    _leaf(nodes, f"{path}.ls1", scale_class)
    _leaf(nodes, f"{path}.drop_path1", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{path}.norm2", "torch.nn.modules.normalization.LayerNorm")
    mlp = f"{path}.mlp"
    _module(
        nodes,
        mlp,
        "timm.layers.mlp.Mlp",
        ("fc1", "act", "drop1", "norm", "fc2", "drop2"),
    )
    _leaf(nodes, f"{mlp}.fc1", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{mlp}.act", "torch.nn.modules.activation.GELU")
    _leaf(nodes, f"{mlp}.drop1", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{mlp}.norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{mlp}.fc2", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{mlp}.drop2", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{path}.ls2", scale_class)
    _leaf(nodes, f"{path}.drop_path2", "torch.nn.modules.linear.Identity")


def _attention_pool(nodes, path):
    _module(
        nodes,
        path,
        "timm.layers.attention_pool.AttentionPoolLatent",
        ("q", "kv", "q_norm", "k_norm", "proj", "proj_drop", "norm", "mlp"),
    )
    for name in ("q", "kv", "proj"):
        _leaf(nodes, f"{path}.{name}", "torch.nn.modules.linear.Linear")
    for name in ("q_norm", "k_norm"):
        _leaf(nodes, f"{path}.{name}", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{path}.proj_drop", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{path}.norm", "torch.nn.modules.normalization.LayerNorm")
    mlp = f"{path}.mlp"
    _module(
        nodes,
        mlp,
        "timm.layers.mlp.Mlp",
        ("fc1", "act", "drop1", "norm", "fc2", "drop2"),
    )
    _leaf(nodes, f"{mlp}.fc1", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{mlp}.act", "torch.nn.modules.activation.GELU")
    _leaf(nodes, f"{mlp}.drop1", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{mlp}.norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{mlp}.fc2", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{mlp}.drop2", "torch.nn.modules.dropout.Dropout")


def _vision(nodes, path, *, depth, layer_scale, attention_pool):
    children = [
        "patch_embed",
        "pos_drop",
        "patch_drop",
        "norm_pre",
        "blocks",
        "norm",
    ]
    if attention_pool:
        children.append("attn_pool")
    children.extend(("fc_norm", "head_drop", "head"))
    _module(nodes, path, "timm.models.vision_transformer.VisionTransformer", children)
    patch = f"{path}.patch_embed"
    _module(nodes, patch, "timm.layers.patch_embed.PatchEmbed", ("proj", "norm"))
    _leaf(nodes, f"{patch}.proj", "torch.nn.modules.conv.Conv2d")
    _leaf(nodes, f"{patch}.norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{path}.pos_drop", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{path}.patch_drop", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{path}.norm_pre", "torch.nn.modules.linear.Identity")
    blocks = f"{path}.blocks"
    _module(
        nodes,
        blocks,
        "torch.nn.modules.container.Sequential",
        (str(index) for index in range(depth)),
    )
    for index in range(depth):
        _vision_block(nodes, f"{blocks}.{index}", layer_scale=layer_scale)
    _leaf(nodes, f"{path}.norm", "torch.nn.modules.normalization.LayerNorm")
    if attention_pool:
        _attention_pool(nodes, f"{path}.attn_pool")
    _leaf(nodes, f"{path}.fc_norm", "torch.nn.modules.linear.Identity")
    _leaf(nodes, f"{path}.head_drop", "torch.nn.modules.dropout.Dropout")
    _leaf(nodes, f"{path}.head", "torch.nn.modules.linear.Identity")


def _decoder_layer(nodes, path):
    _module(
        nodes,
        path,
        "transformers.models.llama.modeling_llama.LlamaDecoderLayer",
        ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm"),
    )
    attention = f"{path}.self_attn"
    _module(
        nodes,
        attention,
        "transformers.models.llama.modeling_llama.LlamaSdpaAttention",
        ("q_proj", "k_proj", "v_proj", "o_proj", "rotary_emb"),
    )
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _leaf(nodes, f"{attention}.{name}", "torch.nn.modules.linear.Linear")
    _leaf(
        nodes,
        f"{attention}.rotary_emb",
        "transformers.models.llama.modeling_llama.LlamaRotaryEmbedding",
    )
    mlp = f"{path}.mlp"
    _module(
        nodes,
        mlp,
        "transformers.models.llama.modeling_llama.LlamaMLP",
        ("gate_proj", "up_proj", "down_proj", "act_fn"),
    )
    for name in ("gate_proj", "up_proj", "down_proj"):
        _leaf(nodes, f"{mlp}.{name}", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{mlp}.act_fn", "torch.nn.modules.activation.SiLU")
    rms = "transformers.models.llama.modeling_llama.LlamaRMSNorm"
    _leaf(nodes, f"{path}.input_layernorm", rms)
    _leaf(nodes, f"{path}.post_attention_layernorm", rms)


def _language(nodes, path, *, depth):
    _module(
        nodes,
        path,
        "transformers.models.llama.modeling_llama.LlamaForCausalLM",
        ("model", "lm_head"),
    )
    model = f"{path}.model"
    _module(
        nodes,
        model,
        "transformers.models.llama.modeling_llama.LlamaModel",
        ("embed_tokens", "layers", "norm"),
    )
    _leaf(nodes, f"{model}.embed_tokens", "torch.nn.modules.sparse.Embedding")
    layers = f"{model}.layers"
    _module(
        nodes,
        layers,
        "torch.nn.modules.container.ModuleList",
        (str(index) for index in range(depth)),
    )
    for index in range(depth):
        _decoder_layer(nodes, f"{layers}.{index}")
    _leaf(
        nodes,
        f"{model}.norm",
        "transformers.models.llama.modeling_llama.LlamaRMSNorm",
    )
    _leaf(nodes, f"{path}.lm_head", "torch.nn.modules.linear.Linear")


def _action_head(nodes):
    root = "root:head"
    _module(nodes, root, "prismatic.models.action_heads.L1RegressionActionHead", ("model",))
    model = f"{root}.model"
    _module(
        nodes,
        model,
        "prismatic.models.action_heads.MLPResNet",
        ("layer_norm1", "fc1", "relu", "mlp_resnet_blocks", "layer_norm2", "fc2"),
    )
    _leaf(nodes, f"{model}.layer_norm1", "torch.nn.modules.normalization.LayerNorm")
    _leaf(nodes, f"{model}.fc1", "torch.nn.modules.linear.Linear")
    _leaf(nodes, f"{model}.relu", "torch.nn.modules.activation.ReLU")
    blocks = f"{model}.mlp_resnet_blocks"
    _module(nodes, blocks, "torch.nn.modules.container.ModuleList", ("0", "1"))
    for index in range(2):
        block = f"{blocks}.{index}"
        _module(nodes, block, "prismatic.models.action_heads.MLPResNetBlock", ("ffn",))
        ffn = f"{block}.ffn"
        _module(nodes, ffn, "torch.nn.modules.container.Sequential", ("0", "1", "2"))
        _leaf(nodes, f"{ffn}.0", "torch.nn.modules.normalization.LayerNorm")
        _leaf(nodes, f"{ffn}.1", "torch.nn.modules.linear.Linear")
        _leaf(nodes, f"{ffn}.2", "torch.nn.modules.activation.ReLU")
    _leaf(nodes, f"{model}.layer_norm2", "torch.nn.modules.normalization.LayerNorm")
    _leaf(nodes, f"{model}.fc2", "torch.nn.modules.linear.Linear")


def declared_registered_graph(*, decoder_layers=32, vision_blocks=(24, 27)):
    """Return the exact registered-child graph before private initialization."""
    if decoder_layers != 32 or vision_blocks != (24, 27):
        raise ValueError("Only the independently pinned private baseline architecture is supported")
    nodes = {}
    _leaf(nodes, "root:cfg", "experiments.robot.libero.run_libero_eval.GenerateConfig")
    _module(
        nodes,
        "root:model",
        "modeling_prismatic.OpenVLAForActionPrediction",
        ("vision_backbone", "projector", "language_model"),
    )
    _module(
        nodes,
        "root:model.vision_backbone",
        "modeling_prismatic.PrismaticVisionBackbone",
        ("featurizer", "fused_featurizer"),
    )
    _vision(
        nodes,
        "root:model.vision_backbone.featurizer",
        depth=24,
        layer_scale=True,
        attention_pool=False,
    )
    _vision(
        nodes,
        "root:model.vision_backbone.fused_featurizer",
        depth=27,
        layer_scale=False,
        attention_pool=True,
    )
    projector = "root:model.projector"
    _module(
        nodes,
        projector,
        "modeling_prismatic.PrismaticProjector",
        ("fc1", "fc2", "fc3", "act_fn1", "act_fn2"),
    )
    for name in ("fc1", "fc2", "fc3"):
        _leaf(nodes, f"{projector}.{name}", "torch.nn.modules.linear.Linear")
    for name in ("act_fn1", "act_fn2"):
        _leaf(nodes, f"{projector}.{name}", "torch.nn.modules.activation.GELU")
    _language(nodes, "root:model.language_model", depth=32)
    _action_head(nodes)
    _module(
        nodes,
        "root:proprio",
        "prismatic.models.projectors.ProprioProjector",
        ("fc1", "fc2", "act_fn1"),
    )
    _leaf(nodes, "root:proprio.fc1", "torch.nn.modules.linear.Linear")
    _leaf(nodes, "root:proprio.fc2", "torch.nn.modules.linear.Linear")
    _leaf(nodes, "root:proprio.act_fn1", "torch.nn.modules.activation.GELU")
    _leaf(nodes, "root:processor", "processing_prismatic.PrismaticProcessor")
    _leaf(nodes, "root:image_processor", "processing_prismatic.PrismaticImageProcessor")
    _leaf(
        nodes,
        "root:tokenizer",
        "transformers.models.llama.tokenization_llama_fast.LlamaTokenizerFast",
    )
    _leaf(nodes, "root:model_config", "configuration_prismatic.OpenVLAConfig")
    _leaf(
        nodes,
        "root:text_config",
        "transformers.models.llama.configuration_llama.LlamaConfig",
    )
    aliases = {
        "root:vision": "root:model.vision_backbone",
        "root:projector": "root:model.projector",
        "root:language": "root:model.language_model",
        "root:decoder": "root:model.language_model.model",
        "root:layers": "root:model.language_model.model.layers",
        "root:featurizer": "root:model.vision_backbone.featurizer",
        "root:fused_featurizer": "root:model.vision_backbone.fused_featurizer",
        "root:language_config": "root:text_config",
    }
    wrappers = [
        {
            "kind": "bound-instance-forward",
            "owner": f"root:model.vision_backbone.featurizer.blocks.{index}.{name}",
            "callable": "modeling_prismatic._ls_new_forward",
            "metadata": {"bound_module": True, "deleted_parameter": "gamma"},
        }
        for index in range(24)
        for name in ("ls1", "ls2")
    ]
    return {"nodes": nodes, "aliases": aliases, "wrappers": wrappers}
