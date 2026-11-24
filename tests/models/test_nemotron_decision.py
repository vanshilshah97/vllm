# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from transformers import Ministral3Config

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.registry import ModelRegistry
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionType

pytestmark = pytest.mark.cpu_test

TINY = {
    "architectures": ["NemotronForDecision"],
    "vocab_size": 32,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "max_position_embeddings": 128,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 16.0,
        "original_max_position_embeddings": 8,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    },
}


def make_vllm_config(tmp_path, hf_config=None, **engine_args) -> VllmConfig:
    """The engine config of a checkpoint with only a config.json."""
    Ministral3Config(**TINY | (hf_config or {})).save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True, **engine_args
    ).create_engine_config()


@pytest.fixture
def backbone(tmp_path, dist_init):
    config = make_vllm_config(tmp_path, enforce_eager=True)
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        return config, cls(vllm_config=config)


def test_model_uses_encoder_only_attention(backbone):
    from vllm.model_executor.models.nemotron_decision import NemotronForDecision
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls
    from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

    config, model = backbone
    model_config = config.model_config
    assert isinstance(model_config.hf_config, Ministral3Config)
    assert model_config.runner_type == "generate"
    assert not model_config.hf_config.is_causal
    assert type(model) is NemotronForDecision
    assert resolve_model_state_cls(config, model) is EncoderOnlyModelState
    for layer in model.model.layers:
        assert layer.self_attn.attn.attn_type == AttentionType.ENCODER_ONLY
    # Transformers' Ministral3 rounds the gain before multiplying BF16 queries.
    # Test positions on both sides of the original context-length boundary.
    attention = model.model.layers[0].self_attn
    positions = torch.tensor([0, 7, 8, 16, 96])
    expected = (1 + 0.1 * torch.log1p(positions.div(8, rounding_mode="floor"))).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        attention._get_llama_4_attn_scale(positions).flatten(), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("budget,expected", [(64, 128), (256, 256)])
def test_config_runs_each_prompt_in_one_step(tmp_path, budget, expected):
    config = make_vllm_config(
        tmp_path,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_num_batched_tokens=budget,
    )
    scheduler_config = config.scheduler_config
    assert not config.cache_config.enable_prefix_caching
    assert not scheduler_config.enable_chunked_prefill
    assert scheduler_config.long_prefill_token_threshold == 0
    # A budget below max_model_len is raised to it, so a full prompt fits.
    assert scheduler_config.max_num_batched_tokens == expected
    # Only the first token of a raw generation request reads the prompt.
    assert config.model_config.get_diff_sampling_param() == {"max_tokens": 1}


def test_config_rejects_a_step_smaller_than_a_prompt(tmp_path):
    with pytest.raises(ValueError, match="max-num-scheduled-tokens"):
        make_vllm_config(tmp_path, max_num_scheduled_tokens=64)


def test_config_limits_a_step_to_32_bit_mlp_indexing(tmp_path):
    wide = {"intermediate_size": 16384, "max_position_embeddings": 100000}
    limit = (2**31 - 1) // (2 * 16384)
    config = make_vllm_config(tmp_path, wide)
    assert config.model_config.max_model_len == limit
    assert config.scheduler_config.max_num_batched_tokens == limit
    for flag in ("max_model_len", "max_num_batched_tokens"):
        with pytest.raises(ValueError, match=f"at most {limit} tokens per step"):
            make_vllm_config(tmp_path, wide, **{flag: limit + 1})


@pytest.mark.parametrize("checkpoint_names", [True, False])
def test_checkpoint_weights_keep_their_tensor_layout(backbone, checkpoint_names):
    _, model = backbone
    prefix = "encoder" if checkpoint_names else "model"
    head = "diffusion_head" if checkpoint_names else "lm_head"
    layer = model.model.layers[0]
    hidden = model.config.hidden_size
    qkv = layer.self_attn.qkv_proj
    generator = torch.Generator().manual_seed(123)

    # Distinct rows detect Q/K rotary-head permutations as well as wrong shards.
    def weight(rows):
        return torch.randn(rows, hidden, generator=generator).to(torch.bfloat16)

    query = weight(layer.self_attn.q_size)
    key = weight(layer.self_attn.kv_size)
    value = weight(layer.self_attn.kv_size)
    head_weight = weight(model.config.vocab_size)
    weights = {
        f"{prefix}.layers.0.self_attn.q_proj.weight": query,
        f"{prefix}.layers.0.self_attn.k_proj.weight": key,
        f"{prefix}.layers.0.self_attn.v_proj.weight": value,
        f"{head}.weight": head_weight,
    }
    assert model.load_weights(weights.items()) == {
        "model.layers.0.self_attn.qkv_proj.weight",
        "lm_head.weight",
    }
    torch.testing.assert_close(qkv.weight, torch.cat([query, key, value]))
    torch.testing.assert_close(model.lm_head.weight[: len(head_weight)], head_weight)
