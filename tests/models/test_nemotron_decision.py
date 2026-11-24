# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import numpy as np
import pytest
import regex as re
import torch
from transformers import Ministral3Config

from vllm import SamplingParams
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.exceptions import VLLMValidationError
from vllm.inputs import tokens_input
from vllm.model_executor.models.nemotron_packed_layout import (
    PACKED_READ,
    SEGMENT_LENGTHS,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionType
from vllm.v1.engine.input_processor import InputProcessor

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


FLASH_ATTENTION_AVAILABLE = (
    "vllm.v1.attention.backends.fa_utils.is_flash_attn_varlen_func_available"
)

both_reads = pytest.mark.parametrize(
    "backbone",
    [{}, {PACKED_READ: True}],
    indirect=True,
    ids=["one-read-each", "packed"],
)
"""The test runs on a checkpoint that does not declare packed reads and on
one that does."""


@pytest.fixture
def backbone(tmp_path, dist_init, request, monkeypatch):
    # Without a parameter the checkpoint does not declare the switch.
    declared = getattr(request, "param", {})
    with monkeypatch.context() as startup:
        # Packed reads start only where FlashAttention runs. The tests here
        # run no forward, so a host without it builds the model as well.
        startup.setattr(FLASH_ATTENTION_AVAILABLE, lambda: True)
        config = make_vllm_config(
            tmp_path, declared, enforce_eager=True, dtype="bfloat16"
        )
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        return config, cls(vllm_config=config)


@both_reads
def test_model_uses_encoder_only_attention(backbone):
    from vllm.model_executor.models.nemotron_decision import NemotronForDecision
    from vllm.model_executor.models.nemotron_packed_read import (
        NemotronPackedReadImpl,
        NemotronPackedReadModelState,
    )
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls
    from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

    config, model = backbone
    model_config = config.model_config
    assert isinstance(model_config.hf_config, Ministral3Config)
    assert model_config.runner_type == "generate"
    assert not model_config.hf_config.is_causal
    assert type(model) is NemotronForDecision
    # With packed reads, the model's own encoder-only state and FlashAttention.
    # Without, the state the model runner resolves and the backend the
    # selector chooses, as for any encoder-only model.
    packed = getattr(model_config.hf_config, PACKED_READ)
    assert hasattr(model, "get_model_state_cls") == packed
    assert resolve_model_state_cls(config, model) is (
        NemotronPackedReadModelState if packed else EncoderOnlyModelState
    )
    with set_current_vllm_config(config):
        selected = get_attn_backend(
            model.config.head_dim,
            torch.bfloat16,
            config.cache_config.cache_dtype,
            attn_type=AttentionType.ENCODER_ONLY,
        )
    for layer in model.model.layers:
        attn = layer.self_attn.attn
        assert attn.attn_type == AttentionType.ENCODER_ONLY
        assert type(attn.impl) is (
            NemotronPackedReadImpl if packed else selected.get_impl_cls()
        )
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


def save_checkpoint(path, **declared) -> None:
    Ministral3Config(**TINY | declared).save_pretrained(path)


@pytest.mark.parametrize(
    ("declared", "overrides", "expected"),
    [
        ({}, {}, False),
        ({PACKED_READ: True}, {}, True),
        ({PACKED_READ: False}, {}, False),
        ({}, {PACKED_READ: True}, True),
        ({PACKED_READ: False}, {PACKED_READ: True}, True),
        ({PACKED_READ: True}, {PACKED_READ: False}, False),
    ],
    ids=[
        "absent",
        "declared-true",
        "declared-false",
        "overridden-true",
        "true-over-false",
        "false-over-true",
    ],
)
def test_packed_read_is_off_unless_declared_or_overridden(
    tmp_path, declared, overrides, expected
):
    """The checkpoint's `config.json` declares packed reads, `--hf-overrides`
    wins over it, and without the key each question is read on its own."""
    save_checkpoint(tmp_path, **declared)
    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
    )
    assert getattr(model_config.hf_config, PACKED_READ) is expected


@pytest.mark.parametrize(
    ("declared", "overrides"),
    [
        # What `--hf-overrides.packed_read False` and `off` parse to.
        ({}, {PACKED_READ: "False"}),
        ({}, {PACKED_READ: "off"}),
        ({PACKED_READ: True}, {PACKED_READ: "true"}),
        ({}, {PACKED_READ: 1}),
        ({PACKED_READ: "true"}, {}),
        ({PACKED_READ: 0}, {}),
    ],
    ids=[
        "override-False",
        "override-off",
        "override-quoted-true",
        "override-1",
        "declared-quoted-true",
        "declared-0",
    ],
)
def test_packed_read_takes_only_true_or_false(tmp_path, declared, overrides):
    """A value that is not a bool stops the server: a string would otherwise
    read as on, also the string "False"."""
    save_checkpoint(tmp_path, **declared)
    value = (declared | overrides)[PACKED_READ]
    message = (
        f"{PACKED_READ} as JSON true or false (lowercase, not quoted), "
        f"not {value!r} ({type(value).__name__})"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, hf_overrides=overrides
        )


@pytest.mark.parametrize(
    "name",
    [PACKED_READ.replace("_", "-"), PACKED_READ + "s", PACKED_READ.title()],
)
@pytest.mark.parametrize("source", ["declared", "overridden"])
def test_misspelled_packed_read_is_refused(tmp_path, name, source):
    """A key that is the switch but for a hyphen, a plural or its case would
    be ignored: `false` under it would leave a checkpoint's packed reads on."""
    declared = {PACKED_READ: True} | ({name: False} if source == "declared" else {})
    save_checkpoint(tmp_path, **declared)
    message = f"reads {PACKED_READ}, so {name!r} would be ignored"
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            hf_overrides={name: False} if source == "overridden" else {},
        )


@pytest.mark.parametrize(
    ("declared", "argv", "expected"),
    [
        ({}, ["--hf-overrides", json.dumps({PACKED_READ: True})], True),
        ({}, [f"--hf-overrides.{PACKED_READ}", "true"], True),
        ({PACKED_READ: True}, [f"--hf-overrides.{PACKED_READ}", "false"], False),
        (
            {PACKED_READ: True},
            [f"--hf-overrides.{PACKED_READ}", "False"],
            "not 'False' (str)",
        ),
        (
            {PACKED_READ: True},
            [f"--hf-overrides.{PACKED_READ.replace('_', '-')}", "false"],
            "would be ignored",
        ),
    ],
    ids=["json-true", "dotted-true", "dotted-false", "dotted-False", "dotted-hyphen"],
)
def test_packed_read_from_the_command_line(tmp_path, declared, argv, expected):
    """Both spellings of `--hf-overrides` reach the hook as `vllm serve`
    parses them: JSON `true` and `false` as bools, `False` as a string."""
    save_checkpoint(tmp_path, **declared)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        [str(tmp_path), "--skip-tokenizer-init", *argv]
    )
    args.model = args.model_tag
    engine_args = AsyncEngineArgs.from_cli_args(args)
    if isinstance(expected, bool):
        hf_config = engine_args.create_model_config().hf_config
        assert getattr(hf_config, PACKED_READ) is expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            engine_args.create_model_config()


@pytest.mark.parametrize(
    ("engine_args", "available", "refusal"),
    [
        ({"dtype": "float32"}, True, "float16 and bfloat16, not torch.float32"),
        (
            {"attention_backend": "TRITON_ATTN"},
            True,
            "not on --attention-backend TRITON_ATTN",
        ),
        ({}, False, "needs FlashAttention for packed reads"),
    ],
    ids=["float32", "TRITON_ATTN", "no-FlashAttention"],
)
def test_only_packed_reads_need_flash_attention(
    tmp_path, monkeypatch, caplog_vllm, engine_args, available, refusal
):
    """What packed reads refuse at startup, a server without them starts
    with. The log says which read a server does, and a refusal names the way
    to serve without packed reads."""
    monkeypatch.setattr(FLASH_ATTENTION_AVAILABLE, lambda: available)
    engine_args = {"dtype": "bfloat16"} | engine_args
    make_vllm_config(tmp_path, **engine_args)
    assert f"in a forward of its own ({PACKED_READ} is off)" in caplog_vllm.text
    with pytest.raises(ValueError, match=refusal) as error:
        make_vllm_config(tmp_path, {PACKED_READ: True}, **engine_args)
    way_around = f"--hf-overrides.{PACKED_READ} false serves without packed reads."
    assert way_around in str(error.value)
    # Where FlashAttention runs, packed reads start in bfloat16 and float16.
    monkeypatch.setattr(FLASH_ATTENTION_AVAILABLE, lambda: True)
    for dtype in ("bfloat16", "float16"):
        make_vllm_config(tmp_path, {PACKED_READ: True}, dtype=dtype)
    assert f"the state once ({PACKED_READ} is on)" in caplog_vllm.text


def test_segment_lengths_are_checked_at_admission(tmp_path, monkeypatch):
    """A raw request can send the layout of a packed read. Without packed
    reads the engine would read its prompt as a plain one, so the key is
    refused. With them, lengths that are not a layout of the whole prompt are
    refused."""
    monkeypatch.setattr(FLASH_ATTENTION_AVAILABLE, lambda: True)

    def admit(processor, lengths, prompt_len=10, **params):
        return processor.process_inputs(
            "read",
            tokens_input([1] * prompt_len),
            SamplingParams(
                max_tokens=1, extra_args={SEGMENT_LENGTHS: lengths}, **params
            ),
            ("generate",),
        )

    # One empty scored row, the last of a prompt of 10 tokens.
    rows = {"prompt_logprob_token_ids": np.full((1, 1), -1), "prompt_logprob_start": 8}

    one_read = InputProcessor(make_vllm_config(tmp_path, dtype="bfloat16"))
    for lengths in ([4, 6], [1]):
        with pytest.raises(VLLMValidationError, match=f"{PACKED_READ} is off"):
            admit(one_read, lengths, **rows)

    packed = InputProcessor(
        make_vllm_config(tmp_path, {PACKED_READ: True}, dtype="bfloat16")
    )
    for lengths in ([4, 6], [4, 3, 3]):
        request = admit(packed, lengths, **rows)
        assert request.sampling_params.extra_args == {SEGMENT_LENGTHS: lengths}
    for lengths in ([10], [4, 0, 6], [4, 2.0, 4], "4,6", None, [2**20, 1]):
        with pytest.raises(VLLMValidationError, match="two or more positive"):
            admit(packed, lengths, **rows)
    # Lengths that count fewer or more tokens than the scored rows show, and
    # lengths without scored rows.
    for lengths, params in (([4, 5], rows), ([4, 7], rows), ([4, 6], {})):
        with pytest.raises(VLLMValidationError, match="add up to the prompt length"):
            admit(packed, lengths, **params)
    # The input processor checks the scored rows against the prompt.
    with pytest.raises(VLLMValidationError, match="the prompt has 2 scored rows"):
        admit(packed, [4, 6], prompt_len=11, **rows)


def test_pooling_runner_gets_no_request_check(tmp_path):
    """A pooling runner takes no logits processors."""
    config = make_vllm_config(tmp_path, runner="pooling", convert="embed")
    assert config.model_config.logits_processors is None


def test_packed_read_sequences_follow_the_segment_mask():
    """A packed read's attention sequences give the segment layout: the shared
    tokens see themselves; each question sees them and itself, at the
    positions it has in its own prompt; requests stay apart."""
    from vllm.model_executor.models.nemotron_packed_layout import (
        packed_sequences,
        segment_lengths,
        segment_positions,
        sequence_groups,
    )
    from vllm.model_executor.models.nemotron_packed_read import packed_attention

    # A plain request of 3 tokens, a packed read of 4 shared tokens and
    # questions of 2, 1 and 3, and a plain request of 2.
    lengths = [4, 2, 1, 3]
    query_start_loc = [0, 3, 13, 15]
    layouts = [None, lengths, None]
    q_lens, k_lens, _ = packed_sequences(query_start_loc, layouts)
    assert q_lens == [3, 4, 2, 1, 3, 2]
    assert k_lens == [3, 4, 6, 5, 7, 2]
    num_tokens = query_start_loc[-1]
    # The attention runs them in calls that gather at most 13 key rows.
    cpu = torch.device("cpu")
    calls = packed_attention(query_start_loc, layouts, cpu, max_key_rows=13)
    assert [call.rows for call in calls] == [slice(0, 9), slice(9, 13), slice(13, 15)]
    attends = torch.zeros(num_tokens, num_tokens, dtype=torch.bool)
    for call in calls:
        first = call.rows.start
        q_ends, k_ends = call.cu_seqlens_q.tolist(), call.cu_seqlens_k.tolist()
        for q, q_end, k, k_end in zip(q_ends, q_ends[1:], k_ends, k_ends[1:]):
            attends[first + q : first + q_end, call.kv_rows[k:k_end]] = True

    request = torch.tensor([0] * 3 + [1] * 10 + [2] * 2)
    segment = torch.tensor([0] * 3 + [0] * 4 + [1] * 2 + [2] + [3] * 3 + [0] * 2)
    same_request = request[:, None] == request[None, :]
    expected = same_request & (
        (segment[None, :] == 0) | (segment[:, None] == segment[None, :])
    )
    assert torch.equal(attends, expected)
    # Sanity of the expectation: the shared tokens do not see a question, and
    # a question does not see another one.
    assert not expected[3, 7] and not expected[7, 9] and expected[9, 3]

    assert segment_positions(lengths).tolist() == [0, 1, 2, 3, 4, 5, 4, 4, 5, 6]

    # One attention call gathers a bounded number of key rows: sequences in
    # order, as many as fit, and always at least one.
    assert sequence_groups(k_lens, 100) == [(0, 6)]
    assert sequence_groups(k_lens, 13) == [(0, 3), (3, 5), (5, 6)]
    assert sequence_groups(k_lens, 1) == [(i, i + 1) for i in range(6)]

    # The engine takes a layout only for the prompt it covers. A request that
    # did not pass the API server's admission check is then a plain read.
    params = SamplingParams(max_tokens=1, extra_args={SEGMENT_LENGTHS: lengths})
    assert segment_lengths(params, list(range(10))) == lengths
    assert segment_lengths(params, list(range(11))) is None
    assert segment_lengths(SamplingParams(max_tokens=1), list(range(10))) is None
