# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone and /v1/decisions on NemotronForDecision, served from a random
two-layer checkpoint and compared with Transformers' Ministral3 read without a
causal mask. With packed reads on, the comparison is with Transformers reading
the packed prompt under a dense attention mask."""

import itertools
import json
from typing import Any

import pytest
import requests
import torch

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the server runs on a CUDA GPU"
)

MODEL_NAME = "tiny-decision-model"
TOKENIZER = "Qwen/Qwen3-0.6B"
MASK = "<|fim_middle|>"
TEMPLATE = (
    "{{- '<|im_start|>user\n' -}}{{- decision_content -}}"
    "{{- '<|im_end|>\n<|im_start|>assistant\n" + MASK + "' -}}"
)
CODES = [chr(ord("A") + i) for i in range(26)]
SCORE_TEMPERATURE = 2.0
# bf16 vLLM against an fp32 reference.
ATOL = 0.02
# The server's --max-num-seqs and --max-num-batched-tokens. CUDA graphs are
# captured for steps of up to twice as many tokens.
STEP = 192
# Each prompt is longer than that step budget and fits a captured graph.
STATE = {"ticket": "My card was charged twice for the same order. " * 20}
QUESTIONS: dict[str, dict[str, Any]] = {
    "refund": {
        "type": "noul",
        "instructions": "Is the customer asking for money?",
        "criteria": {"true": "They want a refund.", "false": "They do not."},
    },
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "charges", "technical": "bugs", "sales": None},
    },
    "mood": {
        "type": "score",
        "instructions": "How frustrated is the customer?",
        "criteria": ["calm", "irritated", "angry"],
    },
}
# More options than a prompt row scores (--max-logprobs, 20 by default), so in
# a packed request this question ends its read.
PLAN = {
    "type": "choice",
    "instructions": "Which plan is the customer on?",
    "criteria": {f"plan {i}": None for i in range(21)},
}
# What each question's prompt lists: the option labels and their meanings.
OPTIONS = {
    "refund": {"false": "They do not.", "true": "They want a refund."},
    "team": QUESTIONS["team"]["criteria"],
    "mood": {"0": "calm", "1": "irritated", "2": "angry"},
    "plan": PLAN["criteria"],
}


def build_tiny_checkpoint(path) -> None:
    from transformers import AutoTokenizer, Ministral3Config, Ministral3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    config = Ministral3Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=2048,
        # The prompts cross the original context length, where the YaRN
        # frequencies and the Llama 4 query scale change.
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 128,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1,
        },
        mask_token_id=tokenizer.convert_tokens_to_ids(MASK),
    )
    torch.manual_seed(0)
    model = Ministral3ForCausalLM(config).to(torch.float32)
    # Sharper weights and stronger attention values make the mask move the
    # last token's logits well above bf16 noise.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() > 1:
                strong = "self_attn.v_proj" in name or "self_attn.o_proj" in name
                param.normal_(0.0, 0.5 if strong else 0.2)
    model.save_pretrained(path)
    config.architectures = ["NemotronForDecision"]
    config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    (path / "decision_template.jinja").write_text(TEMPLATE)
    decision = {
        "labels": {"choice": CODES, "score": CODES, "noul": ["A", "B"]},
        "temperature": {"score": SCORE_TEMPERATURE},
        "noul_options": ["false", "true"],
        "max_questions": 8,
        "max_input_tokens": 2048,
    }
    (path / "decision.json").write_text(json.dumps(decision))


def load_reference(path):
    from transformers import AutoTokenizer, Ministral3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = Ministral3ForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    return tokenizer, model, tokenizer.convert_tokens_to_ids(CODES)


def prompt_ids(tokenizer, name: str) -> list[int]:
    """The prompt of one question."""
    options = [
        {"code": code, "label": label, "meaning": meaning}
        for code, (label, meaning) in zip(CODES, OPTIONS[name].items())
    ]
    question = PLAN if name == "plan" else QUESTIONS[name]
    content = (
        f'{{"state": {json.dumps(STATE)}, "question": '
        f"{json.dumps(question['instructions'])}, "
        f'"options": {json.dumps(options)}}}'
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        chat_template=TEMPLATE,
        decision_content=content,
        sanitize_control_tokens=True,
        return_dict=False,
    )


def option_probabilities(logits: torch.Tensor, codes: list[int], name: str):
    """A question's option probabilities from the logits at its mask."""
    temperature = SCORE_TEMPERATURE if name == "mood" else 1.0
    return (logits[codes[: len(OPTIONS[name])]] / temperature).softmax(-1)


def hf_probabilities(path) -> tuple[dict, dict]:
    """Each question's option probabilities and prompt token count from
    Transformers, read at the mask without a causal mask, and the option
    probabilities with one."""
    from transformers.models.ministral3 import modeling_ministral3 as hf

    tokenizer, model, codes = load_reference(path)

    def run(name: str) -> tuple[torch.Tensor, int]:
        ids = prompt_ids(tokenizer, name)
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        return option_probabilities(logits, codes, name), len(ids)

    causal = {name: run(name)[0] for name in QUESTIONS}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(hf, "create_causal_mask", lambda **kwargs: None)
        return {name: run(name) for name in QUESTIONS}, causal


def hf_packed_probabilities(path, names: list[str]) -> tuple[dict, int]:
    """The option probabilities of the questions `names` and the token count
    of their packed prompt: the tokens through the serialized state once, then
    the rest of each question's prompt. Transformers reads it in one plain
    forward with a dense attention mask, in which the shared tokens see
    themselves and each question sees the shared tokens and itself, and with
    each question's positions restarted after the shared tokens."""
    from transformers.models.ministral3 import modeling_ministral3 as hf

    tokenizer, model, codes = load_reference(path)
    prompts = [prompt_ids(tokenizer, name) for name in names]
    # The whole tokens through the state, which is the same text in each.
    text = tokenizer.decode(prompts[0])
    state_end = text.index(json.dumps(STATE)) + len(json.dumps(STATE))
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    assert encoding["input_ids"] == prompts[0]
    shared = next(
        i for i, (_, end) in enumerate(encoding["offset_mapping"]) if end > state_end
    )
    assert all(ids[:shared] == prompts[0][:shared] for ids in prompts)

    rests = [ids[shared:] for ids in prompts]
    ids = prompts[0][:shared] + list(itertools.chain.from_iterable(rests))
    segment = torch.tensor(
        [0] * shared + [k for k, rest in enumerate(rests, 1) for _ in rest]
    )
    sees = (segment[None, :] == 0) | (segment[:, None] == segment[None, :])
    mask = torch.zeros(sees.shape).masked_fill(~sees, torch.finfo(torch.float32).min)
    positions = torch.cat(
        [torch.arange(shared)] + [torch.arange(shared, len(p)) for p in prompts]
    )
    with pytest.MonkeyPatch.context() as monkeypatch, torch.inference_mode():
        monkeypatch.setattr(hf, "create_causal_mask", lambda **kwargs: mask[None, None])
        logits = model(
            input_ids=torch.tensor([ids]), position_ids=positions[None]
        ).logits[0]
    masks = list(itertools.accumulate(map(len, rests), initial=shared - 1))[1:]
    return {
        name: option_probabilities(logits[row], codes, name)
        for name, row in zip(names, masks)
    }, len(ids)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("decision-model")
    build_tiny_checkpoint(path)
    return path


SERVER_ARGS = [
    "--dtype",
    "bfloat16",
    "--served-model-name",
    MODEL_NAME,
    "--max-num-seqs",
    str(STEP),
    # Below every prompt here: the model's config raises it to max_model_len.
    "--max-num-batched-tokens",
    str(STEP),
]


@pytest.fixture(scope="module")
def server(checkpoint):
    with RemoteOpenAIServer(str(checkpoint), SERVER_ARGS) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def packed_server(checkpoint):
    from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available

    if not is_flash_attn_varlen_func_available():
        pytest.skip("packed reads run on FlashAttention")
    args = [
        *SERVER_ARGS,
        "--hf-overrides",
        json.dumps({"packed_read": True}),
        # A full CUDA graph replays the sequences of its capture. Asked for
        # full graphs, the model keeps the steps with prompts out of them.
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL"}),
    ]
    with RemoteOpenAIServer(str(checkpoint), args) as remote_server:
        yield remote_server


def test_systemone_matches_transformers(server, checkpoint):
    expected, causal = hf_probabilities(checkpoint)
    for _, input_tokens in expected.values():
        assert STEP < input_tokens <= 2 * STEP
    # A question asked alone is a step inside a captured CUDA graph. All of
    # them in one request are too many tokens for one.
    for asked in [{name: QUESTIONS[name]} for name in QUESTIONS] + [QUESTIONS]:
        response = requests.post(
            server.url_for("v1/systemone"),
            json={"model": MODEL_NAME, "state": STATE, "questions": asked},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert list(body["answers"]) == list(asked)
        # One whole prompt and one sampled token per question.
        assert body["usage"]["input_tokens"] == sum(expected[n][1] for n in asked)
        assert body["usage"]["output_tokens"] == len(asked)
        for name in asked:
            probs = expected[name][0]
            answer = body["answers"][name]["probabilities"]
            if name == "refund":
                # A noul answers yes, no; its prompt lists false before true.
                answer = {key: answer[key] for key in ("no", "yes")}
            elif name == "team":
                assert list(answer) == list(OPTIONS["team"])
            # The mask must matter, or the comparison proves nothing.
            assert (causal[name] - probs).abs().max() > 3 * ATOL, name
            assert list(answer.values()) == pytest.approx(probs.tolist(), abs=ATOL)
            assert body["diagnostics"][name]["label_mass"] == 1.0


def test_decisions(server):
    response = requests.post(
        server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "input": "The package arrived with a broken screen.",
            "questions": [
                {"type": "predicate", "instructions": "Is the screen broken?"},
                {
                    "type": "choice",
                    "instructions": "Which department should handle this?",
                    "choices": [{"value": "returns"}, {"value": "billing"}],
                },
            ],
        },
    )
    assert response.status_code == 200, response.text
    predicate, choice = response.json()["answers"]
    assert 0.0 <= predicate["probability"] <= 1.0
    probabilities = [p["probability"] for p in choice["probabilities"]]
    assert [p["value"] for p in choice["probabilities"]] == ["returns", "billing"]
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-4)


def test_raw_completion_stops_after_one_token(server):
    response = requests.post(
        server.url_for("v1/completions"),
        json={"model": MODEL_NAME, "prompt": "Is the screen broken?", "max_tokens": 4},
    )
    assert response.status_code == 200, response.text
    assert response.json()["usage"]["completion_tokens"] == 1


def test_packed_read_matches_a_dense_mask(packed_server, checkpoint):
    """With packed reads on, the questions of a request run in one forward.
    Each answer is the one Transformers gives for the packed prompt under a
    dense attention mask, and not the one for the question's own prompt."""
    plain, _ = hf_probabilities(checkpoint)

    def decide(questions: dict[str, Any]) -> dict:
        response = requests.post(
            packed_server.url_for("v1/systemone"),
            json={"model": MODEL_NAME, "state": STATE, "questions": questions},
        )
        assert response.status_code == 200, response.text
        return response.json()

    def probabilities(body: dict, name: str) -> list[float]:
        answer = body["answers"][name]["probabilities"]
        if name == "refund":
            answer = {key: answer[key] for key in ("no", "yes")}
        return list(answer.values())

    # One read of two questions is a step inside a captured CUDA graph. One
    # read of three is too many tokens for one.
    for names, in_graph in ((["refund", "team"], True), (list(QUESTIONS), False)):
        packed, input_tokens = hf_packed_probabilities(checkpoint, names)
        assert (input_tokens <= 2 * STEP) == in_graph
        body = decide({name: QUESTIONS[name] for name in names})
        assert body["usage"]["input_tokens"] == input_tokens
        assert body["usage"]["output_tokens"] == 1
        for name in names:
            # Packing must matter, or the comparison proves nothing.
            assert (plain[name][0] - packed[name]).abs().max() > 3 * ATOL, name
            assert probabilities(body, name) == pytest.approx(
                packed[name].tolist(), abs=ATOL
            )

    # A question with more options than a prompt row scores ends its read, so
    # here each question is alone in a read. It keeps the layout, and the
    # second one the answer it has in the read of three.
    lone = {
        name: hf_packed_probabilities(checkpoint, [name]) for name in ("plan", "refund")
    }
    body = decide({"plan": PLAN, "refund": QUESTIONS["refund"]})
    assert body["usage"]["input_tokens"] == sum(n for _, n in lone.values())
    assert body["usage"]["output_tokens"] == 2
    for name, (expected, _) in lone.items():
        assert probabilities(body, name) == pytest.approx(
            expected[name].tolist(), abs=ATOL
        )
    torch.testing.assert_close(
        lone["refund"][0]["refund"], packed["refund"], rtol=0, atol=1e-4
    )

    # A request with one question reads the question's own prompt.
    body = decide({"refund": QUESTIONS["refund"]})
    assert body["usage"]["input_tokens"] == plain["refund"][1]
    assert probabilities(body, "refund") == pytest.approx(
        plain["refund"][0].tolist(), abs=ATOL
    )
    # A raw request cannot show that its lengths add up to its prompt.
    assert "add up to the prompt" in raw_layout_error(packed_server)


def raw_layout_error(server) -> str:
    """The 400 error of a raw completion that sends the layout of a packed read."""
    response = requests.post(
        server.url_for("v1/completions"),
        json={
            "model": MODEL_NAME,
            "prompt": [1, 2, 3, 4],
            "max_tokens": 1,
            "vllm_xargs": {"segment_lengths": [2, 2]},
        },
    )
    assert response.status_code == 400, response.text
    return response.json()["error"]["message"]


def test_raw_layout_needs_packed_reads(server):
    assert "packed_read is off" in raw_layout_error(server)
