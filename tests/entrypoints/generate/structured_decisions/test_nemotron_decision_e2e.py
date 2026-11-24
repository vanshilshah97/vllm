# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone and /v1/decisions on NemotronForDecision, served from a random
two-layer checkpoint and compared with Transformers' Ministral3 read without a
causal mask."""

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
# What each question's prompt lists: the option labels and their meanings.
OPTIONS = {
    "refund": {"false": "They do not.", "true": "They want a refund."},
    "team": QUESTIONS["team"]["criteria"],
    "mood": {"0": "calm", "1": "irritated", "2": "angry"},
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


def hf_probabilities(path) -> tuple[dict, dict]:
    """Each question's option probabilities and prompt token count from
    Transformers, read at the mask without a causal mask, and the option
    probabilities with one."""
    from transformers import AutoTokenizer, Ministral3ForCausalLM
    from transformers.models.ministral3 import modeling_ministral3 as hf

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = Ministral3ForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    codes = tokenizer.convert_tokens_to_ids(CODES)

    def run(name: str) -> tuple[torch.Tensor, int]:
        options = [
            {"code": code, "label": label, "meaning": meaning}
            for code, (label, meaning) in zip(CODES, OPTIONS[name].items())
        ]
        content = (
            f'{{"state": {json.dumps(STATE)}, "question": '
            f"{json.dumps(QUESTIONS[name]['instructions'])}, "
            f'"options": {json.dumps(options)}}}'
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=TEMPLATE,
            decision_content=content,
            sanitize_control_tokens=True,
            return_dict=False,
        )
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        temperature = SCORE_TEMPERATURE if name == "mood" else 1.0
        return (logits[codes[: len(options)]] / temperature).softmax(-1), len(ids)

    causal = {name: run(name)[0] for name in QUESTIONS}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(hf, "create_causal_mask", lambda **kwargs: None)
        return {name: run(name) for name in QUESTIONS}, causal


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("decision-model")
    build_tiny_checkpoint(path)
    return path


@pytest.fixture(scope="module")
def server(checkpoint):
    args = [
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
