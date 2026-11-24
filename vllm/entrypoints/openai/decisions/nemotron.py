# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NemotronForDecision prompt, built from the checkpoint's decision files."""

import json
from typing import Any

import regex as re
from transformers.decision import Question as CheckpointQuestion
from transformers.decision import label_token_ids

from vllm.config import ModelConfig
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
from vllm.tokenizers import TokenizerLike
from vllm.transformers_utils.repo_utils import get_hf_file_bytes, get_hf_file_to_dict

from .question_types import Question, StructuredDecisionError


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class NemotronDecisionPrompt:
    """One prompt per question, as the checkpoint's reference code builds it:
    `decision_template.jinja` around a JSON object holding the state, the
    question and its coded options, ending in the mask token whose position is
    read. `decision.json` names the codes of each question type."""

    NOUL_OPTIONS = ["false", "true"]
    NOUL_MEANINGS = {
        "false": "No, the condition does not hold.",
        "true": "Yes, the condition holds.",
    }
    #: A tokenizer call holds the encodings of all its prompts at once, so a
    #: call ends with the prompt that takes it past this much text.
    BATCH_CHARS = 1 << 20

    def __init__(self, model_config: ModelConfig, tokenizer: TokenizerLike):
        model, revision = model_config.model, model_config.revision
        config = get_hf_file_to_dict("decision.json", model, revision)
        template = get_hf_file_bytes("decision_template.jinja", model, revision)
        if config is None or template is None:
            raise ValueError(
                "NemotronForDecision needs the checkpoint's decision.json and "
                "decision_template.jinja"
            )
        if config["noul_options"] != self.NOUL_OPTIONS:
            raise ValueError("NemotronForDecision codes false before true")
        self.template = template.decode()
        self.tokenizer = tokenizer
        self.mask_token_id: int = model_config.hf_config.mask_token_id
        self.max_questions: int = config["max_questions"]
        self.max_input_tokens: int = config["max_input_tokens"]
        self.temperature: dict[str, float] = config.get("temperature", {})
        # A read returns the logprobs of at most MAX_LOGPROB_TOKEN_IDS codes.
        self.labels: dict[str, list[str]] = {
            kind: labels[:MAX_LOGPROB_TOKEN_IDS]
            for kind, labels in config["labels"].items()
        }
        self.codes = {
            kind: label_token_ids(tokenizer, tuple(labels))
            for kind, labels in self.labels.items()
        }
        # What `sanitize_control_tokens` changes in the user's text: it reads a
        # control token, which is an added token, as text, and it drops the
        # private-use characters that mark such a token. The two patterns stay
        # apart: as one pattern the search is far slower.
        added = list(tokenizer.get_added_vocab())
        self.controls = re.compile("|".join(map(re.escape, added)) or "(?!)")
        self.markers = re.compile("[\U000f0000-\U000ffffd]")
        # As much of a text as an added token that ends in the next text takes.
        self.overlap = max(map(len, added), default=1) - 1

    @staticmethod
    def from_decisions(question: Question) -> tuple[str, Any]:
        """The type and criteria of a /v1/decisions choice or score, which
        arrives as the labelled choice `adapters.make_read_question` builds: a
        choice with JSON-encoded values, a score with its level labels. The
        model then reads what it reads for the same question on /v1/systemone.
        A predicate arrives as the noul question it is there.

        A score whose level labels are distinct and each `true`, `false` or a
        double-quoted JSON string arrives as the choice between those values
        does, and is read as that choice."""
        options = question.options
        encoded = [o.name for o in options]
        try:
            values = [json.loads(name) for name in encoded]
        except (ValueError, RecursionError):
            values = []
        # A choice has distinct values, each a string or a boolean.
        if (
            values
            and len(set(encoded)) == len(encoded)
            and all(
                isinstance(value, (str, bool)) and _dumps(value) == name
                for value, name in zip(values, encoded)
            )
        ):
            names = [
                value if isinstance(value, str) else name
                for value, name in zip(values, encoded)
            ]
            if len(set(names)) != len(names):
                # Keep true and "true" apart.
                names = encoded
            return "choice", {
                name: o.description or None for name, o in zip(names, options)
            }
        return "score", [
            f"{o.name}: {o.description}" if o.description else o.name for o in options
        ]

    def checkpoint_question(self, question: Question) -> CheckpointQuestion:
        """The question with the options, codes and meanings the model reads."""
        if question.raw is None:
            instructions = question.instructions
            kind, criteria = self.from_decisions(question)
        else:
            kind = question.type.name
            instructions, criteria = question.raw
        if kind == "noul":
            options = self.NOUL_OPTIONS
            meanings = [
                (criteria or {}).get(option, self.NOUL_MEANINGS[option])
                for option in options
            ]
        elif kind == "choice":
            options, meanings = list(criteria), list(criteria.values())
        else:
            options, meanings = [str(i) for i in range(len(criteria))], list(criteria)
        labels = self.labels[kind]
        if len(options) > len(labels):
            raise StructuredDecisionError(
                f"question {question.id!r}: at most {len(labels)} options for "
                "this model"
            )
        return CheckpointQuestion(
            question.id, kind, instructions, options, labels[: len(options)], meanings
        )

    @staticmethod
    def _contents(state: str, questions: list[CheckpointQuestion]) -> list[str]:
        """What every question's content starts with, then the rest of each."""
        rests = []
        for question in questions:
            options = [
                {"code": code, "label": option, "meaning": meaning}
                for code, option, meaning in zip(
                    question.labels, question.options, question.descriptions
                )
            ]
            rests.append(
                f', "question": {_dumps(question.instructions)}, '
                f'"options": {_dumps(options)}}}'
            )
        return [f'{{"state": {state}', *rests]

    def _has_control(self, text: str) -> bool:
        return bool(self.controls.search(text) or self.markers.search(text))

    def _checked(self, ids: list[int]) -> list[int]:
        if ids[-1:] != [self.mask_token_id] or ids.count(self.mask_token_id) != 1:
            raise ValueError("decision_template.jinja must end in its only mask token")
        return ids

    def token_ids(self, state: str, question: CheckpointQuestion) -> list[int]:
        """The prompt of one question. `state` is the state as JSON text."""
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=self.template,
            decision_content="".join(self._contents(state, [question])),
            sanitize_control_tokens=True,
            return_dict=False,
        )
        assert isinstance(ids, list)
        return self._checked(ids)

    def batch_token_ids(
        self, state: str, questions: list[CheckpointQuestion]
    ) -> list[list[int]]:
        """The prompts of `questions` about one state, as `token_ids` gives
        them, tokenized together: a fast tokenizer encodes a batch in parallel.
        Text that holds a control token or a marker is left to `token_ids`,
        which reads those as text."""
        shared, *rests = self._contents(state, questions)
        # The state is searched once, and each question with the end of the
        # state, where a token it ends could start.
        seam = shared[max(len(shared) - self.overlap, 0) :]
        if (
            len(rests) < 2
            or self._has_control(shared)
            or any(self._has_control(seam + rest) for rest in rests)
        ):
            return [self.token_ids(state, q) for q in questions]
        texts = []
        for rest in rests:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": ""}],
                chat_template=self.template,
                decision_content=shared + rest,
                tokenize=False,
            )
            assert isinstance(text, str)
            texts.append(text)
        prompts: list[list[int]] = []
        start = size = 0
        for end, text in enumerate(texts, 1):
            size += len(text)
            if size >= self.BATCH_CHARS or end == len(texts):
                batch = self.tokenizer(texts[start:end], add_special_tokens=False)
                prompts += map(self._checked, batch["input_ids"])
                start, size = end, 0
        return prompts
