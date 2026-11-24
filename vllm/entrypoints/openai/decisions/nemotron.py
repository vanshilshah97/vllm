# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NemotronForDecision prompt, built from the checkpoint's decision files."""

import json
from bisect import bisect_right
from typing import Any

import regex as re
from jinja2 import TemplateError
from tokenizers import Encoding
from transformers.decision import Question as CheckpointQuestion
from transformers.decision import label_token_ids

from vllm.config import ModelConfig
from vllm.model_executor.models.nemotron_packed_layout import packed_read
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
        # Only a packed read shares tokens. Without one the end of the state
        # is not looked for, at startup or in a request.
        self.wrapper = (
            self._template_wrapper() if packed_read(model_config.hf_config) else None
        )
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

    def _render(self, content: str) -> str:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=self.template,
            decision_content=content,
            tokenize=False,
        )
        assert isinstance(text, str)
        return text

    def _template_wrapper(self) -> tuple[str, str] | None:
        """The template's text on either side of its decision JSON. A render
        has to match this wrapper before its state is shared."""
        content = '{"state": null, "question": "", "options": []}'
        try:
            text = self._render(content)
        except (TemplateError, ValueError, TypeError, LookupError):
            return None
        before, found, after = text.partition(content)
        return (before, after) if found and content not in after else None

    def _sanitized_state_cut(self, ids: list[int], state_prefix: str) -> int:
        """The number of whole tokens through the state, found in the ids
        `token_ids` gives, which come without offsets. This needs a tokenizer
        that decodes losslessly, as a byte-level one does."""
        decode = self.tokenizer.decode
        text = decode(ids)
        if not text.startswith(state_prefix + ', "question": '):
            return 0
        end = len(state_prefix)
        cut = bisect_right(range(len(ids)), end, key=lambda n: len(decode(ids[:n]))) - 1
        if not 0 < cut < len(ids) - 1:
            return 0
        head = decode(ids[:cut])
        next_head = decode(ids[: cut + 1])
        if (
            len(head) <= end < len(next_head)
            and text.startswith(next_head)
            and head + decode(ids[cut:]) == text
        ):
            return cut
        return 0

    @staticmethod
    def _state_cut(encoding: Encoding, end: int) -> int:
        """The number of whole tokens before the character at `end`."""
        cut = encoding.char_to_token(end)
        if cut is None or cut <= 0:
            return 0
        current = encoding.token_to_chars(cut)
        previous = encoding.token_to_chars(cut - 1)
        if (
            current
            and previous
            and previous[1] <= end
            and current[0] <= end < current[1]
        ):
            return cut
        return 0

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
    ) -> tuple[list[list[int]], int]:
        """The prompts of `questions` about one state, as `token_ids` gives
        them, tokenized together: a fast tokenizer encodes a batch in parallel.
        Text that holds a control token or a marker is left to `token_ids`,
        which reads those as text.

        Also the number of whole tokens through the serialized state, which a
        packed read shares: 0 without a `wrapper`, as with packed reads off,
        and when the end of the state cannot be verified."""
        shared, *rests = self._contents(state, questions)
        if len(rests) < 2:
            return [self.token_ids(state, q) for q in questions], 0
        # The state is searched once, and each question with the end of the
        # state, where a token it ends could start.
        seam = shared[max(len(shared) - self.overlap, 0) :]
        wrapper = self.wrapper
        if self._has_control(shared) or any(
            self._has_control(seam + rest) for rest in rests
        ):
            prompts = [self.token_ids(state, q) for q in questions]
            if wrapper is None:
                return prompts, 0
            # Sanitizing drops the two marker characters from the user's text.
            state_prefix = shared.replace("\U000f0000", "").replace("\U000f0001", "")
            cut = self._sanitized_state_cut(prompts[0], wrapper[0] + state_prefix)
            # The token that holds the comma after the state starts every
            # question, so prompts equal through it have the same cut.
            through_comma = prompts[0][: cut + 1]
            if cut and all(ids[: cut + 1] == through_comma for ids in prompts[1:]):
                return prompts, cut
            return prompts, 0
        texts = []
        for rest in rests:
            text = self._render(shared + rest)
            if wrapper and text != wrapper[0] + shared + rest + wrapper[1]:
                wrapper = None
            texts.append(text)
        # The comma after the state belongs to the question, also when one
        # token holds it and the end of the state.
        state_end = len(wrapper[0]) + len(shared) if wrapper else None
        prompts = []
        cuts: list[int] = []
        start = size = 0
        for end, text in enumerate(texts, 1):
            size += len(text)
            if size >= self.BATCH_CHARS or end == len(texts):
                batch = self.tokenizer(texts[start:end], add_special_tokens=False)
                prompts += map(self._checked, batch["input_ids"])
                if state_end is not None and batch.encodings:
                    cuts += [self._state_cut(enc, state_end) for enc in batch.encodings]
                start, size = end, 0
        if len(cuts) == len(prompts) and len(set(cuts)) == 1 and (cut := cuts[0]):
            prefix = prompts[0][:cut]
            if all(cut < len(ids) - 1 and ids[:cut] == prefix for ids in prompts):
                return prompts, cut
        return prompts, 0
