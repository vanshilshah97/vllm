# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The layout of a packed read of NemotronForDecision: the questions of one
request in one bidirectional forward.

A packed prompt contains the shared template header and state tokens, then
what is left of each question's prompt. The shared tokens attend to
themselves. Each question attends to the shared tokens and to itself, never to
another question, at the positions it has in its own prompt.

A packed read is not the same computation as one read per question: there the
shared tokens also attend to the question."""

from collections.abc import Sequence
from typing import TypeGuard

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor

SEGMENT_LENGTHS = "segment_lengths"
"""`SamplingParams.extra_args` key of a packed read: the number of shared
tokens, then of each question's tokens."""

MAX_KEY_ROWS = 1 << 20
"""Most key rows one attention call gathers, and one packed read in all (see
`key_rows`). With the Ministral 3 default of 8 key-value heads of 128
dimensions in bfloat16, that is 2 GiB of keys and 2 GiB of values."""

PACKED_READ = "packed_read"
"""HF config attribute that turns packed reads on: JSON true or false in the
checkpoint's `config.json` or in `--hf-overrides`."""


def packed_read(hf_config: object) -> bool:
    """Whether the questions of a request share one read. Without the
    attribute each question is one read of its own prompt."""
    value = getattr(hf_config, PACKED_READ, False)
    if not isinstance(value, bool):
        raise ValueError(
            f"NemotronForDecision takes {PACKED_READ} as JSON true or false "
            f"(lowercase, not quoted), not {value!r} ({type(value).__name__})."
        )
    return value


def check_packed_read_key(hf_config: object) -> None:
    """Refuse a key that is `PACKED_READ` but for its case, a hyphen or a
    plural. It would be ignored, and the server would start with the other
    read than the one asked for."""
    for name in vars(hf_config):
        spelled = name.lower().replace("-", "_").removesuffix("s")
        if name != PACKED_READ and spelled == PACKED_READ:
            raise ValueError(
                f"NemotronForDecision reads {PACKED_READ}, so {name!r} would be "
                f"ignored. Spell the key {PACKED_READ} in --hf-overrides and in "
                "the checkpoint's config.json."
            )


def key_rows(lengths: Sequence[int]) -> int:
    """The key rows the attention gathers for a packed read: the shared tokens
    for themselves and once more for every question, and each question's own."""
    return lengths[0] * len(lengths) + sum(lengths[1:])


def _is_layout(lengths: object) -> TypeGuard[list[int]]:
    return (
        isinstance(lengths, list)
        and len(lengths) >= 2
        and all(type(n) is int and n > 0 for n in lengths)
        and key_rows(lengths) <= MAX_KEY_ROWS
    )


def segment_lengths(
    params: SamplingParams | None, prompt_token_ids: Sequence[int] | None
) -> list[int] | None:
    """The segment lengths a request sends, when they are a layout of its
    prompt, else None. `NemotronPackedReadValidator` refuses the other
    requests that send the key before they reach the engine."""
    extra_args = params.extra_args if params is not None else None
    lengths = extra_args.get(SEGMENT_LENGTHS) if extra_args else None
    if (
        _is_layout(lengths)
        and prompt_token_ids is not None
        and sum(lengths) == len(prompt_token_ids)
    ):
        return lengths
    return None


class _SegmentLengthsValidator(LogitsProcessor):
    """Checks the `SEGMENT_LENGTHS` of a request when it is admitted, and
    leaves the logits as they are. The model's config registers the subclass
    for the read the server does."""

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        return logits


class NemotronOneReadValidator(_SegmentLengthsValidator):
    """Packed reads are off, and the engine would read a packed prompt as a
    plain one."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if SEGMENT_LENGTHS in (sampling_params.extra_args or {}):
            raise ValueError(
                f"NemotronForDecision takes {SEGMENT_LENGTHS} only with packed "
                f"reads, and {PACKED_READ} is off on this server."
            )


class NemotronPackedReadValidator(_SegmentLengthsValidator):
    """Packed reads are on. A request's lengths have to be a layout of its
    whole prompt. Only the sampling params are seen here, so the prompt length
    is taken from the prompt rows the request scores: they end one row before
    the last prompt token, which the input processor checks."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra_args = sampling_params.extra_args or {}
        if SEGMENT_LENGTHS not in extra_args:
            return
        lengths = extra_args[SEGMENT_LENGTHS]
        if not _is_layout(lengths):
            raise ValueError(
                f"NemotronForDecision takes {SEGMENT_LENGTHS} as the number of "
                "shared tokens, then of each question's tokens: two or more "
                f"positive integers that gather at most {MAX_KEY_ROWS} key rows."
            )
        rows = sampling_params.prompt_logprob_token_ids
        start = sampling_params.prompt_logprob_start or 0
        if rows is None or start + len(rows) + 1 != sum(lengths):
            raise ValueError(
                f"NemotronForDecision takes {SEGMENT_LENGTHS} that add up to the "
                "prompt length, which a packed read gives with the prompt rows "
                "it scores: prompt_logprob_start plus the rows of "
                "prompt_logprob_token_ids plus 1."
            )


def segment_positions(lengths: Sequence[int]) -> torch.Tensor:
    """The position of every token: each question restarts after the shared
    tokens."""
    shared = lengths[0]
    return torch.cat(
        [torch.arange(shared)] + [torch.arange(shared, shared + n) for n in lengths[1:]]
    )


def packed_sequences(
    query_start_loc: Sequence[int], layouts: Sequence[Sequence[int] | None]
) -> tuple[list[int], list[int], np.ndarray]:
    """The query length, key length and key rows of each attention sequence.

    A request without a layout is one sequence over its rows. A packed read is
    one sequence for its shared tokens and one per question, whose keys are the
    shared rows followed by the question's own. The sequences' queries are the
    step's rows in order."""
    q_lens: list[int] = []
    k_lens: list[int] = []
    kv_rows: list[np.ndarray] = []
    for start, end, lengths in zip(query_start_loc, query_start_loc[1:], layouts):
        if lengths is None:
            q_lens.append(end - start)
            k_lens.append(end - start)
            kv_rows.append(np.arange(start, end))
            continue
        shared = np.arange(start, start + lengths[0])
        q_lens.append(lengths[0])
        k_lens.append(lengths[0])
        kv_rows.append(shared)
        start += lengths[0]
        for n in lengths[1:]:
            q_lens.append(n)
            k_lens.append(lengths[0] + n)
            kv_rows += [shared, np.arange(start, start + n)]
            start += n
    return q_lens, k_lens, np.concatenate(kv_rows)


def sequence_groups(k_lens: Sequence[int], max_key_rows: int) -> list[tuple[int, int]]:
    """Consecutive sequences `[first, last)` for one attention call each, so
    that a call gathers at most `max_key_rows` key rows (or one sequence)."""
    groups: list[tuple[int, int]] = []
    first = rows = 0
    for i, k_len in enumerate(k_lens):
        if i > first and rows + k_len > max_key_rows:
            groups.append((first, i))
            first, rows = i, 0
        rows += k_len
    groups.append((first, len(k_lens)))
    return groups
