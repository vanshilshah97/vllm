# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional Ministral backbone of NemotronForDecision checkpoints."""

from collections.abc import Iterable
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.model_executor.models.mistral import MistralAttention
from vllm.model_executor.models.nemotron_packed_layout import packed_read
from vllm.model_executor.models.nemotron_packed_read import (
    NemotronPackedReadBackend,
    NemotronPackedReadModelState,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.model_states.interface import ModelState


class NemotronDecisionAttention(MistralAttention):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("attn_type") == AttentionType.ENCODER_ONLY and packed_read(
            kwargs["config"]
        ):
            # The questions of a request are read in one forward. Otherwise
            # the layer keeps the backend the selector chooses.
            kwargs["attn_backend"] = NemotronPackedReadBackend
        super().__init__(**kwargs)

    def _get_llama_4_attn_scale(self, positions: torch.Tensor) -> torch.Tensor:
        # Ministral3 rounds the positional scale to the query dtype before
        # multiplying. Beyond the original context length this matters for BF16.
        return super()._get_llama_4_attn_scale(positions).to(self.rotary_emb.dtype)


class NemotronDecisionDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config, prefix=prefix, attn_layer_type=NemotronDecisionAttention
        )


class NemotronForDecision(LlamaForCausalLM):
    """Score the final prompt position with the checkpoint's vocabulary head."""

    hf_to_vllm_mapper = LlamaForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"encoder.": "model.", "diffusion_head.": "lm_head."}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=NemotronDecisionDecoderLayer,
        )
        if packed_read(vllm_config.model_config.hf_config):
            # Only then does the model give its model state; otherwise the
            # model runner resolves the stock encoder-only one.
            self.get_model_state_cls = self._packed_read_model_state_cls

    @staticmethod
    def _packed_read_model_state_cls() -> type[ModelState]:
        return NemotronPackedReadModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
