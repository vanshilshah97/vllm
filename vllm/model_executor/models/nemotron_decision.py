# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional Ministral backbone of NemotronForDecision checkpoints."""

from collections.abc import Iterable

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.model_executor.models.mistral import MistralAttention
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper


class NemotronDecisionAttention(MistralAttention):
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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
