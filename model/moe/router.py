"""Top-k MoE router (the "gate").

The router is a single small linear layer ``logits = x @ W_routerᵀ`` followed by
a top-k selection. It decides, per token, which experts run and with what
combine weight. It is **replicated** across the tensor-parallel group (every TP
rank holds the full gate and, without sequence parallelism, sees identical
tokens, so it produces identical routing) — only the experts themselves are
sharded.

The router also owns the load-balancing machinery: the auxiliary loss and the
optional z-loss. Their gradients are injected during the main backward via
:class:`MoEAuxLossAutoScaler`, so the router learns to spread tokens evenly
without the aux loss ever being added to the scalar training loss.

**Sequence-partitioned routing.** With the all-to-all dispatcher and TP > 1,
the sequence is *not* gathered before the router: each TP rank routes only its
own ``1/tp`` shard of the tokens. The router weight is still replicated, but
three things now span the TP group, as in Megatron:

* the aux loss's per-expert token counts are summed over TP, and its token
  total is ``T_local · tp``. The probability sums stay local, so each rank
  holds the share of the full-sequence loss that comes from its own tokens;
* the z-loss coefficient is divided by ``tp``, turning each rank's mean over
  its shard into its share of the mean over the sequence;
* the router weight is tagged ``sequence_parallel``, so its gradient (a
  partial sum, like a LayerNorm's under SP) is summed over TP.

**Token dropping.** With ``moe_expert_capacity_factor`` each expert keeps at
most ``capacity`` of this rank's tokens, after the top-k; with
``moe_pad_expert_input_to_capacity`` exactly that many (see
:func:`~model.moe.moe_utils.apply_router_token_dropping`).

Trimmed from ``megatron/core/transformer/moe/router.py``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .. import parallel_state as mpu
from ..config import TransformerConfig
from ..nvtx import nvtx_range
from .moe_utils import (
    MoEAuxLossAutoScaler,
    apply_router_token_dropping,
    compiled_route,
    compute_aux_loss_scores,
    get_capacity,
    save_aux_loss_for_logging,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
    z_loss_func,
)


class TopKRouter(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.num_experts = config.num_moe_experts
        self.topk = config.moe_router_topk
        self.score_function = config.moe_router_score_function
        self.use_pre_softmax = config.moe_router_pre_softmax
        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.z_loss_coeff = config.moe_z_loss_coeff

        # Gate weight kept in fp32 for stable routing; replicated on every rank.
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.d_model))
        nn.init.normal_(self.weight, mean=0.0, std=config.init_std)

        self.tp_size = mpu.get_tensor_model_parallel_world_size()
        self.sequence_partitioned = (
            config.moe_token_dispatcher_type == "alltoall" and self.tp_size > 1
        )
        if self.sequence_partitioned:
            self.weight.sequence_parallel = True

    def capacity(self, num_tokens: int) -> int | None:
        """Rows per expert from this rank's ``num_tokens`` tokens; ``None`` when dropless."""
        if self.config.moe_expert_capacity_factor is None:
            return None
        return get_capacity(
            num_tokens, self.topk, self.num_experts, self.config.moe_expert_capacity_factor
        )

    def _apply_token_dropping(
        self, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = self.capacity(probs.shape[0])
        if capacity is None:
            return probs, routing_map
        return apply_router_token_dropping(
            probs,
            routing_map,
            capacity,
            self.config.moe_token_drop_policy,
            self.config.moe_pad_expert_input_to_capacity,
        )

    def gating(self, x: torch.Tensor) -> torch.Tensor:
        """Router logits, computed in fp32 regardless of the activation dtype."""
        return F.linear(x.float(), self.weight.float())

    def _apply_z_loss(self, logits: torch.Tensor) -> torch.Tensor:
        if self.z_loss_coeff is not None and self.z_loss_coeff > 0 and self.training:
            coeff = self.z_loss_coeff
            if self.sequence_partitioned:
                coeff = coeff / self.tp_size
            z_loss = z_loss_func(logits, coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
        return logits

    def _apply_aux_loss(
        self, probs: torch.Tensor, logits: torch.Tensor, routing_map: torch.Tensor
    ) -> torch.Tensor:
        """Attach the load-balancing loss's gradient to ``probs``.

        ``probs`` is returned to the MoE layer and used to combine the expert
        outputs, so it is on the path to the model output. Routing the aux-loss
        gradient through it (via the autoscaler) means the aux loss trains the
        gate during the ordinary backward pass.
        """
        if not (self.training and self.aux_loss_coeff > 0):
            return probs

        scores, aux_routing_map = compute_aux_loss_scores(
            logits, self.topk, self.score_function
        )
        tokens_per_expert = aux_routing_map.sum(dim=0)
        num_tokens = logits.shape[0]
        sequence_probs = None
        if self.sequence_partitioned:
            # One all-reduce carries what the loss needs (the counts) and what
            # only the logged value needs (the probability sums, detached).
            stats = torch.cat([tokens_per_expert.float(), scores.detach().sum(dim=0)])
            dist.all_reduce(stats, group=mpu.get_tensor_model_parallel_group())
            tokens_per_expert = stats[: self.num_experts]
            sequence_probs = stats[self.num_experts :].unsqueeze(0)
            num_tokens = num_tokens * self.tp_size
        aux_loss = switch_load_balancing_loss_func(
            probs=scores,
            tokens_per_expert=tokens_per_expert,
            total_num_tokens=num_tokens,
            topk=self.topk,
            num_experts=self.num_experts,
            moe_aux_loss_coeff=self.aux_loss_coeff,
        )
        if sequence_probs is None:
            save_aux_loss_for_logging(aux_loss / self.aux_loss_coeff)
        else:
            # This rank's aux_loss is only its tokens' share; log the whole
            # sequence's, as the all-gather path does.
            save_aux_loss_for_logging(
                switch_load_balancing_loss_func(
                    probs=sequence_probs,
                    tokens_per_expert=tokens_per_expert,
                    total_num_tokens=num_tokens,
                    topk=self.topk,
                    num_experts=self.num_experts,
                    moe_aux_loss_coeff=1.0,
                )
            )
        probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)
        return probs

    def _forward_compiled(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Same routing as the eager path, traced into one fused graph."""
        aux_coeff = self.aux_loss_coeff if self.training else 0.0
        z_coeff = (self.z_loss_coeff or 0.0) if self.training else 0.0
        with nvtx_range("route-compiled"):
            probs, routing_map, side_loss, aux_loss_unscaled = compiled_route(
                x,
                self.weight,
                self.topk,
                self.score_function,
                self.use_pre_softmax,
                aux_coeff,
                z_coeff,
                self.capacity(x.shape[0]),
                self.config.moe_token_drop_policy,
                self.config.moe_pad_expert_input_to_capacity,
            )
        if aux_loss_unscaled is not None:
            save_aux_loss_for_logging(aux_loss_unscaled)
        if side_loss is not None:
            probs = MoEAuxLossAutoScaler.apply(probs, side_loss)
        return probs, routing_map

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route a ``(num_tokens, d_model)`` batch of tokens.

        Returns ``(probs, routing_map)`` both shaped ``(num_tokens, num_experts)``:
        the sparse combine weights and the boolean expert-selection mask.
        """
        if self.config.moe_compile_routing:
            return self._forward_compiled(x)
        with nvtx_range("gating"):
            logits = self.gating(x)
        with nvtx_range("z-loss"):
            logits = self._apply_z_loss(logits)
        with nvtx_range("topk"):
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.use_pre_softmax,
                score_function=self.score_function,
            )
        with nvtx_range("token-dropping"):
            probs, routing_map = self._apply_token_dropping(probs, routing_map)
        # The aux loss recomputes its routing from the logits, so it sees every
        # token's choice, dropped or not (as in Megatron).
        with nvtx_range("aux-loss"):
            probs = self._apply_aux_loss(probs, logits, routing_map)
        return probs, routing_map
