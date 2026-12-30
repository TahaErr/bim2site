"""Hybrid selector that starts at the greedy choice (addendum C change 3c, 21 Dec 2026).

ResidualSelectorPolicy: stable-baselines3 ActorCriticPolicy on SelectEnv's (16, 8) candidate rows whose logits are a
fixed greedy prior plus a learned residual: prior_i = -path_i / TAU_M - FINISHED_OFFSET x finished_i, padding rows
get -1e8; the residual head (action_net) starts at zero, so the untrained policy's deterministic choice is the greedy
rule's (dr_policies.greedy_choice on rows sorted by path) and PPO learns only departures from it (residual policy
learning, Silver et al. 2018; Johannink et al. 2019).
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dr_env as E  # noqa: E402
from stable_baselines3.common.policies import ActorCriticPolicy  # noqa: E402

TAU_M = 0.25
FINISHED_OFFSET = 20.0
PAD_FILL = -1e8
F_PATH, F_FINISHED, F_PAD = 0, 5, E.CAND_FEATS - 1


def greedy_prior(obs: torch.Tensor) -> torch.Tensor:
    """(B, 16) prior logits from (B, 16, 8) candidate rows (module docstring)."""
    path_m = obs[:, :, F_PATH] * E.FEAT_SCALE_M
    prior = -path_m / TAU_M - FINISHED_OFFSET * obs[:, :, F_FINISHED]
    return prior.masked_fill(obs[:, :, F_PAD] > 0.5, PAD_FILL)


class ResidualSelectorPolicy(ActorCriticPolicy):
    """Greedy prior + zero-initialised residual head (module docstring)."""

    _prior = None

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        nn.init.zeros_(self.action_net.weight)
        nn.init.zeros_(self.action_net.bias)

    def _set_prior(self, obs):
        self._prior = greedy_prior(obs.float())

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        if self._prior is not None:
            logits = logits + self._prior
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, deterministic: bool = False):
        self._set_prior(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._set_prior(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs):
        self._set_prior(obs)
        return super().get_distribution(obs)


POLICY_KWARGS = {"net_arch": {"pi": [128, 128], "vf": [128, 128]}}
