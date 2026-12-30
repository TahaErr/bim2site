"""Networks of the e2e_mask arm (addendum C change 3, 21 Dec 2026).

MaskedMultiInputPolicy: stable-baselines3's MultiInputActorCriticPolicy whose action logits get -1e8 on headings the
observation's heading flags mark blocked (vec[VEC_DIM:VEC_DIM + 8], from the online map only; Huang and Ontanon 2022,
invalid action masking); when every heading is blocked, none is masked. The mask acts in rollouts, in the PPO loss
(evaluate_actions) and in predict, so training and testing see the same policy.
SmallMapExtractor: a 3 x 3 convolution stack for the 0.25 m map window (the Nature CNN's 8 x 8 stride-4 first layer
spans 2 m, about a passage between props) and a two-layer MLP for vec, concatenated.
expand_state: the weights of a policy for a policy of the same network with more map channels and vec entries at the
end (dr_env.NavEnv's memory_features). The map enters the network only in the extractor's first convolution (cnn.0) and
vec only in its first linear layer (mlp.0) (the mask reads vec directly, at unchanged places). Their weights get zero
columns for the new inputs, so the larger policy gives the source's logits and value whatever the new inputs hold. The
new weights still get gradients, because the layers after them are not zero. stable-baselines3 shares one extractor
between actor and critic, so this covers the critic too.
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dr_env as E  # noqa: E402
from stable_baselines3.common.policies import MultiInputActorCriticPolicy  # noqa: E402
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # noqa: E402

MASK_LO = E.VEC_DIM
MASK_HI = E.VEC_DIM + E.N_HEADINGS
MASK_FILL = -1e8


class SmallMapExtractor(BaseFeaturesExtractor):
    """map (C, 64, 64) uint8 -> conv3x3(16) pool conv3x3(32) pool conv3x3(32) pool -> FC 256; vec -> FC 64 x 2."""

    def __init__(self, observation_space, map_features: int = 256, vec_features: int = 64):
        ch = int(observation_space["map"].shape[0])
        side = int(observation_space["map"].shape[1])
        dim = int(observation_space["vec"].shape[0])
        super().__init__(observation_space, features_dim=map_features + vec_features)
        self.cnn = nn.Sequential(
            nn.Conv2d(ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * (side // 8) ** 2, map_features), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(dim, vec_features), nn.ReLU(), nn.Linear(vec_features, vec_features),
                                 nn.ReLU())

    def forward(self, obs):
        # SB3's preprocess_obs has already scaled the uint8 map to 0..1 (normalize_images); fix of 21 Dec 2026 01:35,
        # the first e2e_mask run divided by 255 a second time
        return torch.cat([self.cnn(obs["map"].float()), self.mlp(obs["vec"].float())], dim=1)


class MaskedMultiInputPolicy(MultiInputActorCriticPolicy):
    """MultiInputActorCriticPolicy with heading masking from the observation (module docstring)."""

    _mask = None

    def _set_mask(self, obs):
        flags = obs["vec"][:, MASK_LO:MASK_HI] > 0.5
        n = self.action_space.n
        if flags.shape[1] < n:                       # a stop action, if any, is never masked
            pad = torch.ones((flags.shape[0], n - flags.shape[1]), dtype=torch.bool, device=flags.device)
            flags = torch.cat([flags, pad], dim=1)
        none = ~flags.any(dim=1, keepdim=True)
        self._mask = flags | none

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        if self._mask is not None:
            logits = logits.masked_fill(~self._mask, MASK_FILL)
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, deterministic: bool = False):
        self._set_mask(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._set_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs):
        self._set_mask(obs)
        return super().get_distribution(obs)


POLICY_KWARGS = {"features_extractor_class": SmallMapExtractor, "net_arch": {"pi": [256], "vf": [256]}}
INPUT_LAYERS = ("features_extractor.cnn.0.weight", "features_extractor.mlp.0.weight")    # inputs in dimension 1


def expand_state(src: dict, dst: dict) -> tuple:
    """(state, grown): the state dict src for a policy with the state dict dst; grown = {key: [source inputs, inputs]}
    of the input layers with new zero columns after the source's. ValueError when the keys differ or a tensor has
    another shape in any other way."""
    if set(src) != set(dst):
        raise ValueError(f"the policies have different parameters: {sorted(set(src) ^ set(dst))}")
    state, grown = {}, {}
    for key, new in dst.items():
        old = src[key].detach()
        if old.shape == new.shape:
            state[key] = old.clone()
            continue
        n = old.shape[1] if old.dim() > 1 else 0
        if not (key.endswith(INPUT_LAYERS) and old.dim() == new.dim() and n < new.shape[1]
                and old.shape[0] == new.shape[0] and old.shape[2:] == new.shape[2:]):
            raise ValueError(f"{key} has shape {tuple(old.shape)}, unlike {tuple(new.shape)}; only new inputs at the "
                             f"end of the first layers can be added")
        state[key] = torch.zeros_like(new)
        state[key][:, :n] = old.to(new.device)
        grown[key] = [int(n), int(new.shape[1])]
    return state, grown
