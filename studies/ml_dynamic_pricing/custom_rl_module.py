from typing import Dict, Any, Optional

import torch
from torch import nn
from gymnasium import spaces

from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.columns import Columns
from ray.rllib.utils.typing import TensorType
from ray.rllib.utils.annotations import override

try:
    from ray.rllib.core.distribution.torch.torch_distribution import (
        TorchCategorical, TorchDiagGaussian, TorchMultiDistribution
    )
except ImportError:
    from ray.rllib.models.torch.torch_distributions import (
        TorchCategorical, TorchDiagGaussian, TorchMultiDistribution
    )


class FleetPyPPOModule(TorchRLModule, ValueFunctionAPI):

    @override(RLModule)
    def setup(self):
        super().setup()

        obs_space = self.observation_space
        self.Z, F_ZONE = obs_space['zones'].shape
        self.N, F_CAND = obs_space['candidates'].shape
        F_REQ = obs_space['request'].shape[0]

        E = self.model_config.get('embedding_dim', 32)
        H = self.model_config.get('hidden_dim', 64)
        self.joint = isinstance(self.action_space, spaces.Tuple)

        # Learnable zone ID embeddings
        self.zone_embedding = nn.Embedding(self.Z + 1, E, padding_idx=self.Z)

        # Zone features, zone ID embedding and four spatial features
        self.zone_encoder = self.mlp(F_ZONE + E + 4, H, E)

        # Global spatial information without spatial pooling
        self.global_zone_encoder = self.mlp(self.Z * E, 2 * H, E)

        # Request features, origin and destination zone embeddings
        self.request_encoder = self.mlp(F_REQ + 2 * E, H, E)

        # Candidate features and future idle-zone embedding
        self.candidate_encoder = self.mlp(F_CAND + E, H, E)

        # Request, candidate mean, candidate max, best candidate and global zones
        self.state_encoder = self.mlp(5 * E, 2 * H, H)

        # Actor and critic heads
        self.vehicle_head = self.mlp(E + H, H, 1)
        self.price_head = self.mlp(H, H, 2)
        self.value_head = self.mlp(H, H, 1)

        if self.joint:
            self.action_dist_cls = TorchMultiDistribution.get_partial_dist_cls(
                child_distribution_cls_struct=(TorchCategorical, TorchDiagGaussian), input_lens=[self.N, 2])
        else:
            self.action_dist_cls = TorchDiagGaussian

    @staticmethod
    def mlp(input_dim, hidden_dim, output_dim):
        return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim))

    def forward_help(self, obs, cal_vals=False):
        request = obs['request'].float()
        candidates = obs['candidates'].float()
        best_candidate = obs['best_candidate'].float()
        mask = obs['candidate_mask'].bool()
        zones = obs['zones'].float()
        tt = obs['travel_times'].float()
        dist = obs['travel_distances'].float()

        B = request.shape[0]
        batch_idx = torch.arange(B, device=request.device)

        origin = obs['origin'].long().reshape(B)
        destination = obs['destination'].long().reshape(B)
        idle_zones = obs['candidate_idle_zones'].long()
        best_idle_zone = obs['best_idle_zone'].long().reshape(B)

        # 1. Request-relative travel times and distances
        o = origin.clamp(0, self.Z - 1)
        d = destination.clamp(0, self.Z - 1)

        tt_to_origin = tt[batch_idx, :, o]
        tt_from_dest = tt[batch_idx, d, :]
        dist_to_origin = dist[batch_idx, :, o]
        dist_from_dest = dist[batch_idx, d, :]

        tt_to_origin = tt_to_origin.masked_fill((origin == self.Z).unsqueeze(-1), 0)
        tt_from_dest = tt_from_dest.masked_fill((destination == self.Z).unsqueeze(-1), 0)
        dist_to_origin = dist_to_origin.masked_fill((origin == self.Z).unsqueeze(-1), 0)
        dist_from_dest = dist_from_dest.masked_fill((destination == self.Z).unsqueeze(-1), 0)

        spatial = torch.stack([tt_to_origin, tt_from_dest, dist_to_origin, dist_from_dest], dim=-1)

        # 2. Shared zone encoder
        zone_ids = torch.arange(self.Z, device=request.device)
        zone_ids = self.zone_embedding(zone_ids).unsqueeze(0).expand(B, -1, -1)
        zone_emb = self.zone_encoder(torch.cat([zones, zone_ids, spatial], dim=-1))
        zone_emb_padded = torch.cat([zone_emb, torch.zeros_like(zone_emb[:, :1])], dim=1)

        # 3. Global zone encoder
        global_context = self.global_zone_encoder(zone_emb.flatten(start_dim=1))

        # 4. Request encoder
        origin_emb = zone_emb_padded[batch_idx, origin]
        dest_emb = zone_emb_padded[batch_idx, destination]
        request_emb = self.request_encoder(torch.cat([request, origin_emb, dest_emb], dim=-1))

        # 5. Candidate encoder
        idle_emb = zone_emb_padded[batch_idx[:, None], idle_zones]
        candidate_emb = self.candidate_encoder(torch.cat([candidates, idle_emb], dim=-1))

        # 6. Conventional best candidate encoder
        best_idle_emb = zone_emb_padded[batch_idx, best_idle_zone]
        best_emb = self.candidate_encoder(torch.cat([best_candidate, best_idle_emb], dim=-1))

        # 7. Masked candidate aggregation
        valid = mask.unsqueeze(-1)
        candidate_mean = (candidate_emb * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        candidate_max = candidate_emb.masked_fill(~valid, -1e9).max(dim=1).values
        candidate_max = torch.where(mask.any(dim=1, keepdim=True), candidate_max, 0.0)

        # 8. Combined state representation
        state = torch.cat([request_emb, candidate_mean, candidate_max, best_emb, global_context], dim=-1)
        state = self.state_encoder(state)

        # 9. Continuous pricing head
        price_params = self.price_head(state)
        mean = torch.tanh(price_params[:, :1])
        log_std = price_params[:, 1:].clamp(-5, 1)
        price_params = torch.cat([mean, log_std], dim=-1)

        # 10. Discrete vehicle-selection head
        if self.joint:
            state_expanded = state.unsqueeze(1).expand(-1, self.N, -1)
            logits = self.vehicle_head(torch.cat([candidate_emb, state_expanded], dim=-1)).squeeze(-1)
            logits = logits.masked_fill(~mask, -1e9)
            actions = torch.cat([logits, price_params], dim=-1)
        else:
            actions = price_params

        # 11. Critic
        vals = self.value_head(state).squeeze(-1) if cal_vals else None

        return actions, vals

    @override(RLModule)
    def _forward_exploration(self, batch, **kwargs):
        actions, _ = self.forward_help(batch[Columns.OBS])
        return {Columns.ACTION_DIST_INPUTS: actions}

    @override(RLModule)
    def _forward_inference(self, batch, **kwargs):
        actions, _ = self.forward_help(batch[Columns.OBS])
        return {Columns.ACTION_DIST_INPUTS: actions}

    @override(RLModule)
    def _forward_train(self, batch, **kwargs):
        actions, values = self.forward_help(batch[Columns.OBS], True)
        return {Columns.ACTION_DIST_INPUTS: actions, Columns.VF_PREDS: values}

    @override(ValueFunctionAPI)
    def compute_values(self, batch: Dict[str, Any], embeddings: Optional[Any] = None) -> TensorType:
        _, values = self.forward_help(batch[Columns.OBS], True)
        return values