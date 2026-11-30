"""Policies for the three visual imitation conditions."""

import torch
from torch import nn

from flynn_model import FlynnPolicy
from vision import PhotoreceptorInput


CONDITIONS = ("direct", "frozen", "joint")


class ImitationPolicy(nn.Module):
    def __init__(self, config, condition, device):
        super().__init__()
        vision = PhotoreceptorInput(config["circuit"])
        hidden = config["network"]["readout_hidden"]
        self.cns = None
        if condition == "direct":
            self.direct = nn.Sequential(nn.Linear(len(vision.indices), hidden), nn.Tanh(), nn.Linear(hidden, 2))
        else:
            counts = [len(side["indices"]) for side in vision.sides]
            self.cns = FlynnPolicy(config["circuit"], vision.indices, counts, config["network"], device)
            self.cns.requires_grad_(False)
            self.cns.actor.requires_grad_(True)
            self.cns.motor_log_gain.requires_grad_(True)
            self.cns.source_log_gain.requires_grad_(condition == "joint")
        self.to(device)

    def initial(self, count):
        if self.cns is None:
            return None
        return self.cns.initial_state().expand(count, -1)

    def forward(self, state, samples):
        if self.cns is None:
            return None, torch.tanh(self.direct(samples))
        # FlynnPolicy's PPO-only critic takes seven features; none reach the actor.
        unused_critic_features = samples.new_zeros((len(samples), 7))
        state, output, _, _ = self.cns.step(state, samples, unused_critic_features)
        return state, torch.tanh(output)

    def optimizer(self, settings):
        gain = None if self.cns is None else self.cns.source_log_gain
        decoder = [param for param in self.parameters() if param.requires_grad and param is not gain]
        groups = [{"params": decoder, "lr": settings["decoder_learning_rate"]}]
        if gain is not None and gain.requires_grad:
            groups.append({"params": [gain], "lr": settings["cns_learning_rate"]})
        return torch.optim.Adam(groups)
