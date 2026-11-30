"""Trainable connectome-constrained RNN using the FLYNN recurrence."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.feather as feather
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neurotransmitter_model import neurotransmitter_effects, resolved_neurotransmitters


def inverse_sigmoid(value):
    value = min(max(float(value), 1.0e-5), 1.0-1.0e-5)
    return math.log(value/(1.0-value))


def prepare_base_weights(folder, glutamate="negative"):
    folder = Path(folder)
    ids = np.load(folder / "body_ids.npy", mmap_mode="r")
    indptr = np.load(folder / "indptr.npy", mmap_mode="r")
    indices = np.load(folder / "indices.npy", mmap_mode="r")
    counts = np.load(folder / "synapse_counts.npy", mmap_mode="r")
    totals = np.load(folder / "incoming_sum.npy", mmap_mode="r")
    values = np.asarray(counts, dtype=np.float32).copy()
    for first in range(0, len(ids), 250_000):
        last = min(first+250_000, len(ids))
        start, stop = int(indptr[first]), int(indptr[last])
        inv = np.divide(1.0, totals[first:last], out=np.zeros(last-first, dtype=np.float32),
                        where=totals[first:last] > 0)
        values[start:stop] *= np.repeat(inv, np.diff(indptr[first:last+1]))

    nt = feather.read_feather(folder / "neurotransmitters.feather")
    names, _sources = resolved_neurotransmitters(nt)
    lookup = neurotransmitter_effects(glutamate)
    signs = np.ones(len(ids), dtype=np.float32)
    nt_positions = np.searchsorted(ids, nt.body.to_numpy(dtype=np.int64))
    signs[nt_positions] = names.map(lookup).fillna(1).to_numpy(dtype=np.float32)
    for first in range(0, len(values), 10_000_000):
        last = min(first+10_000_000, len(values))
        values[first:last] *= signs[indices[first:last]]
    return ids, indptr, indices, values


class FlynnPolicy(nn.Module):
    """One hidden state vector with connectome-masked recurrence and PPO heads."""

    def __init__(self, circuit_folder, receptor_indices, receptor_side_counts, config, device):
        super().__init__()
        folder = Path(circuit_folder)
        ids, indptr, indices, base_values = prepare_base_weights(folder)
        self.node_count = len(ids)
        self.edge_count = len(indices)
        self.weight_training = config["weight_training"]
        self.preserve_sign = bool(config["preserve_transmitter_sign"])
        self.state_clip = float(config.get("state_clip", 1.0))
        self.register_buffer("receptor_indices", torch.as_tensor(receptor_indices, dtype=torch.int64), persistent=False)
        side_counts = tuple(int(value) for value in receptor_side_counts)
        if len(side_counts) != 2 or any(value <= 0 for value in side_counts) or sum(side_counts) != len(receptor_indices):
            raise ValueError("receptor_side_counts must contain the left and right receptor counts")
        if bool(config.get("balance_eye_drive", True)):
            target_count = sum(side_counts)/2.0
            drive_scale = np.concatenate([
                np.full(count, target_count/count, dtype=np.float32) for count in side_counts
            ])
        else:
            drive_scale = np.ones(len(receptor_indices), dtype=np.float32)
        self.register_buffer("receptor_drive_scale", torch.from_numpy(drive_scale), persistent=False)
        self.receptor_side_counts = side_counts

        if self.weight_training == "per_edge":
            # PyTorch's sparse CSR backward may materialize an N x N dense
            # gradient for trainable sparse values.  Keep the edge list and
            # aggregate contributions with index_add instead.
            edge_rows = np.repeat(
                np.arange(self.node_count, dtype=np.int64), np.diff(indptr)
            )
            self.register_buffer(
                "edge_rows", torch.from_numpy(edge_rows), persistent=False
            )
            self.register_buffer(
                "edge_sources",
                torch.from_numpy(np.array(indices, dtype=np.int64, copy=True)),
                persistent=False,
            )
            initial_edges = torch.from_numpy(np.array(base_values, dtype=np.float32, copy=True))
            self.edge_values = nn.Parameter(initial_edges)
            self.register_buffer("base_signs", torch.sign(initial_edges), persistent=False)
            self.fixed_matrix = None
            self.source_log_gain = None
        elif self.weight_training in ("source_gain", "frozen"):
            # Make writable owning copies before handing the arrays to torch.
            # This also removes the read-only NumPy memmap warning.
            crow = torch.from_numpy(np.array(indptr, dtype=np.int64, copy=True))
            columns = torch.from_numpy(np.array(indices, dtype=np.int64, copy=True))
            fixed_values = torch.from_numpy(np.array(base_values, dtype=np.float32, copy=True))
            fixed_matrix = torch.sparse_csr_tensor(
                crow, columns, fixed_values,
                size=(self.node_count, self.node_count),
                check_invariants=False,
            )
            self.register_buffer("fixed_matrix", fixed_matrix, persistent=False)
            self.edge_values = None
            self.source_log_gain = (
                nn.Parameter(torch.zeros(self.node_count, dtype=torch.float32))
                if self.weight_training == "source_gain" else None
            )
        else:
            raise ValueError("weight_training must be per_edge, source_gain or frozen")

        frame = feather.read_feather(folder / "annotations.feather")
        classes = frame.superclass.fillna("unannotated").astype(str)
        class_names = ["unannotated"] + sorted(set(classes)-{"unannotated"})
        class_lookup = {name: index for index, name in enumerate(class_names)}
        node_classes = np.zeros(self.node_count, dtype=np.int64)
        node_classes[frame.graph_index.to_numpy(dtype=np.int64)] = classes.map(class_lookup).to_numpy(dtype=np.int64)
        self.register_buffer("node_classes", torch.as_tensor(node_classes, dtype=torch.int64), persistent=False)
        initial_logit = inverse_sigmoid(config["initial_leak"])
        self.leak_logits = nn.Parameter(torch.full((len(class_names),), initial_logit, dtype=torch.float32))
        self.bias = nn.Parameter(torch.full((self.node_count,), float(config["initial_bias"]), dtype=torch.float32))

        superclass = frame.superclass.fillna("")
        subclass = frame.subclass.fillna("")
        sides = frame.rootSide.fillna(frame.somaSide).fillna("").astype(str)
        motor_frame = frame
        if config.get("motor_reference") is not None:
            motor_frame = feather.read_feather(Path(config["motor_reference"]) / "annotations.feather")
        front_leg = motor_frame.superclass.eq("vnc_motor") & motor_frame.subclass.eq("fl")
        motor_sides = motor_frame.rootSide.fillna(motor_frame.somaSide)
        motor_counts = {}
        for side, name in (("L", "left_motor_indices"), ("R", "right_motor_indices")):
            motor_ids = motor_frame.loc[front_leg & motor_sides.eq(side), "bodyId"].to_numpy(dtype=np.int64)
            indices_for_side = np.searchsorted(ids, motor_ids)
            if np.any(indices_for_side >= len(ids)) or not np.array_equal(ids[indices_for_side], motor_ids):
                raise ValueError("Circuit is missing shared front-leg motor body IDs")
            if not len(indices_for_side):
                raise ValueError(f"no {side} front-leg motor neurons in the selected circuit")
            self.register_buffer(name, torch.as_tensor(indices_for_side, dtype=torch.int64), persistent=False)
            motor_counts[side] = int(len(indices_for_side))
        self.motor_counts = motor_counts
        self.wind_input = bool(config.get("wind_input", False))
        if self.wind_input:
            wind = (superclass.eq("cb_sensory") & subclass.eq("wind_gravity") &
                    frame.type.fillna("").str.startswith(("JO-C", "JO-E")))
            for side, name in (("L", "wind_left"), ("R", "wind_right")):
                selected = frame.loc[wind & sides.eq(side), "graph_index"].to_numpy(dtype=np.int64)
                if not len(selected):
                    raise ValueError(f"No {side} Johnston's organ wind_gravity neurons found")
                self.register_buffer(name, torch.from_numpy(selected), persistent=False)
        hidden = int(config["readout_hidden"])
        # The same decoder is applied to the left and right front-leg motor
        # populations.  Sharing its weights prevents an arbitrary side-specific
        # MLP from learning a permanent left/right turning bias.
        self.actor = nn.Sequential(
            nn.Linear(1, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.motor_log_gain = nn.Parameter(torch.tensor(
            math.log(float(config.get("motor_input_gain", 100_000.0))), dtype=torch.float32
        ))
        self.log_std = nn.Parameter(torch.full(
            (2,), float(config.get("initial_log_std", -1.2)), dtype=torch.float32
        ))
        critic_hidden = int(config["critic_hidden"])
        self.critic = nn.Sequential(
            nn.Linear(7, critic_hidden), nn.Tanh(),
            nn.Linear(critic_hidden, critic_hidden), nn.Tanh(),
            nn.Linear(critic_hidden, 1),
        )
        self.to(device)

    def initial_state(self):
        return torch.zeros(self.node_count, dtype=torch.float32, device=self.bias.device)

    def cns_parameters(self):
        parameters = [self.leak_logits, self.bias]
        if self.source_log_gain is not None:
            parameters.append(self.source_log_gain)
        if self.edge_values is not None:
            parameters.append(self.edge_values)
        return parameters

    def actor_parameters(self):
        return [*self.actor.parameters(), self.log_std, self.motor_log_gain]

    def set_cns_trainable(self, enabled):
        for parameter in self.cns_parameters():
            parameter.requires_grad_(bool(enabled))

    def recurrent(self, state):
        if self.edge_values is not None:
            # Each contribution is W_ij * h_j. index_add accumulates it into
            # target row i while keeping gradients sparse over the edge vector.
            contributions = self.edge_values * state[..., self.edge_sources]
            recurrent = torch.zeros_like(state)
            recurrent.index_add_(-1, self.edge_rows, contributions)
            return recurrent
        effective_state = state
        if self.source_log_gain is not None:
            # W_ij*g_j*h_j == W @ (g*h).  Applying the trainable source gain
            # to the dense state keeps W fixed and prevents an N x N gradient.
            gains = torch.exp(torch.clamp(self.source_log_gain, -3.0, 3.0))
            effective_state = gains * state
        if state.ndim == 1:
            return torch.sparse.mm(self.fixed_matrix, effective_state[:, None]).squeeze(1)
        return torch.sparse.mm(self.fixed_matrix, effective_state.T.contiguous()).T

    def step(self, state, receptor_values, privileged):
        sensory = torch.zeros_like(state)
        sensory.index_copy_(-1, self.receptor_indices, receptor_values*self.receptor_drive_scale)
        if self.wind_input:
            # The first two critic features are target coordinates in the cart frame.
            # Only their angle goes to the actor, through the selected sensory neurons.
            angle = torch.atan2(privileged[..., 1], privileged[..., 0])
            left = torch.cos(angle - math.pi/4)
            right = torch.cos(angle + math.pi/4)
            sensory.index_add_(-1, self.wind_left, left.unsqueeze(-1).expand(*angle.shape, self.wind_left.numel()))
            sensory.index_add_(-1, self.wind_right, right.unsqueeze(-1).expand(*angle.shape, self.wind_right.numel()))
        recurrent = self.recurrent(state)
        leak = torch.sigmoid(self.leak_logits[self.node_classes])
        # Paper equation: h(t+1)=alpha*h(t)+(1-alpha)*tanh(W*h(t)+x(t)+b)
        next_state = leak*state + (1.0-leak)*torch.tanh(recurrent + sensory + self.bias)
        next_state = torch.clamp(next_state, -self.state_clip, self.state_clip)
        motor_means = torch.stack((
            next_state[..., self.left_motor_indices].mean(dim=-1),
            next_state[..., self.right_motor_indices].mean(dim=-1),
        ), dim=-1)
        motor_gain = torch.exp(torch.clamp(self.motor_log_gain, 0.0, math.log(1.0e8)))
        decoder_input = torch.tanh(motor_gain*motor_means)
        action_mean = self.actor(decoder_input.unsqueeze(-1)).squeeze(-1)
        value = self.critic(privileged).squeeze(-1)
        return next_state, action_mean, value, motor_means

    def project_parameters(self):
        if self.edge_values is not None and self.preserve_sign:
            with torch.no_grad():
                self.edge_values.copy_(self.base_signs * torch.abs(self.edge_values))
        with torch.no_grad():
            self.leak_logits.clamp_(-8.0, 8.0)
            self.bias.clamp_(-3.0, 3.0)
            self.motor_log_gain.clamp_(0.0, math.log(1.0e8))

    @property
    def report(self):
        return {
            "nodes": self.node_count,
            "edges": int(self.edge_count),
            "receptors": int(len(self.receptor_indices)),
            "receptor_side_counts": {"L": self.receptor_side_counts[0], "R": self.receptor_side_counts[1]},
            "front_leg_motor_neurons": self.motor_counts,
            "readout": "shared side-symmetric front-leg motor population decoder",
            "initial_motor_input_gain": float(torch.exp(self.motor_log_gain.detach()).cpu()),
            "weight_training": self.weight_training,
            "equation": "alpha*h + (1-alpha)*tanh(W*h + sensory + bias)",
        }
