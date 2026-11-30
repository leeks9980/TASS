"""Photoreceptor-only forward/search/track prior for residual PPO control."""

from __future__ import annotations

import copy
import numpy as np


class VisualExplorationController:
    """Provide a simple behavior prior without privileged target coordinates.

    The controller sees exactly the receptor values available to the actor.  It
    first drives forward, steers toward a salient bright centroid when visible,
    and otherwise searches with alternating forward arcs.  PPO supplies a
    residual wheel action; the prior is annealed so learning eventually leads.
    """

    def __init__(self, config, vision, seed=0):
        self.config = config
        self.vision = vision
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.scan_direction = 1.0
        self.reset()

    def reset(self):
        self.step_count = 0
        self.scan_direction = 1.0 if self.rng.random() < 0.5 else -1.0

    def state_dict(self):
        return {
            "step_count": self.step_count,
            "scan_direction": self.scan_direction,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state):
        self.step_count = int(state["step_count"])
        self.scan_direction = float(state["scan_direction"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

    def visual_signal(self, receptor_values):
        threshold = float(self.config["visibility_contrast_threshold"])
        minimum_peak = float(self.config["visibility_minimum_peak"])
        quantile = float(self.config["visibility_peak_quantile"])
        offset = 0
        weighted_x = 0.0
        weight_sum = 0.0
        contrasts = []
        for item in self.vision.sides:
            count = len(item["indices"])
            values = np.asarray(receptor_values[offset:offset+count], dtype=np.float32)
            offset += count
            median = float(np.median(values))
            peak = float(np.quantile(values, quantile))
            contrast = peak-median
            contrasts.append(contrast)
            if contrast >= threshold and peak >= minimum_peak:
                weights = np.maximum(values-(median+0.5*threshold), 0.0)
                weighted_x += float(np.sum(weights*(item["x"]-0.5)))
                weight_sum += float(np.sum(weights))
        visible = weight_sum > 1.0e-8
        centroid = weighted_x/weight_sum if visible else 0.0
        return visible, float(np.clip(centroid, -0.5, 0.5)), contrasts

    def prior_action(self, receptor_values):
        visible, centroid, contrasts = self.visual_signal(receptor_values)
        if visible:
            forward = float(self.config["tracking_forward_action"])
            turn = float(np.clip(
                float(self.config["tracking_turn_gain"])*centroid,
                -float(self.config["maximum_tracking_turn"]),
                float(self.config["maximum_tracking_turn"]),
            ))
            mode = "track"
        elif self.step_count < int(self.config["straight_steps"]):
            forward = float(self.config["straight_forward_action"])
            turn = 0.0
            mode = "straight"
        else:
            period = max(int(self.config["scan_period_steps"]), 1)
            phase = (self.step_count-int(self.config["straight_steps"]))//period
            direction = self.scan_direction if phase % 2 == 0 else -self.scan_direction
            forward = float(self.config["scan_forward_action"])
            turn = direction*float(self.config["scan_turn_action"])
            mode = "scan"
        # x<0 is left in the rendered eye.  Slowing the left wheel while
        # speeding the right wheel produces a forward left arc.
        action = np.asarray([forward+turn, forward-turn], dtype=np.float32)
        self.step_count += 1
        return np.clip(action, -1.0, 1.0), {
            "exploration_mode": mode,
            "target_visible": visible,
            "visual_centroid": centroid,
            "visual_contrast_left": contrasts[0],
            "visual_contrast_right": contrasts[1],
        }

    def apply(self, residual_action, receptor_values, total_steps):
        prior, info = self.prior_action(receptor_values)
        anneal_steps = max(int(self.config["prior_anneal_steps"]), 1)
        fraction = min(max(float(total_steps)/anneal_steps, 0.0), 1.0)
        start = float(self.config["prior_start_weight"])
        end = float(self.config["prior_end_weight"])
        prior_weight = start+(end-start)*fraction
        residual = np.asarray(residual_action, dtype=np.float32)
        action = prior_weight*prior+(1.0-prior_weight)*residual
        info.update({
            "prior_weight": prior_weight,
            "prior_action_left": float(prior[0]),
            "prior_action_right": float(prior[1]),
            "residual_action_left": float(residual[0]),
            "residual_action_right": float(residual[1]),
        })
        return np.clip(action, -1.0, 1.0), info
