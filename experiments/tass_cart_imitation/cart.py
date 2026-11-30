"""Isolated single-camera adapter for the shared MuJoCo cart."""

import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flynn_rl_cart"))

from environment import LightTargetCartEnv


class ImitationCart(LightTargetCartEnv):
    def __init__(self, config, seed):
        self.frame = None
        self.target_settings = config["target"]
        env = dict(config["environment"])
        # Follow for the full episode instead of ending on PPO's reach event.
        env["reach_distance_m"] = 0.0
        super().__init__(
            config["arena"], config["circuit"], config["vision"], env,
            dict.fromkeys((
                "idle_speed_threshold_m_s", "idle_after_steps", "progress_scale",
                "directed_speed_reward_scale", "step_penalty", "energy_penalty_scale",
                "spin_penalty_scale", "opposite_wheel_penalty_scale", "lost_distance_penalty_scale",
                "idle_penalty", "wall_collision_penalty", "reach_bonus",
            ), 0), config["target"], seed=seed,
        )
        self.camera_id = self.model.camera("left_eye").id
        self.model.body_pos[self.model.cam_bodyid[self.camera_id], 1] = 0.0
        vertical = math.tan(math.radians(self.model.cam_fovy[self.camera_id]) / 2)
        self.tan_vertical = vertical
        self.tan_horizontal = vertical * config["vision"]["eye_width"] / config["vision"]["eye_height"]

    def render_receptors(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera_id)
        self.frame = self.renderer.render().copy()
        left, right = np.split(self.frame, 2, axis=1)
        return self.vision.sample(left, right)

    def target_in_frame(self):
        # Geometric center-in-frustum proxy, not a pixel detector.
        offset = self.target_position - self.data.cam_xpos[self.camera_id]
        x, y, z = self.data.cam_xmat[self.camera_id].reshape(3, 3).T @ offset
        depth = -z
        return bool(depth > 0 and abs(x) <= depth * self.tan_horizontal
                    and abs(y) <= depth * self.tan_vertical)

    def demonstration(self, relative, visible):
        if not visible:
            return np.zeros(2, dtype=np.float32)
        forward, left, distance = relative[:3]
        angle = math.atan2(left, forward)
        speed = self.target_settings["distance_gain"] * (
            distance - self.target_settings["desired_distance_m"]
        ) * max(0.0, math.cos(angle))
        turn = self.target_settings["heading_gain"] * angle
        return np.clip([speed - turn, speed + turn], -1, 1).astype(np.float32)


def run_episode(config, seed, stage, guard, act=None, record=True, single_latency=False):
    guard()
    env = ImitationCart(config, seed)
    try:
        samples, frames, actions, tracks = [], [], [], []
        receptors, relative = env.reset(stage)
        success_steps = collisions = steps = 0
        distance_error = inference_seconds = 0.0
        contact = invalid = done = False
        while not done:
            guard()
            visible = env.target_in_frame()
            started = time.perf_counter()
            action = env.demonstration(relative, visible) if act is None else act(receptors)
            inference_seconds += time.perf_counter() - started
            if not np.isfinite(action).all():
                env.data.ctrl[:] = 0
                invalid = True
                break
            action = np.clip(action, -1, 1)
            position = env.data.qpos[:2].copy()
            target = env.target_position[:2].copy()
            if record:
                samples.append(receptors.copy())
                frames.append(env.frame)
                actions.append(action)
            receptors, relative, _, done, info = env.step(action)
            error = abs(info["distance"] - config["target"]["desired_distance_m"])
            next_contact = info["wall_contact"]
            collisions += int(next_contact and not contact)
            contact = next_contact
            tracked = env.target_in_frame() and error <= config["target"]["distance_tolerance_m"]
            success_steps += tracked
            distance_error += error
            steps += 1
            if record:
                tracks.append([*position, *target, int(contact), int(visible), int(tracked)])
        result = {
            "seed": seed, "stage": stage, "steps": steps, "tracked_steps": success_steps,
            "distance_error_sum": distance_error, "collisions": collisions, "invalid": invalid,
            "inference_seconds": inference_seconds if single_latency else 0.0,
        }
        if record and steps:
            result["arrays"] = dict(
                receptors=np.asarray(samples), frames=np.asarray(frames), actions=np.asarray(actions),
                track=np.asarray(tracks), dt=np.asarray(env.dt),
            )
        return result
    finally:
        env.close()
