"""Shared rendered arena with kinematic training and fixed cart actuation."""

from collections import deque
import math

import mujoco
import numpy as np

from transfer_setup import path_for
from stereo import StereoCamera


class Pursuit:
    def __init__(self, config, layout, seed, body="kinematic"):
        if body not in ("kinematic", "cart"):
            raise ValueError(f"Unknown body: {body}")
        self.settings = config["environment"]
        self.command = config["command"]
        self.rewards = config["reward"]
        self.curriculum = self.settings["curriculum"]
        self.model = mujoco.MjModel.from_xml_path(str(path_for(config, "arena")))
        self.model.mat_emission[self.model.mat("target_glow").id] = config["vision"]["target_emission"]
        self.data = mujoco.MjData(self.model)
        self.body = body
        self.rng = np.random.default_rng(seed)
        self.dt = self.model.opt.timestep * self.settings["physics_steps"]
        self.limit = self.settings["arena_limit_m"]
        self.camera = StereoCamera(self.model, self.data, layout, config["vision"])

    def reset(self, total_steps):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = self.rng.uniform(-1, 1, size=2) * self.settings["start_xy_range_m"]
        yaw = self.rng.uniform(-math.pi, math.pi)
        self.data.qpos[2] = yaw
        self.stage = sum(total_steps >= entry["from_step"] for entry in self.curriculum) - 1
        entry = self.curriculum[self.stage]
        distance = self.rng.uniform(*entry["distance_m"])
        angle = yaw + math.radians(self.rng.uniform(*entry["angle_deg"]))
        xy = self.data.qpos[:2] + distance * np.array((math.cos(angle), math.sin(angle)))
        self.data.mocap_pos[0] = (*np.clip(xy, -self.limit, self.limit), self.settings["target_height_m"])
        self.response = self.rng.uniform(*self.settings["response_seconds"])
        low, high = self.settings["delay_steps"]
        delay = self.rng.integers(low, high + 1)
        self.pending = deque([np.zeros(2) for _ in range(delay)])
        self.motion = np.zeros(2)
        self.count = 0
        self.episode_return = 0.0
        self.camera.last = None
        return self.observe()

    def observe(self):
        mujoco.mj_forward(self.model, self.data)
        return self.camera.sample(), self.critic_features()

    def critic_features(self):
        dx, dy = self.data.mocap_pos[0, :2] - self.data.qpos[:2]
        yaw = self.data.qpos[2]
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy, yaw_rate = self.data.qvel[:3]
        return np.array((c*dx+s*dy, -s*dx+c*dy, math.hypot(dx, dy),
                         c*vx+s*vy, -s*vx+c*vy, yaw_rate,
                         (self.stage+1)/len(self.curriculum)), dtype=np.float32)

    def distance(self):
        return float(np.linalg.norm(self.data.mocap_pos[0, :2] - self.data.qpos[:2]))

    def move_target(self, dx, dy):
        target = self.data.mocap_pos[0, :2]
        target[:] = np.clip(target + (dx, dy), -self.limit, self.limit)
        return self.observe()

    def step(self, normalized):
        old_distance = self.distance()
        command = np.asarray(normalized) * (self.command["max_forward_m_s"], self.command["max_yaw_rad_s"])
        if self.body == "kinematic":
            self.pending.append(command)
            delayed = self.pending.popleft()
            self.motion += -math.expm1(-self.dt / max(self.response, 1e-6)) * (delayed - self.motion)
            forward, yaw_rate = self.motion
            midpoint = self.data.qpos[2] + yaw_rate * self.dt / 2
            self.data.qvel[:3] = (forward * math.cos(midpoint), forward * math.sin(midpoint), yaw_rate)
            self.data.qpos[:3] += self.data.qvel[:3] * self.dt
        else:
            forward, yaw_rate = command
            turn = yaw_rate * self.settings["wheel_track_m"] / 2
            wheels = np.array((forward - turn, forward + turn))
            wheels *= min(1.0, self.settings["max_wheel_m_s"] / max(np.abs(wheels).max(), 1e-9))
            self.data.ctrl[:] = wheels / self.settings["wheel_radius_m"]
            mujoco.mj_step(self.model, self.data, nstep=self.settings["physics_steps"])
        self.count += 1
        distance = self.distance()
        success = distance <= self.settings["reach_distance_m"]
        boundary = bool(np.any(np.abs(self.data.qpos[:2]) > self.limit))
        done = success or boundary or self.count >= self.settings["max_episode_steps"]
        reward = (self.rewards["progress"] * (old_distance - distance) + self.rewards["reach"] * success
                  - self.rewards["step_cost"] - self.rewards["yaw_cost"] * abs(self.data.qvel[2])
                  - self.rewards["boundary_cost"] * boundary)
        self.episode_return += reward
        return self.observe(), float(reward), done, success

    def state_dict(self):
        return {
            "qpos": self.data.qpos.tolist(), "qvel": self.data.qvel.tolist(),
            "time": float(self.data.time), "target": self.data.mocap_pos[0].tolist(),
            "receptors": self.camera.last.tolist(), "rng": self.rng.bit_generator.state,
            "response": float(self.response), "pending": [value.tolist() for value in self.pending],
            "motion": self.motion.tolist(), "stage": self.stage, "count": self.count,
            "episode_return": float(self.episode_return),
        }

    def restore(self, state):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        self.data.time = state["time"]
        self.data.mocap_pos[0] = state["target"]
        self.camera.last = np.array(state["receptors"], dtype=np.float32)
        self.rng.bit_generator.state = state["rng"]
        self.response, self.stage, self.count = state["response"], state["stage"], state["count"]
        self.pending = deque(np.array(value) for value in state["pending"])
        self.motion = np.array(state["motion"])
        self.episode_return = state["episode_return"]
        mujoco.mj_forward(self.model, self.data)
        return self.camera.last, self.critic_features()

    def close(self):
        self.camera.close()
