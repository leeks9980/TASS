"""MuJoCo differential-drive curriculum environment for light-target pursuit."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import mujoco
import numpy as np

from vision import CAMERA_SENSOR, TARGET_RAY_SENSOR, PhotoreceptorInput, TargetRaySensor


def wrap_angle(value):
    return (value+math.pi) % (2.0*math.pi) - math.pi


class LightTargetCartEnv:
    def __init__(self, model_path, circuit_folder, vision_config, env_config,
                 reward_config, curriculum_config, seed=0):
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path)))
        self.data = mujoco.MjData(self.model)
        self.vision = PhotoreceptorInput(
            circuit_folder, retention=float(vision_config["visual_retention"]),
            mapping_folder=vision_config.get("mapping_folder"),
        )
        width, height = int(vision_config["eye_width"]), int(vision_config["eye_height"])
        sensor = vision_config.get("sensor", CAMERA_SENSOR)
        self.renderer = self.target_sensor = None
        if sensor == TARGET_RAY_SENSOR:
            self.target_sensor = TargetRaySensor(self.model, self.vision.sides, width / height)
        elif sensor == CAMERA_SENSOR:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        else:
            raise ValueError(f"Unknown photoreceptor sensor: {sensor}")
        self.config = env_config
        self.reward_config = reward_config
        self.curriculum_config = curriculum_config
        self.rng = np.random.default_rng(seed)
        self.physics_steps = int(env_config["physics_steps_per_action"])
        self.dt = float(self.model.opt.timestep*self.physics_steps)
        self.max_wheel_speed = float(env_config["max_wheel_speed_m_s"])
        self.wheel_radius = float(env_config["wheel_radius_m"])
        self.cart_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cart")
        self.wall_geoms = {
            index for index in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, index) or "").startswith("wall_")
        }
        self.stage = 1
        self.target_position = np.zeros(3)
        self.target_velocity = np.zeros(2)
        self.horizontal_origin = np.zeros(2)
        self.horizontal_direction = 1.0
        self.step_count = 0
        self.idle_count = 0
        self.previous_distance = 0.0
        self.episode_return = 0.0

    def _sample_target(self):
        low, high = self.config["initial_target_distance_m"]
        angle_low, angle_high = self.config["initial_target_angle_degrees"]
        distance = self.rng.uniform(low, high)
        angle = math.radians(self.rng.uniform(angle_low, angle_high))
        heading = float(self.data.qpos[2])
        world_angle = heading + angle
        origin = self.data.qpos[:2]
        target = origin + distance*np.array([math.cos(world_angle), math.sin(world_angle)])
        half = float(self.config["arena_half_size_m"])-0.4
        target = np.clip(target, -half, half)
        return np.array([target[0], target[1], float(self.config["target_height_m"])])

    def reset(self, stage=1):
        mujoco.mj_resetData(self.model, self.data)
        self.stage = int(stage)
        self.data.qpos[0:2] = self.rng.uniform(-0.45, 0.45, size=2)
        self.data.qpos[2] = self.rng.uniform(-math.pi, math.pi)
        self.target_position = self._sample_target()
        self.data.mocap_pos[0] = self.target_position
        self.horizontal_origin = self.target_position[:2].copy()
        self.horizontal_direction = 1.0 if self.rng.random() < 0.5 else -1.0
        speed_range = (self.curriculum_config["stage2_target_speed_m_s"]
                       if self.stage == 2 else self.curriculum_config["stage3_target_speed_m_s"])
        speed = self.rng.uniform(*speed_range)
        direction = self.rng.uniform(-math.pi, math.pi)
        self.target_velocity = speed*np.array([math.cos(direction), math.sin(direction)])
        self.step_count = self.idle_count = 0
        self.episode_return = 0.0
        self.vision.reset()
        self.previous_distance = self.distance_to_target()
        mujoco.mj_forward(self.model, self.data)
        receptors = self.render_receptors()
        return receptors, self.privileged_observation()

    def _move_target(self):
        half = float(self.config["arena_half_size_m"])-0.35
        if self.stage == 2:
            speed = float(np.linalg.norm(self.target_velocity))
            self.target_position[1] += self.horizontal_direction*speed*self.dt
            if abs(self.target_position[1]-self.horizontal_origin[1]) > 1.4:
                self.horizontal_direction *= -1.0
                self.target_position[1] = np.clip(self.target_position[1], -half, half)
        elif self.stage == 3:
            jitter = self.rng.normal(0.0, 0.18, size=2)*self.dt
            self.target_velocity += jitter
            low, high = self.curriculum_config["stage3_target_speed_m_s"]
            speed = float(np.linalg.norm(self.target_velocity))
            if speed > 0:
                self.target_velocity *= np.clip(speed, low, high)/speed
            self.target_position[:2] += self.target_velocity*self.dt
            for axis in (0, 1):
                if abs(self.target_position[axis]) > half:
                    self.target_position[axis] = np.clip(self.target_position[axis], -half, half)
                    self.target_velocity[axis] *= -1.0
        self.data.mocap_pos[0] = self.target_position

    def render_receptors(self):
        if self.target_sensor is not None:
            # mj_step integrates qpos after its position calculations.
            # Refresh geometry/camera poses without advancing physics.
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            return self.vision.sample_direct(self.target_sensor.sample(self.data))
        self.renderer.update_scene(self.data, camera="left_eye")
        left = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="right_eye")
        right = self.renderer.render().copy()
        return self.vision.sample(left, right)

    def distance_to_target(self):
        return float(np.linalg.norm(self.target_position[:2]-self.data.qpos[:2]))

    def privileged_observation(self):
        difference = self.target_position[:2]-self.data.qpos[:2]
        heading = float(self.data.qpos[2])
        rotation = np.array([[math.cos(heading), math.sin(heading)],
                             [-math.sin(heading), math.cos(heading)]])
        relative = rotation @ difference
        return np.asarray([
            relative[0], relative[1], np.linalg.norm(difference),
            self.data.qvel[0], self.data.qvel[1], self.data.qvel[2],
            self.stage/3.0,
        ], dtype=np.float32)

    def _wall_contact(self):
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if int(contact.geom1) in self.wall_geoms or int(contact.geom2) in self.wall_geoms:
                return True
        return False

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        wheel_speed = action*self.max_wheel_speed
        self.data.ctrl[0] = wheel_speed[0]/self.wheel_radius
        self.data.ctrl[1] = wheel_speed[1]/self.wheel_radius
        self._move_target()
        # Freeze the new target position as the reference for this action.  This
        # prevents target motion toward the cart from being credited as agent
        # progress in curriculum stages 2 and 3.
        position_before_action = self.data.qpos[:2].copy()
        distance_before_action = self.distance_to_target()
        target_motion_progress = self.previous_distance-distance_before_action
        goal_vector = self.target_position[:2]-position_before_action
        goal_distance = float(np.linalg.norm(goal_vector))
        goal_direction = (goal_vector/goal_distance if goal_distance > 1.0e-8
                          else np.zeros(2, dtype=np.float64))
        for _ in range(self.physics_steps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        distance = self.distance_to_target()
        progress = distance_before_action-distance
        displacement = self.data.qpos[:2]-position_before_action
        velocity = displacement/max(self.dt, 1.0e-6)
        actual_speed = float(np.linalg.norm(velocity))
        directed_speed = float(np.dot(velocity, goal_direction))
        yaw_rate = abs(float(self.data.qvel[2]))
        heading_error = wrap_angle(
            math.atan2(goal_vector[1], goal_vector[0])-float(self.data.qpos[2])
        ) if goal_distance > 1.0e-8 else 0.0
        wheel_opposition = max(0.0, -float(action[0]*action[1]))
        self.idle_count = self.idle_count+1 if actual_speed < self.reward_config["idle_speed_threshold_m_s"] else 0
        reached = (
            distance <= float(self.config["reach_distance_m"]) and
            actual_speed >= float(self.config["reach_minimum_speed_m_s"])
        )
        wall_contact = self._wall_contact()
        reward = float(self.reward_config["progress_scale"])*progress
        reward += float(self.reward_config["directed_speed_reward_scale"])*directed_speed
        reward -= float(self.reward_config["step_penalty"])
        reward -= float(self.reward_config["energy_penalty_scale"])*float(np.square(action).sum())
        reward -= float(self.reward_config["spin_penalty_scale"])*yaw_rate
        reward -= float(self.reward_config["opposite_wheel_penalty_scale"])*wheel_opposition
        if progress < 0:
            reward += float(self.reward_config["lost_distance_penalty_scale"])*progress
        if self.idle_count >= int(self.reward_config["idle_after_steps"]):
            reward -= float(self.reward_config["idle_penalty"])
        if wall_contact:
            reward -= float(self.reward_config["wall_collision_penalty"])
        if reached:
            reward += float(self.reward_config["reach_bonus"])

        half = float(self.config["arena_half_size_m"])
        out_of_bounds = bool(np.any(np.abs(self.data.qpos[:2]) > half))
        timeout = self.step_count >= int(self.config["max_episode_steps"])
        done = reached or out_of_bounds or timeout
        self.previous_distance = distance
        self.episode_return += reward
        receptors = self.render_receptors()
        info = {
            "success": reached,
            "distance": distance,
            "progress": progress,
            "target_motion_progress": target_motion_progress,
            "directed_speed": directed_speed,
            "heading_error": heading_error,
            "yaw_rate": yaw_rate,
            "wheel_opposition": wheel_opposition,
            "action_left": float(action[0]),
            "action_right": float(action[1]),
            "wall_contact": wall_contact,
            "timeout": timeout,
            "stage": self.stage,
            "episode_return": self.episode_return,
            "actual_speed": actual_speed,
        }
        return receptors, self.privileged_observation(), reward, done, info

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def state_dict(self):
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "qacc": self.data.qacc.copy(),
            "qacc_warmstart": self.data.qacc_warmstart.copy(),
            "ctrl": self.data.ctrl.copy(),
            "time": float(self.data.time),
            "mocap_pos": self.data.mocap_pos.copy(),
            "mocap_quat": self.data.mocap_quat.copy(),
            "stage": self.stage,
            "target_position": self.target_position.copy(),
            "target_velocity": self.target_velocity.copy(),
            "horizontal_origin": self.horizontal_origin.copy(),
            "horizontal_direction": self.horizontal_direction,
            "step_count": self.step_count,
            "idle_count": self.idle_count,
            "previous_distance": self.previous_distance,
            "episode_return": self.episode_return,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "vision_previous": {
                side: None if value is None else value.copy()
                for side, value in self.vision.previous.items()
            },
            "vision_last_values": self.vision.last_values.copy(),
        }

    def load_state_dict(self, state):
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        self.data.ctrl[:] = state["ctrl"]
        self.data.time = float(state["time"])
        self.data.mocap_pos[:] = state["mocap_pos"]
        self.data.mocap_quat[:] = state["mocap_quat"]
        self.stage = int(state["stage"])
        self.target_position = np.asarray(state["target_position"], dtype=np.float64).copy()
        self.target_velocity = np.asarray(state["target_velocity"], dtype=np.float64).copy()
        self.horizontal_origin = np.asarray(state["horizontal_origin"], dtype=np.float64).copy()
        self.horizontal_direction = float(state["horizontal_direction"])
        self.step_count = int(state["step_count"])
        self.idle_count = int(state["idle_count"])
        self.previous_distance = float(state["previous_distance"])
        self.episode_return = float(state["episode_return"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self.vision.previous = {
            side: None if value is None else np.asarray(value, dtype=np.float32).copy()
            for side, value in state["vision_previous"].items()
        }
        self.vision.last_values = np.asarray(state["vision_last_values"], dtype=np.float32).copy()
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc[:] = state["qacc"]
        self.data.qacc_warmstart[:] = state["qacc_warmstart"]
