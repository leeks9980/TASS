"""Headless PPO training for the connectome-constrained light-following cart."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from comparison import CONDITIONS, configure_comparison
from curriculum import Curriculum, STAGE_NAMES
from environment import LightTargetCartEnv
from exploration import VisualExplorationController
from flynn_model import FlynnPolicy
from ppo import generalized_advantage, ppo_sequence_update, sample_action
from vision import CAMERA_SENSOR


HERE = Path(__file__).resolve().parent
CHECKPOINT_VERSION = 2


def load_json(path):
    if isinstance(path, dict):
        return copy.deepcopy(path)
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else (HERE/path).resolve()


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU를 사용하도록 설정했지만 현재 PyTorch에서 CUDA를 사용할 수 없습니다. "
            "NVIDIA 드라이버와 CUDA 지원 PyTorch 설치를 확인하세요. "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
            f"cuda_available={torch.cuda.is_available()}"
        )
    # torch.cuda.set_device() requires an explicit CUDA index.  Treat the
    # conventional config value "cuda" as the first GPU.
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    return device


def architecture_signature(policy, config):
    report = policy.report
    vision = config["vision"]
    sensor = vision.get("sensor", CAMERA_SENSOR)
    sensor_metadata = {}
    if sensor != CAMERA_SENSOR:
        sensor_metadata = {
            "vision_sensor": sensor,
            "vision_sensor_settings": {
                "eye_width": int(vision["eye_width"]),
                "eye_height": int(vision["eye_height"]),
                "visual_retention": float(vision["visual_retention"]),
            },
        }
    return {
        "config_schema": int(config.get("schema", 0)),
        "nodes": int(report["nodes"]),
        "edges": int(report["edges"]),
        "receptors": int(report["receptors"]),
        "receptor_side_counts": report["receptor_side_counts"],
        "front_leg_motor_neurons": report["front_leg_motor_neurons"],
        "weight_training": report["weight_training"],
        "readout": report["readout"],
        "readout_hidden": int(config["network"]["readout_hidden"]),
        "critic_hidden": int(config["network"]["critic_hidden"]),
        **sensor_metadata,
        **({"comparison": config["comparison"]} if "comparison" in config else {}),
    }


@dataclass
class RolloutLane:
    env: LightTargetCartEnv
    exploration: VisualExplorationController
    stage: int = 1
    receptors: object = None
    privileged: object = None
    state: object = None

    def reset(self, curriculum, policy):
        self.stage = curriculum.sample_stage()
        self.receptors, self.privileged = self.env.reset(self.stage)
        self.exploration.reset()
        self.state = policy.initial_state()

    def restore(self, snapshot, device):
        self.env.load_state_dict(snapshot["environment"])
        self.exploration.load_state_dict(snapshot["exploration"])
        self.stage = int(snapshot["stage"])
        self.receptors = np.asarray(snapshot["receptors"], dtype=np.float32).copy()
        self.privileged = np.asarray(snapshot["privileged"], dtype=np.float32).copy()
        self.state = snapshot["hidden"].to(device=device, dtype=torch.float32)

    def snapshot(self):
        return {
            "stage": self.stage,
            "receptors": self.receptors.copy(),
            "privileged": self.privileged.copy(),
            "hidden": self.state.detach().to("cpu", dtype=torch.float32),
            "environment": self.env.state_dict(),
            "exploration": self.exploration.state_dict(),
        }


def collect_rollout(lanes, policy, curriculum, ppo_config, device, total_steps, executor,
                    on_episode):
    keys = ("receptors", "privileged", "actions", "log_probabilities", "values", "rewards",
            "dones", "executed_actions", "motor_means", "receptor_means", "progress",
            "directed_speed", "yaw_rate", "wheel_opposition", "target_visible", "prior_weight")
    buffers = [{**{key: [] for key in keys}, "hidden_starts": {}} for _ in lanes]
    per_lane = int(ppo_config["rollout_steps"]) // len(lanes)
    sequence_length = int(ppo_config["sequence_length"])
    for index in range(per_lane):
        if index % sequence_length == 0:
            for lane, buffer in zip(lanes, buffers):
                buffer["hidden_starts"][index] = lane.state.detach().to("cpu", dtype=torch.float16)
        with torch.no_grad():
            if len(lanes) == 1:
                lane = lanes[0]
                state, mean, value, motors = policy.step(
                    lane.state, torch.as_tensor(lane.receptors, device=device),
                    torch.as_tensor(lane.privileged, device=device),
                )
                actions, probabilities = sample_action(policy, mean)
                states, actions, probabilities, values, motors = (
                    state[None], actions[None], probabilities[None], value[None], motors[None]
                )
            else:
                states, means, values, motors = policy.step(
                    torch.stack([lane.state for lane in lanes]),
                    torch.as_tensor(np.stack([lane.receptors for lane in lanes]), device=device),
                    torch.as_tensor(np.stack([lane.privileged for lane in lanes]), device=device),
                )
                actions, probabilities = sample_action(policy, means)
        actions = actions.cpu().numpy()
        probabilities = probabilities.cpu().numpy()
        values = values.cpu().numpy()
        motors = motors.cpu().numpy()
        blended = [lane.exploration.apply(action, lane.receptors, total_steps+i)
                   for i, (lane, action) in enumerate(zip(lanes, actions))]
        if executor is None:
            transitions = [lanes[0].env.step(blended[0][0])]
        else:
            futures = [executor.submit(lane.env.step, action)
                       for lane, (action, _) in zip(lanes, blended)]
            transitions = [future.result() for future in futures]
        for i, (lane, buffer, transition) in enumerate(zip(lanes, buffers, transitions)):
            next_receptors, next_privileged, reward, done, info = transition
            action, exploration_info = blended[i]
            sample = {
                "receptors": lane.receptors, "privileged": lane.privileged, "actions": actions[i],
                "executed_actions": action, "log_probabilities": float(probabilities[i]),
                "values": float(values[i]), "rewards": float(reward), "dones": bool(done),
                "motor_means": motors[i], "receptor_means": receptor_side_means(lane.receptors, lane.env.vision),
            }
            for key in ("progress", "directed_speed", "yaw_rate", "wheel_opposition"):
                sample[key] = float(info[key])
            for key in ("target_visible", "prior_weight"):
                sample[key] = float(exploration_info[key])
            for key, value in sample.items():
                buffer[key].append(value)
            if done:
                on_episode()
                if curriculum.record(lane.stage, info["success"]):
                    print(f"curriculum promoted to {STAGE_NAMES[curriculum.current_stage]}", flush=True)
                lane.reset(curriculum, policy)
            else:
                lane.receptors, lane.privileged, lane.state = next_receptors, next_privileged, states[i]
        total_steps += len(lanes)
    rollout = {key: [] for key in (*keys, "advantages", "returns")}
    rollout["hidden_starts"] = {}
    with torch.no_grad():
        bootstrap = policy.critic(torch.as_tensor(
            np.stack([lane.privileged for lane in lanes]), device=device
        )).reshape(-1).cpu().numpy()
    for lane_index, buffer in enumerate(buffers):
        buffer["advantages"], buffer["returns"] = generalized_advantage(
            buffer["rewards"], buffer["values"], buffer["dones"], bootstrap[lane_index],
            float(ppo_config["gamma"]), float(ppo_config["gae_lambda"]),
        )
        for key in rollout.keys() - {"hidden_starts"}:
            rollout[key].extend(buffer[key])
        rollout["hidden_starts"].update(
            {lane_index*per_lane + index: state for index, state in buffer["hidden_starts"].items()}
        )
    rollout["advantages"] = np.asarray(rollout["advantages"], dtype=np.float32)
    return rollout, total_steps


def global_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_global_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(path, policy, optimizer, curriculum, total_steps, config, runtime):
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "completed_update": True,
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "curriculum": curriculum.state_dict(),
        "total_steps": int(total_steps),
        "config": config,
        "architecture": architecture_signature(policy, config),
        "model_report": policy.report,
        "global_rng": global_rng_state(),
        "runtime": runtime,
    }
    atomic_torch_save(payload, path)


def apply_configured_learning_rates(optimizer, ppo_config):
    names = ("actor", "critic", "cns")
    rates = {
        "actor": float(ppo_config["actor_learning_rate"]),
        "critic": float(ppo_config["critic_learning_rate"]),
        "cns": float(ppo_config["cns_learning_rate"]),
    }
    if len(optimizer.param_groups) != len(names):
        raise ValueError(
            f"optimizer parameter-group count mismatch: expected {len(names)}, "
            f"got {len(optimizer.param_groups)}"
        )
    for group, name in zip(optimizer.param_groups, names):
        group["name"] = name
        group["lr"] = rates[name]


def load_checkpoint(path, policy, optimizer, curriculum, device, config, ppo_config):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_ppo = checkpoint.get("config", {}).get("ppo", {})
    if int(saved_ppo.get("parallel_envs", 1)) != int(ppo_config.get("parallel_envs", 1)):
        raise ValueError("Resume checkpoint must use the same parallel_envs setting")
    version = int(checkpoint.get("checkpoint_version", 1))
    if version > CHECKPOINT_VERSION:
        raise ValueError(
            f"checkpoint version {version} is newer than supported version {CHECKPOINT_VERSION}"
        )
    saved = checkpoint.get("architecture") or {}
    if saved.get("vision_sensor", CAMERA_SENSOR) != config["vision"].get("sensor", CAMERA_SENSOR):
        raise ValueError("Resume checkpoint must use the same photoreceptor sensor")
    if "comparison" in config and saved.get("comparison") != config["comparison"]:
        raise ValueError("Resume checkpoint must match the comparison condition and seed")
    if version >= 2:
        expected = architecture_signature(policy, config)
        if saved != expected:
            raise ValueError(
                "checkpoint architecture/config is incompatible with the current run. "
                f"saved={saved}, current={expected}"
            )
        if not bool(checkpoint.get("completed_update", False)):
            raise ValueError("checkpoint was not saved at a completed PPO update boundary")
    try:
        policy.load_state_dict(checkpoint["policy"], strict=True)
    except RuntimeError as error:
        raise ValueError(
            "checkpoint policy structure is incompatible with the current model; "
            "start a new run or select a checkpoint created after the model change"
        ) from error
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
    except ValueError as error:
        raise ValueError(
            "checkpoint optimizer structure is incompatible with the current optimizer"
        ) from error
    # A resumed run follows the learning rates in the current config.  Loading
    # Adam moments must not silently restore obsolete rates from the checkpoint.
    apply_configured_learning_rates(optimizer, ppo_config)
    curriculum.load_state_dict(checkpoint["curriculum"])
    if version >= 2 and checkpoint.get("global_rng") is not None:
        restore_global_rng_state(checkpoint["global_rng"])
    return {
        "path": str(path),
        "version": version,
        "legacy": version < 2,
        "total_steps": int(checkpoint["total_steps"]),
        "runtime": checkpoint.get("runtime") if version >= 2 else None,
    }


def next_interval_boundary(total_steps, interval):
    interval = int(interval)
    return ((int(total_steps)//interval)+1)*interval


def receptor_side_means(values, vision):
    means, offset = [], 0
    for item in vision.sides:
        count = len(item["indices"])
        means.append(float(np.mean(values[offset:offset+count])))
        offset += count
    return means


@torch.no_grad()
def evaluate(policy, env, stage, device, exploration_config, total_steps, episodes=10):
    successes, returns, lengths = [], [], []
    diagnostic = {key: [] for key in (
        "action_left", "action_right", "motor_left", "motor_right",
        "receptor_left", "receptor_right", "progress", "directed_speed", "yaw_rate",
        "target_visible", "prior_weight",
    )}
    controller = VisualExplorationController(exploration_config, env.vision, seed=31_415)
    for _ in range(episodes):
        receptors, privileged = env.reset(stage)
        controller.reset()
        state = policy.initial_state()
        total_reward = 0.0
        for step in range(int(env.config["max_episode_steps"])):
            receptor_tensor = torch.as_tensor(receptors, device=device)
            privileged_tensor = torch.as_tensor(privileged, device=device)
            state, mean, _value, motor_means = policy.step(state, receptor_tensor, privileged_tensor)
            residual_action = torch.tanh(mean).cpu().numpy()
            action, exploration_info = controller.apply(
                residual_action, receptors, total_steps
            )
            eye_means = receptor_side_means(receptors, env.vision)
            receptors, privileged, reward, done, info = env.step(action)
            info.update(exploration_info)
            diagnostic["action_left"].append(float(action[0]))
            diagnostic["action_right"].append(float(action[1]))
            diagnostic["motor_left"].append(float(motor_means[0]))
            diagnostic["motor_right"].append(float(motor_means[1]))
            diagnostic["receptor_left"].append(eye_means[0])
            diagnostic["receptor_right"].append(eye_means[1])
            for key in ("progress", "directed_speed", "yaw_rate"):
                diagnostic[key].append(float(info[key]))
            diagnostic["target_visible"].append(float(info["target_visible"]))
            diagnostic["prior_weight"].append(float(info["prior_weight"]))
            total_reward += reward
            if done:
                successes.append(bool(info["success"]))
                returns.append(total_reward)
                lengths.append(step+1)
                break
    result = {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
    }
    result.update({f"mean_{key}": float(np.mean(values)) if values else 0.0
                   for key, values in diagnostic.items()})
    return result


def train(config_path, resume=None, condition=None, seed_override=None, progress=None):
    config = configure_comparison(load_json(config_path), condition, seed_override)
    if condition is not None and resume is None:
        existing_log = resolve(config["paths"]["log_dir"]) / "training.jsonl"
        existing_checkpoint = resolve(config["paths"]["checkpoint_dir"]) / "latest.pt"
        if existing_log.exists() or existing_checkpoint.exists():
            raise ValueError("Comparison run already exists. Use --resume or a different seed.")
    ppo_config = config["ppo"]
    lane_count = int(ppo_config.get("parallel_envs", 1))
    rollout_steps = int(ppo_config["rollout_steps"])
    sequence_length = int(ppo_config["sequence_length"])
    if lane_count < 1 or sequence_length < 1 or rollout_steps < lane_count:
        raise ValueError("parallel_envs, sequence_length and rollout_steps must be positive")
    if lane_count > 1 and (
        rollout_steps % (lane_count * sequence_length)
        or config["vision"].get("sensor", CAMERA_SENSOR) == CAMERA_SENSOR
    ):
        raise ValueError("Parallel rollouts require the ray sensor and rollout_steps divisible by parallel_envs * sequence_length")
    seed = int(ppo_config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = choose_device(ppo_config["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed)
    curriculum = Curriculum(config["curriculum"], rng)
    circuit = resolve(config["paths"]["circuit"])
    env = LightTargetCartEnv(
        resolve(config["paths"]["mujoco_model"]), circuit,
        config["vision"], config["environment"], config["reward"],
        config["curriculum"], seed,
    )
    evaluation_env = LightTargetCartEnv(
        resolve(config["paths"]["mujoco_model"]), circuit,
        config["vision"], config["environment"], config["reward"],
        config["curriculum"], seed+10_000,
    )
    exploration = VisualExplorationController(config["exploration"], env.vision, seed=seed+30_000)
    lanes = [RolloutLane(env, exploration)]
    for index in range(1, lane_count):
        extra_env = LightTargetCartEnv(
            resolve(config["paths"]["mujoco_model"]), circuit,
            config["vision"], config["environment"], config["reward"],
            config["curriculum"], seed+index,
        )
        lanes.append(RolloutLane(extra_env, VisualExplorationController(
            config["exploration"], extra_env.vision, seed=seed+30_000+index,
        )))
    receptor_side_counts = [len(item["indices"]) for item in env.vision.sides]
    policy = FlynnPolicy(circuit, env.vision.indices, receptor_side_counts, config["network"], device)
    policy.set_cns_trainable(False)
    optimizer = torch.optim.AdamW([
        {"params": policy.actor_parameters(), "lr": float(ppo_config["actor_learning_rate"]), "name": "actor"},
        {"params": policy.critic.parameters(), "lr": float(ppo_config["critic_learning_rate"]), "name": "critic"},
        {"params": policy.cns_parameters(), "lr": float(ppo_config["cns_learning_rate"]), "name": "cns"},
    ])
    checkpoint_dir = resolve(config["paths"]["checkpoint_dir"])
    log_dir = resolve(config["paths"]["log_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    total_steps = 0
    resume_info = None
    if resume:
        resume_info = load_checkpoint(
            Path(resume), policy, optimizer, curriculum, device, config, ppo_config
        )
        total_steps = int(resume_info["total_steps"])
    cns_freeze_steps = int(config["network"]["cns_freeze_steps"])
    cns_trainable = total_steps >= cns_freeze_steps
    policy.set_cns_trainable(cns_trainable)

    restored_runtime = resume_info.get("runtime") if resume_info else None
    episodes_completed = int((restored_runtime or {}).get("episodes_completed", 0))
    phase = "collecting"

    def publish_progress(new_phase=None):
        nonlocal phase
        if new_phase is not None:
            phase = new_phase
        if progress is not None:
            progress(phase, episodes_completed)

    def on_episode():
        nonlocal episodes_completed
        episodes_completed += 1
        publish_progress()

    if restored_runtime is not None:
        snapshots = [restored_runtime, *restored_runtime.get("extra_lanes", [])]
        if len(snapshots) != lane_count:
            raise ValueError("Checkpoint is missing parallel rollout state")
        for lane, snapshot in zip(lanes, snapshots):
            lane.restore(snapshot, device)
        evaluation_env.load_state_dict(restored_runtime["evaluation_environment"])
    else:
        for lane in lanes:
            lane.reset(curriculum, policy)
    next_checkpoint = next_interval_boundary(
        total_steps, ppo_config["checkpoint_every_steps"]
    )
    next_evaluation = next_interval_boundary(
        total_steps, ppo_config["evaluation_every_steps"]
    )
    log_path = log_dir/"training.jsonl"
    device_report = {"device": str(device), "parallel_envs": lane_count}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        device_report.update({
            "gpu": properties.name,
            "gpu_memory_gb": round(properties.total_memory/(1024**3), 2),
            "torch_cuda": torch.version.cuda,
        })
    print(json.dumps({**device_report, "model": policy.report,
                      "photoreceptors": env.vision.report}, ensure_ascii=False), flush=True)
    stop_requested = False
    saved_on_stop = False
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_graceful_stop(_signum, _frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("Ctrl+C 감지: 현재 rollout과 PPO 업데이트를 마친 뒤 안전하게 저장합니다. "
              "즉시 강제 종료하려면 Ctrl+C를 한 번 더 누르세요.", flush=True)

    def save_current(*paths):
        publish_progress("saving")
        snapshot = lanes[0].snapshot()
        snapshot["episodes_completed"] = episodes_completed
        snapshot["evaluation_environment"] = evaluation_env.state_dict()
        if lane_count > 1:
            snapshot["extra_lanes"] = [lane.snapshot() for lane in lanes[1:]]
        for path in paths:
            save_checkpoint(
                path, policy, optimizer, curriculum, total_steps, config, snapshot
            )

    signal.signal(signal.SIGINT, request_graceful_stop)
    executor = ThreadPoolExecutor(max_workers=lane_count) if lane_count > 1 else None
    try:
        with log_path.open("a", encoding="utf-8") as log:
            if resume_info:
                resume_record = {
                    "event": "resume",
                    "checkpoint": resume_info["path"],
                    "checkpoint_version": resume_info["version"],
                    "legacy_checkpoint": resume_info["legacy"],
                    "restored_runtime": restored_runtime is not None,
                    "restored_steps": total_steps,
                    "next_evaluation": next_evaluation,
                    "next_checkpoint": next_checkpoint,
                    "learning_rates": {
                        group["name"]: group["lr"] for group in optimizer.param_groups
                    },
                }
                print(json.dumps(resume_record, ensure_ascii=False), flush=True)
                log.write(json.dumps(resume_record, ensure_ascii=False)+"\n"); log.flush()
            while total_steps < int(ppo_config["total_environment_steps"]):
                if not cns_trainable and total_steps >= cns_freeze_steps:
                    policy.set_cns_trainable(True)
                    cns_trainable = True
                    print(json.dumps({"steps": total_steps, "event": "cns_unfrozen",
                                      "cns_learning_rate": ppo_config["cns_learning_rate"]}), flush=True)
                started = time.perf_counter()
                publish_progress("collecting")
                rollout, total_steps = collect_rollout(
                    lanes, policy, curriculum, ppo_config, device, total_steps, executor, on_episode
                )
                publish_progress("updating")
                metrics = ppo_sequence_update(policy, optimizer, rollout, ppo_config, device)
                record = {
                    "steps": total_steps,
                    "episodes_completed": episodes_completed,
                    "stage": curriculum.current_stage,
                    "stage_name": STAGE_NAMES[curriculum.current_stage],
                    "rolling_success": curriculum.success_rate(),
                    "mean_rollout_reward": float(np.mean(rollout["rewards"])),
                    "mean_action_left": float(np.mean(np.asarray(rollout["executed_actions"])[:, 0])),
                    "mean_action_right": float(np.mean(np.asarray(rollout["executed_actions"])[:, 1])),
                    "mean_residual_left": float(np.mean(np.asarray(rollout["actions"])[:, 0])),
                    "mean_residual_right": float(np.mean(np.asarray(rollout["actions"])[:, 1])),
                    "mean_motor_left": float(np.mean(np.asarray(rollout["motor_means"])[:, 0])),
                    "mean_motor_right": float(np.mean(np.asarray(rollout["motor_means"])[:, 1])),
                    "mean_receptor_left": float(np.mean(np.asarray(rollout["receptor_means"])[:, 0])),
                    "mean_receptor_right": float(np.mean(np.asarray(rollout["receptor_means"])[:, 1])),
                    "mean_progress": float(np.mean(rollout["progress"])),
                    "mean_directed_speed": float(np.mean(rollout["directed_speed"])),
                    "mean_yaw_rate": float(np.mean(rollout["yaw_rate"])),
                    "mean_wheel_opposition": float(np.mean(rollout["wheel_opposition"])),
                    "visible_fraction": float(np.mean(rollout["target_visible"])),
                    "mean_prior_weight": float(np.mean(rollout["prior_weight"])),
                    "cns_trainable": cns_trainable,
                    "seconds": time.perf_counter()-started,
                    **metrics,
                }
                print(json.dumps(record, ensure_ascii=False), flush=True)
                log.write(json.dumps(record, ensure_ascii=False)+"\n"); log.flush()

                if stop_requested:
                    save_current(checkpoint_dir/"latest.pt")
                    saved_on_stop = True
                    stop_record = {
                        "steps": total_steps,
                        "event": "graceful_stop_checkpoint_saved",
                        "checkpoint": str(checkpoint_dir/"latest.pt"),
                    }
                    print(json.dumps(stop_record, ensure_ascii=False), flush=True)
                    log.write(json.dumps(stop_record, ensure_ascii=False)+"\n"); log.flush()
                    break
                if total_steps >= next_evaluation:
                    publish_progress("evaluating")
                    evaluation = evaluate(
                        policy, evaluation_env, curriculum.current_stage, device,
                        config["exploration"], total_steps,
                    )
                    evaluation_record = {"steps": total_steps, "evaluation": evaluation,
                                         "stage": curriculum.current_stage}
                    print(json.dumps(evaluation_record, ensure_ascii=False), flush=True)
                    log.write(json.dumps(evaluation_record, ensure_ascii=False)+"\n"); log.flush()
                    while total_steps >= next_evaluation:
                        next_evaluation += int(ppo_config["evaluation_every_steps"])
                if stop_requested:
                    save_current(checkpoint_dir/"latest.pt")
                    saved_on_stop = True
                    stop_record = {
                        "steps": total_steps,
                        "event": "graceful_stop_checkpoint_saved",
                        "checkpoint": str(checkpoint_dir/"latest.pt"),
                    }
                    print(json.dumps(stop_record, ensure_ascii=False), flush=True)
                    log.write(json.dumps(stop_record, ensure_ascii=False)+"\n"); log.flush()
                    break
                if total_steps >= next_checkpoint:
                    save_current(
                        checkpoint_dir/f"step_{total_steps:09d}.pt",
                        checkpoint_dir/"latest.pt",
                    )
                    while total_steps >= next_checkpoint:
                        next_checkpoint += int(ppo_config["checkpoint_every_steps"])
                if stop_requested:
                    save_current(checkpoint_dir/"latest.pt")
                    saved_on_stop = True
                    stop_record = {
                        "steps": total_steps,
                        "event": "graceful_stop_checkpoint_saved",
                        "checkpoint": str(checkpoint_dir/"latest.pt"),
                    }
                    print(json.dumps(stop_record, ensure_ascii=False), flush=True)
                    log.write(json.dumps(stop_record, ensure_ascii=False)+"\n"); log.flush()
                    break
            if not saved_on_stop:
                save_current(checkpoint_dir/"latest.pt")
            publish_progress("stopped" if stop_requested else "complete")
    except KeyboardInterrupt:
        publish_progress("stopped")
        print(json.dumps({
            "steps": total_steps,
            "event": "forced_interrupt_no_unsafe_checkpoint",
            "message": "마지막 안전 체크포인트는 유지되며 현재 부분 rollout/update는 저장하지 않았습니다.",
        }, ensure_ascii=False), flush=True)
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
        if executor is not None:
            executor.shutdown()
        for lane in lanes:
            lane.env.close()
        evaluation_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    train(args.config.resolve(), args.resume, args.condition, args.seed)
