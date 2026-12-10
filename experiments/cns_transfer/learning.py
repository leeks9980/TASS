"""Recurrent PPO with a fixed motor interface and parallel camera environments."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

from flynn_model import FlynnPolicy
from ppo import generalized_advantage
from pursuit import Pursuit
from transfer_setup import path_for
from stereo import load_layout
from training_output import TrainingOutput


class CommandCNS(FlynnPolicy):
    def __init__(self, circuit, layout, config, device):
        super().__init__(circuit, layout.indices, [len(eye["indices"]) for eye in layout.sides],
                         {**config["cns"], "weight_training": "source_gain",
                          "preserve_transmitter_sign": True, "readout_hidden": 1}, device)
        # Only CNS parameters and the training-only critic enter the optimizer.
        del self.actor, self.motor_log_gain, self.log_std
        interface = config["command"]
        self.register_buffer("neutral", torch.tensor(interface["motor_neutral"], device=device), persistent=False)
        self.motor_scale = float(interface["motor_scale"])
        self.std = float(interface["exploration_std"])
        if self.std <= 0 or self.motor_scale <= 0 or self.neutral.shape != (2,):
            raise ValueError("Expected positive exploration_std, motor_scale and two motor neutral values.")

    def step(self, state, receptors, privileged):
        sensory = torch.zeros_like(state)
        sensory.index_copy_(-1, self.receptor_indices, receptors * self.receptor_drive_scale)
        leak = torch.sigmoid(self.leak_logits[self.node_classes])
        next_state = leak * state + (1.0 - leak) * torch.tanh(self.recurrent(state) + sensory + self.bias)
        next_state = next_state.clamp(-self.state_clip, self.state_clip)
        motor = torch.stack((next_state[..., self.left_motor_indices].mean(-1),
                             next_state[..., self.right_motor_indices].mean(-1)), dim=-1)
        left, right = ((motor - self.neutral) * self.motor_scale).unbind(-1)
        mean = torch.stack(((left + right) / 2, (right - left) / 2), dim=-1)
        return next_state, mean, self.critic(privileged).squeeze(-1), motor

    def project_parameters(self):
        with torch.no_grad():
            self.leak_logits.clamp_(-8, 8)
            self.bias.clamp_(-3, 3)


def select_device(config):
    value = config["training"]["device"]
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else value)
    if device.type == "cuda" and (not torch.cuda.is_available()
                                 or (device.index is not None and device.index >= torch.cuda.device_count())):
        raise RuntimeError(f"Requested {device}, but this kernel sees {torch.cuda.device_count()} CUDA GPUs "
                           f"(PyTorch CUDA build: {torch.version.cuda}).")
    return device


@contextmanager
def lanes(config, layout):
    settings = config["training"]
    with ExitStack() as stack:
        workers, environments = [], []
        for index in range(settings["parallel_envs"]):
            # OpenGL contexts are constructed, rendered and freed on their owning thread.
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            try:
                env = worker.submit(Pursuit, config, layout, settings["seed"] + index).result()
            except (ImportError, RuntimeError, ValueError) as error:
                raise RuntimeError(f"Camera lane {index + 1} failed with backend "
                                   f"{settings['mujoco_gl']}: {error}") from error
            stack.callback(lambda w=worker, e=env: w.submit(e.close).result())
            workers.append(worker)
            environments.append(env)
        yield workers, environments


def check_runtime(config):
    """Explicit notebook preflight: check sparse backward and render one frame per lane."""
    device = select_device(config)
    layout = load_layout(path_for(config, "circuit"))
    values = torch.ones(2, device=device)
    sparse = torch.sparse_csr_tensor(torch.tensor([0, 1, 2], device=device),
                                     torch.tensor([0, 1], device=device), values, size=(2, 2))
    probe = torch.ones((2, 1), device=device, requires_grad=True)
    (sparse @ probe).sum().backward()
    with lanes(config, layout) as (workers, environments):
        tasks = [worker.submit(env.reset, 0) for worker, env in zip(workers, environments)]
        counts = [int(task.result()[0].size) for task in tasks]
    print(json.dumps({"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                      "device": str(device), "backend": config["training"]["mujoco_gl"],
                      "parallel_envs_checked": len(counts), "receptors_per_lane": counts}, ensure_ascii=False))


def advance(env, action, steps):
    observation, reward, done, success = env.step(action)
    episode = (success, env.episode_return) if done else None
    if done:
        observation = env.reset(steps)
    return observation, reward, done, episode


def collect(policy, workers, environments, observations, hidden, steps, length, config, device,
            report_steps):
    records = {key: [] for key in ("receptors", "critic", "raw", "logp", "rewards", "done", "value", "motor")}
    starts, outcomes = {}, []
    count = len(environments)
    settings = config["training"]
    with torch.no_grad():
        for tick in range(length):
            if tick % settings["sequence_length"] == 0:
                starts[tick] = hidden.cpu()
            receptors, critic = (np.stack(values) for values in zip(*observations))
            hidden, mean, value, motor = policy.step(hidden, torch.as_tensor(receptors, device=device),
                                                      torch.as_tensor(critic, device=device))
            distribution = Normal(mean, policy.std)
            raw = distribution.sample()
            actions = raw.tanh().cpu().numpy()
            steps += count
            futures = [worker.submit(advance, env, action, steps)
                       for worker, env, action in zip(workers, environments, actions)]
            observations, rewards, done, episodes = zip(*(future.result() for future in futures))
            outcomes.extend(episode for episode in episodes if episode is not None)
            for key, data in zip(records, (receptors, critic, raw.cpu().numpy(),
                                           distribution.log_prob(raw).sum(-1).cpu().numpy(),
                                           rewards, done, value.cpu().numpy(), motor.cpu().numpy())):
                records[key].append(data)
            hidden = hidden * torch.as_tensor(np.logical_not(done), device=device)[:, None]
            report_steps(steps)
        _, critic = (np.stack(values) for values in zip(*observations))
        bootstrap = policy.critic(torch.as_tensor(critic, device=device)).squeeze(-1).cpu().numpy()
    data = {key: np.asarray(value) for key, value in records.items()}
    advantages, returns = zip(*(
        generalized_advantage(data["rewards"][:, i], data["value"][:, i], data["done"][:, i],
                              bootstrap[i], settings["gamma"], settings["gae_lambda"])
        for i in range(count)
    ))
    advantage = np.stack(advantages, axis=1)
    data["advantages"] = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    data["returns"] = np.stack(returns, axis=1)
    return data, starts, observations, hidden, steps, outcomes


def update(policy, optimizer, data, starts, settings, rng, device):
    batches = list(starts)
    metrics = []
    inputs = {key: torch.as_tensor(data[key], device=device) for key in
              ("receptors", "critic", "raw", "logp", "done", "advantages", "returns")}
    for _ in range(settings["update_epochs"]):
        rng.shuffle(batches)
        for start in batches:
            hidden = starts[start].to(device)
            stop = min(start + settings["sequence_length"], len(data["rewards"]))
            policy_losses, value_losses = [], []
            for tick in range(start, stop):
                hidden, mean, value, _ = policy.step(hidden, inputs["receptors"][tick], inputs["critic"][tick])
                # The tanh Jacobian cancels in the PPO ratio for the same stored sample.
                logp = Normal(mean, policy.std).log_prob(inputs["raw"][tick]).sum(-1)
                ratio = (logp - inputs["logp"][tick]).clamp(-20, 20).exp()
                clip = settings["clip_ratio"]
                advantage = inputs["advantages"][tick]
                policy_losses.append(-torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage))
                value_losses.append((value - inputs["returns"][tick]).square())
                hidden = hidden * (~inputs["done"][tick])[:, None]
            loss_actor = torch.stack(policy_losses).mean()
            loss_value = torch.stack(value_losses).mean()
            optimizer.zero_grad(set_to_none=True)
            (loss_actor + settings["value_coefficient"] * loss_value).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), settings["max_gradient_norm"], error_if_nonfinite=True)
            optimizer.step()
            policy.project_parameters()
            metrics.append((float(loss_actor.detach()), float(loss_value.detach())))
    return np.mean(metrics, axis=0).tolist()


def save_atomic(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_record(path, record):
    line = json.dumps(record, allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def signature(config):
    return {
        **{key: config[key] for key in ("cns", "environment", "reward")},
        "vision_layout": "whole-frame-hex-rows-v2",
        "vision": {k: config["vision"][k] for k in
                   ("width", "height", "retention", "patch_radius_px", "target_emission")},
        "command": {key: value for key, value in config["command"].items() if key != "exploration_std"},
        "arena_sha256": sha256(path_for(config, "arena").read_bytes()).hexdigest(),
    }


def train(config, resume=None, *, notebook=False):
    boundaries = [stage["from_step"] for stage in config["environment"]["curriculum"]]
    with TrainingOutput(config["training"]["total_steps"], boundaries, notebook=notebook) as output:
        return _train(config, resume, output)


def _train(config, resume, output):
    settings = config["training"]
    run_dir = path_for(config, "run_dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    latest, log = run_dir / "latest.pt", run_dir / "training.jsonl"
    if resume is None and (latest.exists() or log.exists()):
        raise FileExistsError(f"{run_dir} already has a run. Use --resume or a different run_dir.")
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    device = select_device(config)
    output.event(f"[학습 시작] {device} | 병렬 환경 {settings['parallel_envs']}개 | "
                 f"목표 {settings['total_steps']:,} 스텝")
    circuit = path_for(config, "circuit")
    layout = load_layout(circuit)
    policy = CommandCNS(circuit, layout, config, device)
    optimizer = torch.optim.AdamW([
        {"params": policy.cns_parameters(), "lr": settings["cns_lr"]},
        {"params": policy.critic.parameters(), "lr": settings["critic_lr"]},
    ])
    contract = signature(config)
    steps, episode_count = 0, 0
    recent = deque(maxlen=200)
    saved = None
    if resume is not None:
        saved = torch.load(Path(resume), map_location="cpu", weights_only=True)
        if (saved["signature"] != contract or len(saved["lanes"]) != settings["parallel_envs"]
                or saved["exploration_std"] != config["command"]["exploration_std"]):
            raise ValueError("Resume requires the same experiment, exploration noise and lane count.")
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        for group, setting in zip(optimizer.param_groups, ("cns_lr", "critic_lr")):
            group["lr"] = settings[setting]
        steps, episode_count = saved["steps"], saved["episodes"]
        recent.extend(saved["recent"])
        rng.bit_generator.state = saved["update_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        write_record(log, {"event": "resume", "steps": steps, "checkpoint": str(resume)})
        output.event(f"[재개] {steps:,} 스텝 · {Path(resume).name}")
    output.status("환경 준비", steps, episode_count, recent, force=True)
    with lanes(config, layout) as (workers, environments):
        if saved is None:
            hidden = policy.initial_state().expand(len(environments), -1).clone()
            tasks = [worker.submit(env.reset, steps) for worker, env in zip(workers, environments)]
        else:
            hidden = saved["hidden"].to(device)
            tasks = [worker.submit(env.restore, state)
                     for worker, env, state in zip(workers, environments, saved["lanes"])]
        observations = tuple(task.result() for task in tasks)
        last_saved = steps if saved is not None else None
        output.begin(steps)
        output.status("경험 수집", steps, episode_count, recent, force=True)

        def report_collection(collected):
            output.status("경험 수집", collected, episode_count, recent)

        try:
            while steps < settings["total_steps"]:
                remaining = settings["total_steps"] - steps
                length = min(settings["rollout_steps_per_env"],
                             (remaining + len(environments) - 1) // len(environments))
                data, starts, observations, hidden, steps, episodes = collect(
                    policy, workers, environments, observations, hidden, steps, length, config, device,
                    report_collection)
                output.status("PPO 업데이트", steps, episode_count, recent, force=True)
                actor_loss, critic_loss = update(policy, optimizer, data, starts, settings, rng, device)
                outcomes = [bool(success) for success, _ in episodes]
                episode_count += len(outcomes)
                recent.extend(outcomes)
                if (last_saved is None or steps - last_saved >= settings["checkpoint_every_steps"]
                        or steps >= settings["total_steps"]):
                    output.status("저장 중", steps, episode_count, recent, force=True)
                    snapshots = [worker.submit(env.state_dict) for worker, env in zip(workers, environments)]
                    payload = {"steps": steps, "episodes": episode_count, "recent": list(recent),
                               "signature": contract, "config": config,
                               "exploration_std": config["command"]["exploration_std"],
                               "policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                               "hidden": hidden.cpu(), "lanes": [future.result() for future in snapshots],
                               "update_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                               "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
                    save_atomic(latest, payload)
                    last_saved = steps
                    write_record(log, {"event": "checkpoint_saved", "steps": steps, "path": str(latest)})
                    output.event(f"[저장 완료] {steps:,} 스텝 → {latest.name}")
                actions = np.tanh(data["raw"])
                recent_100 = list(recent)[-100:]
                write_record(log, {"body": "kinematic", "steps": steps, "episodes": episode_count,
                                   "episode_success": outcomes,
                                   "rolling_success_100": sum(recent_100) / len(recent_100) if recent_100 else None,
                                   "rolling_success_200": sum(recent) / 200 if len(recent) == 200 else None,
                                   "mean_forward_command": float(actions[..., 0].mean()),
                                   "mean_yaw_command": float(actions[..., 1].mean()),
                                   "mean_motor_left": float(data["motor"][..., 0].mean()),
                                   "mean_motor_right": float(data["motor"][..., 1].mean()),
                                   "action_saturation": float(np.mean(np.abs(actions) > 0.95)),
                                   "actor_loss": actor_loss, "critic_loss": critic_loss})
                output.status("경험 수집" if steps < settings["total_steps"] else "학습 완료",
                              steps, episode_count, recent, force=True)
        except KeyboardInterrupt:
            saved_label = f"{last_saved:,} 스텝" if last_saved is not None else "아직 없음"
            output.status("중단", steps, episode_count, recent, force=True)
            output.event(f"[학습 중단] 마지막 체크포인트 {saved_label}")
        else:
            output.event(f"[학습 종료] {steps:,} 스텝 | 마지막 저장 {latest.name}")
    return latest


def load_evaluation_policy(config, checkpoint, layout):
    root = path_for(config, "circuit")
    device = select_device(config)
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if saved["signature"] != signature(config):
        raise ValueError("Evaluation settings must match the checkpoint's command, vision and environment.")
    policy = CommandCNS(root, layout, config, device)
    policy.load_state_dict(saved["policy"])
    policy.eval()
    return policy, saved["steps"]


@torch.no_grad()
def evaluate(config, checkpoint, body):
    layout = load_layout(path_for(config, "circuit"))
    policy, checkpoint_steps = load_evaluation_policy(config, checkpoint, layout)
    device = policy.bias.device
    results = []
    settings = config["evaluation"]
    if settings["episodes"] < 1:
        raise ValueError("Evaluation requires at least one episode.")
    output = path_for(config, "run_dir") / "evaluation.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reset each body with identical independent seeds and the widest target range.
    stage_steps = config["environment"]["curriculum"][-1]["from_step"]
    env = Pursuit(config, layout, settings["seed"], body=body)
    try:
        for index in range(settings["episodes"]):
            env.rng = np.random.default_rng(settings["seed"] + index)
            receptors, critic = env.reset(stage_steps)
            hidden = policy.initial_state()
            done = False
            while not done:
                hidden, mean, _, _ = policy.step(hidden, torch.as_tensor(receptors, device=device),
                                                 torch.as_tensor(critic, device=device))
                (receptors, critic), _, done, success = env.step(mean.tanh().cpu().numpy())
            results.append(bool(success))
    finally:
        env.close()
    record = {"body": body, "steps": checkpoint_steps, "episodes": len(results),
              "success_rate": sum(results) / len(results), "episode_success": results,
              "checkpoint": str(checkpoint)}
    write_record(output, record)
    print(json.dumps(record, allow_nan=False), flush=True)
    return record
