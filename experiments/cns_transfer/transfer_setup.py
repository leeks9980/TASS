"""Path and backend setup before importing MuJoCo."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def prepare(config):
    legacy = str(HERE.parent / "flynn_rl_cart")
    if legacy not in sys.path:
        sys.path.insert(0, legacy)
    backend = config["training"]["mujoco_gl"]
    if "mujoco" in sys.modules and os.environ.get("MUJOCO_GL") != backend:
        raise RuntimeError("Restart Python before selecting a different MuJoCo backend.")
    os.environ["MUJOCO_GL"] = backend
    settings = config["training"]
    if settings["parallel_envs"] < 1 or settings["rollout_steps_per_env"] < 1:
        raise ValueError("parallel_envs and rollout_steps_per_env must be positive.")
    if min(settings[k] for k in ("sequence_length", "update_epochs", "checkpoint_every_steps", "total_steps")) < 1:
        raise ValueError("Sequence, epoch, checkpoint and total step settings must be positive.")
    if settings["parallel_envs"] > 1 and backend == "glfw":
        raise ValueError("Parallel camera renderers require egl or osmesa; glfw uses one environment.")
    environment = config["environment"]
    stages = [entry["from_step"] for entry in environment["curriculum"]]
    if not stages or stages != sorted(set(stages)) or stages[0] != 0:
        raise ValueError("Curriculum must start at step 0 and have strictly increasing boundaries.")
    if environment["physics_steps"] < 1 or environment["max_episode_steps"] < 1:
        raise ValueError("Physics and episode step limits must be positive.")
    return config


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        return prepare(json.load(handle))


def path_for(config, key):
    return (HERE / config["paths"][key]).resolve()
