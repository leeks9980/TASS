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
    settings = config["training"]
    backend = settings["mujoco_gl"]
    if backend not in ("glfw", "egl", "osmesa"):
        raise ValueError("mujoco_gl must be glfw, egl or osmesa.")
    environment_vars = {"MUJOCO_GL": backend}
    if backend == "egl" and settings.get("egl_device_id") is not None:
        environment_vars["MUJOCO_EGL_DEVICE_ID"] = str(settings["egl_device_id"])
    if "mujoco" in sys.modules and any(os.environ.get(k) != v for k, v in environment_vars.items()):
        raise RuntimeError("Restart the kernel before changing the MuJoCo backend or EGL device.")
    os.environ.update(environment_vars)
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
    if not 0 <= config["vision"]["target_emission"] <= 1:
        raise ValueError("target_emission must be between 0 and 1.")
    required = ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy",
                "incoming_sum.npy", "annotations.feather", "neurotransmitters.feather",
                "photoreceptor_hex_map.feather")
    circuit = path_for(config, "circuit")
    missing = [name for name in required if not (circuit / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing partial CNS data in {circuit}: {', '.join(missing)}")
    if not path_for(config, "arena").is_file():
        raise FileNotFoundError(f"Arena XML not found: {path_for(config, 'arena')}")
    return config


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        return prepare(json.load(handle))


def path_for(config, key):
    return (HERE / config["paths"][key]).resolve()
