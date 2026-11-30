"""Shared settings for the three CNS comparison conditions."""

from pathlib import Path

CONDITIONS = ("partial-vision", "full-vision", "full-vision-wind")


def configure_comparison(config, condition=None, seed=None):
    if condition is None:
        if seed is not None:
            raise ValueError("--seed requires --condition")
        return config

    paths = config["paths"]
    reference = str((Path(__file__).resolve().parent / paths["circuit"]).resolve())
    config["vision"]["mapping_folder"] = reference
    config["network"]["motor_reference"] = reference
    config["network"]["wind_input"] = condition == "full-vision-wind"
    if condition != "partial-vision":
        paths["circuit"] = "../../full_cns"
    if seed is not None:
        config["ppo"]["seed"] = seed
    config["comparison"] = {"condition": condition, "seed": config["ppo"]["seed"]}
    run_name = f"{condition}/seed_{config['ppo']['seed']}"
    for key in ("checkpoint_dir", "log_dir"):
        paths[key] = f"{paths[key]}/comparison/{run_name}"
    return config
