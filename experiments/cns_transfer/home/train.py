"""Windows CLI for the shared transfer experiment."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from transfer_setup import load_config, path_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    actions = parser.add_subparsers(dest="action")
    training = actions.add_parser("train")
    training.add_argument("--resume", type=Path)
    evaluation = actions.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path)
    parser.set_defaults(action="train", resume=None)
    args = parser.parse_args()
    config = load_config(args.config)
    from learning import evaluate, train

    if args.action == "train":
        train(config, resume=args.resume)
    else:
        checkpoint = args.checkpoint or path_for(config, "run_dir") / "latest.pt"
        for body in ("kinematic", "cart"):
            evaluate(config, checkpoint, body)


if __name__ == "__main__":
    main()
