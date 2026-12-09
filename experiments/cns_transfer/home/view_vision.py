"""Inspect stereo input from the same sensor used during training."""

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from transfer_setup import load_config, path_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    config = load_config(args.config)
    import numpy as np
    from pursuit import Pursuit
    from stereo import load_layout

    layout = load_layout(path_for(config, "circuit"))
    settings = config["vision"]
    env = Pursuit(config, layout, config["training"]["seed"])
    try:
        root = tk.Tk()
        root.title("TASS 양안 시각 확인")
        for column in range(2):
            root.columnconfigure(column, weight=1)
        titles = ("왼쪽 카메라", "오른쪽 카메라", "왼쪽 CNS 입력", "오른쪽 CNS 입력")
        tiles = []
        for i, title in enumerate(titles):
            column, row = i % 2, (i // 2) * 2
            ttk.Label(root, text=title).grid(row=row, column=column, pady=(8, 0))
            tile = ttk.Label(root)
            tile.grid(row=row + 1, column=column, padx=8)
            tiles.append(tile)
        status = ttk.Label(root)
        status.grid(row=4, column=0, columnspan=2, pady=8)
        ttk.Label(root, text="↑ ↓ ← → 구체 이동   |   R 초기화").grid(
            row=5, column=0, columnspan=2, pady=(0, 8))

        def show():
            values = env.camera.last
            receptors = []
            labels = []
            offset = 0
            for side, (x, y) in zip(layout.sides, env.camera.centers):
                count = len(x)
                brightness = values[offset:offset + count]
                offset += count
                image = np.zeros_like(env.camera.frames[0])
                intensity = (brightness * 255).astype(np.uint8)
                np.maximum.at(image[..., 0], (y, x), intensity)
                np.maximum.at(image[..., 1], (y, x), intensity)
                np.maximum.at(image[..., 2], (y, x), intensity)
                receptors.append(image)
                active = np.count_nonzero(brightness > settings["preview_marker_threshold"])
                labels.append(f"{side['side']}: {active}/{count}  최대 밝기 {brightness.max():.2f}")
            for tile, image in zip(tiles, [*env.camera.frames, *receptors]):
                height, width = image.shape[:2]
                ppm = f"P6\n{width} {height}\n255\n".encode() + image.tobytes()
                tile.image = tk.PhotoImage(data=ppm, format="PPM").zoom(settings["preview_scale"])
                tile.configure(image=tile.image)
            status.configure(text="    |    ".join(labels))

        def move(event):
            dx, dy = directions[event.keysym]
            step = settings["target_move_m"]
            yaw = env.data.qpos[2]
            c, s = np.cos(yaw), np.sin(yaw)
            env.move_target(step * (c * dx - s * dy), step * (s * dx + c * dy))
            show()
            return "break"

        def reset(_event=None):
            env.reset(0)
            show()

        directions = {"Up": (1, 0), "Down": (-1, 0), "Left": (0, 1), "Right": (0, -1)}
        for key in directions:
            root.bind(f"<KeyPress-{key}>", move)
        root.bind("<KeyPress-r>", reset)
        root.bind("<KeyPress-R>", reset)
        reset()
        root.mainloop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
