"""Inspect stereo input or watch a saved CNS policy pursue the target."""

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
    parser.add_argument("--checkpoint", type=Path, nargs="?", const=Path("latest.pt"),
                        help="Watch a saved policy. Omit the path to load latest.pt from run_dir.")
    parser.add_argument("--body", choices=("cart", "kinematic"), default="cart")
    parser.add_argument("--stage", type=int, help="Target spawn stage; defaults to the checkpoint's stage.")
    args = parser.parse_args()
    config = load_config(args.config)
    import numpy as np
    from pursuit import Pursuit
    from stereo import load_layout

    layout = load_layout(path_for(config, "circuit"))
    settings = config["vision"]
    policy, checkpoint_steps = None, 0
    if args.checkpoint is not None:
        import torch
        from learning import load_evaluation_policy

        checkpoint = args.checkpoint
        if checkpoint == Path("latest.pt"):
            checkpoint = path_for(config, "run_dir") / checkpoint
        policy, checkpoint_steps = load_evaluation_policy(config, checkpoint, layout)
    stages = config["environment"]["curriculum"]
    if args.stage is not None and not 1 <= args.stage <= len(stages):
        parser.error(f"--stage must be between 1 and {len(stages)}")
    reset_steps = stages[args.stage - 1]["from_step"] if args.stage is not None else checkpoint_steps
    env = Pursuit(config, layout, config["training"]["seed"],
                  body=args.body if policy is not None else "kinematic")
    running = done = False
    outcome = "일시정지"
    observation = hidden = None
    command = np.zeros(2)
    try:
        root = tk.Tk()
        root.title(f"TASS 체크포인트 주행 · {args.body} · {checkpoint_steps:,} 스텝"
                   if policy is not None else "TASS 양안 시각 확인")
        for column in range(2):
            root.columnconfigure(column, weight=1)
        titles = ("왼쪽 카메라", "오른쪽 카메라", "왼쪽 CNS 입력 (수용체 재구성)", "오른쪽 CNS 입력 (수용체 재구성)")
        tiles = []
        for i, title in enumerate(titles):
            column, row = i % 2, (i // 2) * 2
            ttk.Label(root, text=title).grid(row=row, column=column, pady=(8, 0))
            tile = ttk.Label(root)
            tile.grid(row=row + 1, column=column, padx=8)
            tiles.append(tile)
        status = ttk.Label(root)
        status.grid(row=4, column=0, columnspan=3, pady=8)
        controls = "↑ ↓ ← → 구체 이동   |   R 초기화"
        if policy is not None:
            controls = "Space 시작·일시정지   |   " + controls
            ttk.Label(root, text="위에서 본 이동 경로").grid(row=0, column=2, padx=8)
            arena = tk.Canvas(root, width=280, height=280, background="#20262d", highlightthickness=0)
            arena.grid(row=1, column=2, rowspan=3, padx=8, sticky="n")
        ttk.Label(root, text=controls).grid(row=5, column=0, columnspan=3, pady=(0, 8))
        trail = []

        def draw_arena():
            def pixels(x, y):
                scale = 126 / env.limit
                return 140 + x * scale, 140 - y * scale

            arena.delete("all")
            arena.create_rectangle(14, 14, 266, 266, outline="#718096")
            if len(trail) > 1:
                arena.create_line(*(coordinate for point in trail for coordinate in pixels(*point)),
                                  fill="#68a5cf", width=2)
            x, y, yaw = env.data.qpos[:3]
            cx, cy = pixels(x, y)
            tx, ty = pixels(*env.data.mocap_pos[0, :2])
            arena.create_oval(tx-6, ty-6, tx+6, ty+6, fill="#f5dc74", outline="")
            arena.create_oval(cx-5, cy-5, cx+5, cy+5, fill="#82cbff", outline="")
            arena.create_line(cx, cy, cx+17*np.cos(yaw), cy-17*np.sin(yaw),
                              fill="#82cbff", arrow="last", width=2)

        def show():
            values = env.camera.last
            receptors = []
            labels = []
            offset = 0
            for side, input_image in zip(layout.sides, env.camera.input_images()):
                count = len(side["indices"])
                brightness = values[offset:offset + count]
                offset += count
                intensity = (input_image * 255).astype(np.uint8)
                receptors.append(np.repeat(intensity[..., None], 3, axis=-1))
                active = np.count_nonzero(brightness > settings["preview_marker_threshold"])
                labels.append(f"{side['side']}: {active}/{count}  최대 밝기 {brightness.max():.2f}")
            for tile, image in zip(tiles, [*env.camera.frames, *receptors]):
                height, width = image.shape[:2]
                ppm = f"P6\n{width} {height}\n255\n".encode() + image.tobytes()
                tile.image = tk.PhotoImage(data=ppm, format="PPM").zoom(settings["preview_scale"])
                tile.configure(image=tile.image)
            if policy is not None:
                draw_arena()
                label = (f"{outcome} · {env.stage + 1}단계 · {env.count}스텝 · "
                         f"표적 {env.distance():.2f}m · 전진 {command[0]:+.2f}m/s · "
                         f"회전 {command[1]:+.2f}rad/s")
                labels.insert(0, label)
            status.configure(text="    |    ".join(labels), wraplength=1000)

        def move(event):
            nonlocal observation
            dx, dy = directions[event.keysym]
            step = settings["target_move_m"]
            yaw = env.data.qpos[2]
            c, s = np.cos(yaw), np.sin(yaw)
            observation = env.move_target(step * (c * dx - s * dy), step * (s * dx + c * dy))
            show()
            return "break"

        def reset(_event=None):
            nonlocal observation, hidden, running, done, outcome
            observation = env.reset(reset_steps)
            if policy is not None:
                hidden = policy.initial_state()
            running = done = False
            outcome = "일시정지"
            command.fill(0)
            trail[:] = [tuple(env.data.qpos[:2])]
            show()

        def tick():
            nonlocal observation, hidden, running, done, outcome
            if not running:
                return
            receptors, critic = observation
            device = policy.bias.device
            with torch.no_grad():
                hidden, mean, _, _ = policy.step(
                    hidden, torch.as_tensor(receptors, device=device), torch.as_tensor(critic, device=device))
                normalized = mean.tanh().cpu().numpy()
            command[:] = normalized * (config["command"]["max_forward_m_s"], config["command"]["max_yaw_rad_s"])
            observation, _, done, success = env.step(normalized)
            trail.append(tuple(env.data.qpos[:2]))
            if done:
                running = False
                outcome = "도달 성공" if success else "미도달 · R로 다시 시작"
            show()
            if running:
                schedule_tick()

        tick_job = None

        def schedule_tick():
            nonlocal tick_job
            if tick_job is None:
                tick_job = root.after(max(1, round(env.dt * 1000)), run_tick)

        def run_tick():
            nonlocal tick_job
            tick_job = None
            tick()

        def toggle(_event):
            nonlocal running, outcome
            if not done:
                running = not running
                outcome = "주행 중" if running else "일시정지"
                show()
                if running:
                    schedule_tick()
            return "break"

        directions = {"Up": (1, 0), "Down": (-1, 0), "Left": (0, 1), "Right": (0, -1)}
        for key in directions:
            root.bind(f"<KeyPress-{key}>", move)
        root.bind("<KeyPress-r>", reset)
        root.bind("<KeyPress-R>", reset)
        if policy is not None:
            root.bind("<space>", toggle)
        reset()
        root.mainloop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
