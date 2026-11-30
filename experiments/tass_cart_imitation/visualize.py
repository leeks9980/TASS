"""Saved comparison plots and interactive episode replay."""

import numpy as np


def draw_path(axis, track):
    axis.plot(track[:, 0], track[:, 1], label="Cart")
    axis.plot(track[:, 2], track[:, 3], label="Target")
    collision = track[:, 4] > 0
    axis.scatter(track[collision, 0], track[collision, 1], color="red", s=12, label="Wall contact")
    axis.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    axis.legend(loc="best", fontsize="small")


def plot_results(output, name, rows, *, benchmark):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if benchmark:
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for condition in dict.fromkeys(row["condition"] for row in rows):
            series = [row for row in rows if row["condition"] == condition]
            for axis, key, label in zip(axes, ("steps_per_second", "peak_ram_gib"),
                                         ("Simulation steps/s", "Peak RAM (GiB)")):
                axis.plot([row["workers"] for row in series], [row[key] for row in series],
                          marker="o", label=condition)
                axis.set(xlabel="Parallel episodes", ylabel=label)
                axis.legend()
    else:
        figure, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
        labels = [row["condition"] for row in rows]
        for axis, key, label in zip(axes[0], ("tracking_rate", "mean_distance_error_m", "collisions"),
                                     ("Tracking fraction", "Mean distance error (m)", "Wall contacts")):
            axis.bar(labels, [row[key] for row in rows])
            axis.set_title(label)
        for index, axis in enumerate(axes[1]):
            if index >= len(labels):
                axis.axis("off")
                continue
            axis.set_title(f"{labels[index]} · evaluation episode 0")
            path = output / "evaluation" / labels[index] / "00000.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    draw_path(axis, data["track"])
    figure.savefig(output / f"{name}.png", dpi=130)
    plt.close(figure)


def replay(path):
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation

    with np.load(path, allow_pickle=False) as data:
        frames, track, actions, dt = (data[key] for key in ("frames", "track", "actions", "dt"))
    dt = float(dt)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    camera, trajectory = axes
    image = camera.imshow(frames[0])
    camera.axis("off")
    draw_path(trajectory, track)
    cart, = trajectory.plot([], [], "bo")
    target, = trajectory.plot([], [], "o", color="tab:orange")

    def update(index):
        image.set_data(frames[index])
        x, y, tx, ty, contact, visible, _ = track[index]
        left, right = actions[index]
        cart.set_data([x], [y])
        target.set_data([tx], [ty])
        camera.set_title(f"{index*dt:.2f} s   L {left:+.2f}   R {right:+.2f}\n"
                         f"Target in frame: {bool(visible)}   Wall contact: {bool(contact)}")

    animation = FuncAnimation(figure, update, frames=len(frames), interval=dt*1000,
                              cache_frame_data=False)
    plt.show()
    return animation
