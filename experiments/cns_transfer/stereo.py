"""Two real camera frames and overlapping receptor patches."""

import mujoco
import numpy as np

from vision import PhotoreceptorInput


class StereoCamera:
    def __init__(self, model, data, layout, settings):
        self.model, self.data, self.layout = model, data, layout
        self.width, self.height = int(settings["width"]), int(settings["height"])
        radius = int(settings["patch_radius_px"])
        self.retention = float(settings["retention"])
        if min(self.width, self.height) < 2 or radius < 1 or not 0 <= self.retention < 1:
            raise ValueError("Invalid camera size, receptor patch radius or retention.")
        self.centers = []
        self.patches = []
        for side in layout.sides:
            x = np.rint(side["x"] * (self.width - 1)).astype(int)
            y = np.rint(side["y"] * (self.height - 1)).astype(int)
            self.centers.append((x, y))
            x0, x1 = np.maximum(x - radius, 0), np.minimum(x + radius + 1, self.width)
            y0, y1 = np.maximum(y - radius, 0), np.minimum(y + radius + 1, self.height)
            self.patches.append((x0, x1, y0, y1, (x1 - x0) * (y1 - y0)))
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.frames = []
        self.last = None

    def sample(self):
        self.frames = []
        outputs = []
        for camera, patch in zip(("left_eye", "right_eye"), self.patches):
            self.renderer.update_scene(self.data, camera=camera)
            frame = self.renderer.render().copy()
            self.frames.append(frame)
            gray = frame.mean(axis=2, dtype=np.float32) / 255.0
            integral = np.pad(gray.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            x0, x1, y0, y1, area = patch
            outputs.append((integral[y1, x1] - integral[y1, x0]
                            - integral[y0, x1] + integral[y0, x0]) / area)
        current = np.clip(np.concatenate(outputs), 0.0, 1.0).astype(np.float32)
        if self.last is not None:
            current = self.retention * self.last + (1.0 - self.retention) * current
        self.last = current
        return current

    def close(self):
        self.renderer.close()


def load_layout(circuit):
    return PhotoreceptorInput(circuit)
