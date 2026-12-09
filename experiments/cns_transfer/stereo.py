"""Two real camera frames and overlapping receptor patches."""

import mujoco
import numpy as np

from vision import PhotoreceptorInput


def image_layout(side, width, height):
    """Spread each existing retinal row across the frame without changing receptor order."""
    rows = [np.flatnonzero(side["y"] == value) for value in np.unique(side["y"])]
    x, y = np.empty(len(side["x"])), np.empty(len(side["y"]))
    source = np.empty((height, width), dtype=int)
    # Rectangular coverage uses one image strip per hex row, and one cell per
    # distinct hex position. Neurons sharing a hex keep the same visual patch.
    image_rows = np.minimum(np.arange(height) * len(rows) // height, len(rows) - 1)
    for index, row in enumerate(rows):
        _, columns = np.unique(side["x"][row], return_inverse=True)
        count = int(columns.max()) + 1
        x[row] = (columns + 0.5) * width / count - 0.5
        y[row] = (index + 0.5) * height / len(rows) - 0.5
        representatives = np.empty(count, dtype=int)
        representatives[columns] = row
        source[image_rows == index] = representatives[np.arange(width) * count // width]
    return np.clip(np.rint(x).astype(int), 0, width - 1), np.clip(np.rint(y).astype(int), 0, height - 1), source


class StereoCamera:
    def __init__(self, model, data, layout, settings):
        self.model, self.data, self.layout = model, data, layout
        self.width, self.height = int(settings["width"]), int(settings["height"])
        radius = int(settings["patch_radius_px"])
        self.retention = float(settings["retention"])
        if min(self.width, self.height) < 2 or radius < 1 or not 0 <= self.retention < 1:
            raise ValueError("Invalid camera size, receptor patch radius or retention.")
        self.preview_maps = []
        self.patches = []
        for side in layout.sides:
            x, y, source = image_layout(side, self.width, self.height)
            self.preview_maps.append(source)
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

    def input_images(self):
        """Paint every cell with its actual pooled, temporally filtered receptor value."""
        images, offset = [], 0
        for side, indices in zip(self.layout.sides, self.preview_maps):
            size = len(side["indices"])
            images.append(self.last[offset:offset + size][indices])
            offset += size
        return images

    def close(self):
        self.renderer.close()


def load_layout(circuit):
    return PhotoreceptorInput(circuit)
