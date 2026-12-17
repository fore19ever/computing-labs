"""Orthographic triangle rasterizer. Smaller depth wins."""
import numpy as np


def triangle(color, depth, vertices, rgb):
    a, b, c = np.asarray(vertices, dtype=float)
    h, w = depth.shape
    x0, y0 = np.maximum(0, np.floor(np.min(vertices, axis=0)[:2]).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(np.max(vertices, axis=0)[:2]).astype(int))
    if x1 <= x0 or y1 <= y0:
        return
    basis = np.stack(((b-a)[:2], (c-a)[:2]), axis=1)
    if abs(np.linalg.det(basis)) < 1e-10:
        return
    y, x = np.mgrid[y0:y1, x0:x1]
    offsets = np.stack((x+.5-a[0], y+.5-a[1]), axis=-1)
    uv = offsets @ np.linalg.inv(basis).T
    weights = np.dstack((1 - uv.sum(axis=2), uv))
    z = weights @ [a[2], b[2], c[2]]
    region = np.s_[y0:y1, x0:x1]
    visible = (weights >= 0).all(axis=2) & (z < depth[region])
    depth[region][visible] = z[visible]
    color[region][visible] = (weights[visible] @ rgb).clip(0, 255).round()


if __name__ == "__main__":
    image = np.full((240, 320, 3), 24, dtype=np.uint8)
    zbuf = np.full((240, 320), np.inf)
    palette = [[248, 95, 81], [46, 183, 207], [255, 205, 72]]
    triangle(image, zbuf, [(25, 180, 1), (160, 15, 2), (300, 180, 4)], palette)
    triangle(image, zbuf, [(30, 60, 3), (290, 60, 1), (160, 225, 2)], palette[::-1])
    with open("depth.ppm", "wb") as out:
        out.write(b"P6\n320 240\n255\n" + image.tobytes())
