import math

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage


def grid(s):
    nx, ny = (max(2, math.ceil(s[k] / s["step"])) for k in ("x", "y"))
    if 2 * nx * ny + 6 * (nx + ny) > 1_050_000:
        raise ValueError("Более 1,05 млн треугольников. Увеличьте шаг сетки.")
    return nx, ny


def selection(folder, s):
    image = Image.open(folder / "mask.png").convert("L")
    draw = ImageDraw.Draw(image)
    for stroke in s["strokes"]:
        r = max(1, round(stroke["radius"] * min(image.size)))
        points = [
            (round(x * (image.width - 1)), round(y * (image.height - 1)))
            for x, y in stroke["points"]
        ]
        color = 255 if stroke["add"] else 0
        draw.line(points, fill=color, width=2 * r, joint="curve")
        for x, y in (points[0], points[-1]):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    mask = np.asarray(image) >= 255 * s["threshold"]
    if not s["remove"]:
        mask[:] = True
    labels, count = ndimage.label(mask)
    if not count:
        raise ValueError("Объект не найден. Уменьшите порог или поправьте маску.")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if s["shape"] == "contour" or s["mode"] == "rounded":
        return labels == sizes.argmax()
    return mask & (sizes[labels] >= max(4, sizes.max() * 0.001))


def footprint(mask, nx, ny, shape):
    if shape == "rectangle":
        return np.ones((ny, nx), bool)
    if shape == "oval":
        y, x = np.ogrid[:ny, :nx]
        return ((x + 0.5) * 2 / nx - 1) ** 2 + ((y + 0.5) * 2 / ny - 1) ** 2 <= 1
    cells = (
        np.array(
            Image.fromarray(mask.astype("uint8") * 255).resize(
                (nx, ny), Image.Resampling.BILINEAR
            )
        )
        >= 128
    )
    labels, count = ndimage.label(cells)
    if not count:
        raise ValueError("Контур потерян. Уменьшите шаг сетки.")
    cells = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    # Diagonal-only contacts would create shared vertical edges with four faces.
    for _ in range(8):
        a, b, c, d = cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]
        pinch = (a == d) & (b == c) & (a != b)
        if not pinch.any():
            break
        a[pinch] = True
        b[pinch] = True
    else:
        raise ValueError("Сложный контур. Скорректируйте маску.")
    return cells


def heights(folder, s):
    nx, ny = grid(s)
    depth = np.load(folder / "depth.npy")
    mask = selection(folder, s)
    shape = "contour" if s["mode"] == "rounded" else s["shape"]
    light = np.asarray(Image.open(folder / "photo.png").convert("L"), dtype="f4") / 255
    if shape == "contour" and mask.any():
        crop = ndimage.find_objects(mask.astype("u1"))[0]
        mask, depth, light = mask[crop], depth[crop], light[crop]
    if s["signal"] == "light":
        depth = light
    if not mask.any():
        raise ValueError(
            "Объект не найден. Уменьшите порог или отключите удаление фона."
        )
    lo, hi = np.percentile(depth[mask], [2, 98])
    if not np.isfinite([lo, hi]).all() or hi - lo < 1e-6:
        raise ValueError(
            "Не удалось определить перепад глубины. Попробуйте другое фото."
        )
    z = np.clip((depth - lo) / (hi - lo), 0, 1).astype("f4")
    if s["signal"] == "combined":
        z += s["detail"] * (light - ndimage.gaussian_filter(light, 3))
    z = np.clip((z - 0.5) * s["contrast"] + 0.5, 0, 1) ** s["gamma"]
    z[~mask] = 0
    z = np.asarray(
        Image.fromarray(z).resize((nx + 1, ny + 1), Image.Resampling.BILINEAR)
    )
    if s["smooth"] and s["radius"]:
        sigma = np.array([ny / s["y"], nx / s["x"]]) * s["radius"]
        if sigma.max() > 100:
            raise ValueError("Уменьшите радиус сглаживания.")
        z = z * (1 - s["smooth"]) + ndimage.gaussian_filter(z, sigma) * s["smooth"]
    cells = footprint(mask, nx, ny, shape)[::-1]
    active = ndimage.maximum_filter(np.pad(cells, ((0, 1), (0, 1))), size=2)
    z = z[::-1].copy()
    vals = z[active]
    if not vals.size or np.ptp(vals) < 1e-6:
        raise ValueError("Нет перепада высот. Проверьте контраст, шаг и маску.")
    z = (z - vals.min()) / np.ptp(vals)
    if s["invert"]:
        z = 1 - z
    z[~active] = 0
    return z, cells, active


def shell(z, cells, s):
    """Join arbitrary upper and lower vertex layers along every exposed cell edge."""
    ny, nx = cells.shape
    padded = np.pad(cells, 1)
    sides = [
        cells & ~other
        for other in (
            padded[:-2, 1:-1],
            padded[1:-1, 2:],
            padded[2:, 1:-1],
            padded[1:-1, :-2],
        )
    ]
    if 4 * cells.sum() + 2 * sum(side.sum() for side in sides) > 1_050_000:
        raise ValueError("Для этой формы увеличьте шаг сетки (две поверхности).")
    idx = np.arange(z.size).reshape(z.shape)
    corners = [idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]]
    a, b, c, d = [v[cells] for v in corners]
    top = np.vstack((np.c_[a, b, c], np.c_[a, c, d]))
    rim = np.vstack(
        [
            np.c_[corners[i][side], corners[(i + 1) % 4][side]]
            for i, side in enumerate(sides)
        ]
    )
    used = np.unique(top)
    remap = np.zeros(z.size, dtype=int)
    n = len(used)
    remap[used] = np.arange(n)
    u, v = remap[rim].T
    top = remap[top]
    faces = np.vstack(
        (top, top[:, ::-1] + n, np.c_[u, u + n, v + n], np.c_[u, v + n, v])
    )
    yy, xx = np.unravel_index(used, z.shape)
    xy = np.column_stack(
        ((xx - xx.min()) * s["x"] / np.ptp(xx), (yy - yy.min()) * s["y"] / np.ptp(yy))
    )
    front = z.ravel()[used]
    if s["mode"] == "rounded":
        interior = np.zeros(z.size, bool)
        interior[used] = True
        interior[rim] = False
        distance = ndimage.distance_transform_edt(
            interior.reshape(z.shape), sampling=(s["y"] / ny, s["x"] / nx)
        ).ravel()[used]
        if not distance.max():
            raise ValueError("Для объёма нужен более мелкий шаг.")
        t = distance / distance.max()
        dome = np.sqrt(t * (2 - t))
        front = dome * (0.45 + 0.55 * front)
        front = front / front.max() * s["height"] + s["base"]
        back = (1 - dome) * s["base"] * 0.92
        # Leave a finite seam instead of coincident triangles at the silhouette.
    else:
        front = front * s["height"] + s["base"]
        back = np.zeros(n)
    return trimesh.Trimesh(
        np.vstack((np.c_[xy, front], np.c_[xy, back])), faces, process=False
    )


def build(folder, s):
    z, cells, active = heights(folder, s)
    if s["mode"] == "relief" and s["shape"] == "rectangle":
        mesh = solid(z * s["height"] + s["base"], s["x"], s["y"])
    else:
        mesh = shell(z, cells, s)
    return mesh, z, active


def solid(z, x, y):
    rows, cols = z.shape
    xx, yy = np.meshgrid(
        np.linspace(-x / 2, x / 2, cols), np.linspace(-y / 2, y / 2, rows)
    )
    top = np.column_stack((xx.ravel(), yy.ravel(), z.ravel()))
    idx = np.arange(z.size).reshape(z.shape)
    a = idx[:-1, :-1].ravel()
    triangles = np.vstack(
        (np.c_[a, a + 1, a + cols + 1], np.c_[a, a + cols + 1, a + cols])
    )
    # CCW rim viewed from +Z. Reuse every edge on walls and bottom.
    rim = np.r_[idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]]
    bottom = top[rim].copy()
    bottom[:, 2] = 0
    b = np.arange(len(rim)) + z.size
    r2, b2 = np.roll(rim, -1), np.roll(b, -1)
    center = len(top) + len(b)
    faces = np.vstack(
        (
            triangles,
            np.c_[rim, b, b2],
            np.c_[rim, b2, r2],
            np.c_[b2, b, np.full_like(b, center)],
        )
    )
    return trimesh.Trimesh(np.vstack((top, bottom, [0, 0, 0])), faces, process=False)
