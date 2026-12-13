import manifold3d as m
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours

from .export import write_preview
from .repair import as_mesh, manifold


def placement(body, data, folder):
    """Match stamp's X/Z projection before adding lettering or a stand."""
    ink, x, y, (left, top, right, bottom) = data
    mask = Image.fromarray(ink.astype("uint8") * 255)
    a, b, c, d = mask.getbbox()
    label = Image.new("RGBA", (c - a, d - b), "#17221c")
    label.putalpha(mask.crop((a, b, c, d)))
    label.save(folder / "letters.png")
    write_preview(body, folder / "blank.bin")
    return {
        "size": body.extents.tolist(),
        "left": (x + a - left) / (right - left),
        "top": (y + b - top) / (bottom - top),
        "width": (c - a) / (right - left),
        "height": (d - b) / (bottom - top),
    }


def extract(source, mask, s):
    photo = Image.open(source / "photo.png").convert("RGB")
    x, y, r, b = np.rint(np.array(s["letterBox"]) * (*photo.size, *photo.size)).astype(
        int
    )
    if not (0 <= x < r - 4 <= photo.width - 4 and 0 <= y < b - 4 <= photo.height - 4):
        raise ValueError("Выделите рамкой обе строки внутри корпуса.")
    patch = photo.crop((x, y, r, b))
    gray = np.asarray(patch.convert("L"), dtype=float)
    threshold = s["letterThreshold"] * 255
    ink = gray > threshold if s["lightText"] else gray < threshold
    if ink.mean() > 0.7 or ink.sum() < 10:
        raise ValueError("Проверьте цвет букв и порог выделения.")
    background = np.median(np.asarray(patch)[~ink], axis=0)
    photo.paste(tuple(background.astype(int)), (x, y, r, b))
    mask[y:b, x:r] = True
    bounds = Image.fromarray(mask).getbbox()
    labels, count = ndimage.label(ink)
    if count > 1000:
        raise ValueError(
            "Слишком много шума. Выделите только текст на однотонном фоне."
        )
    ink &= np.bincount(labels.ravel())[labels] >= 5
    if not ink.any():
        raise ValueError("После очистки не осталось букв. Измените порог.")
    return photo, (ink, x, y, bounds)


def stamp(body, data, s):
    ink, x, y, (left, top, right, bottom) = data
    width, depth, height = body.extents
    contours = []
    # Even-odd fill preserves counters in Р, О and 9, independent of winding.
    smooth = ndimage.gaussian_filter(np.pad(ink.astype(float), 1), 0.75)
    for ring in find_contours(smooth, 0.5):
        row, col = approximate_polygon(ring, 0.52).T
        u = ((col + x - 0.5 - left) / (right - left) + s["letterX"] / 100) * width
        v = ((bottom - y - row + 0.5) / (bottom - top) + s["letterZ"] / 100) * height
        contours.append(np.column_stack((u, v)))
    profile = m.CrossSection.even_odd(contours)
    if profile.is_empty():
        raise ValueError("Не удалось построить контуры букв.")
    # The difference of two translated bodies follows the curved front, not a plane.
    solid = manifold(body)
    h = s["letterHeight"]
    anchor = s.get("letterAnchor")
    if anchor:
        normal = np.asarray(anchor["normal"], float)
        normal /= np.linalg.norm(normal)
        origin = np.asarray(anchor["point"]) * body.extents
        up = [0, 0, 1] if abs(normal[2]) < 0.98 else [0, 1, 0]
        right_axis = np.cross(up, normal)
        right_axis /= np.linalg.norm(right_axis)
        basis = np.column_stack((right_axis, np.cross(normal, right_axis), normal))
        a, b, c, d = Image.fromarray(ink).getbbox()
        cx = ((x + (a + c) / 2 - left) / (right - left) + s["letterX"] / 100) * width
        cy = ((bottom - y - (b + d) / 2) / (bottom - top) + s["letterZ"] / 100) * height
        profile = profile.translate((-cx, -cy)).scale((anchor["scale"],) * 2)
        depth = np.ptp(body.vertices @ normal)
        # Bound the stamp around the clicked patch rather than crossing the whole part.
        reach = min(depth * 0.5, max(h * 2, max(profile.bounds()[2:]) * 0.7))
        transform = np.column_stack((basis, origin - normal * reach))
        prism = profile.extrude(2 * reach + h).transform(transform)
    else:
        normal = np.array([0.0, -1.0, 0.0])
        prism = (
            profile.extrude(depth + h * 2)
            .rotate((90, 0, 0))
            .translate((0, depth / 2, 0))
        )
    if h >= depth / 4:
        raise ValueError("Уменьшите высоту букв относительно толщины объекта.")
    if s["engrave"]:
        shell = solid - solid.translate(tuple(-normal * h))
        result = solid - (shell ^ prism)
    else:
        result = solid + (solid.translate(tuple(normal * h)) ^ prism)
    # Intersections near existing vertices can leave slivers that fold in float32 STL.
    result = result.remove_degenerates().simplify(min(0.002, h * 0.01))
    if (
        result.is_empty()
        or len(result.decompose()) != 1
        or abs(result.volume() - solid.volume()) < 1e-6
    ):
        raise ValueError("Текст не попал на корпус. Измените ориентацию или смещение.")
    mesh = as_mesh(result)
    mesh.apply_translation(-mesh.bounds[0])
    return mesh
