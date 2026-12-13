import numpy as np
from scipy import ndimage


def envelope(mesh, s):
    warnings = []
    missing = []
    for axis, extent in zip("XYZ", mesh.extents, strict=True):
        limit = s["limit" + axis]
        if limit is None:
            missing.append(axis)
        elif extent > limit + 1e-5:
            warnings.append(f"{axis}: {extent:.2f} мм больше хода {limit:g} мм.")
    if missing:
        warnings.append("Не заданы ходы: " + ", ".join(missing) + ".")
    return warnings


def report(mesh, z, active, s, folder=None):
    warnings = envelope(mesh, s)
    if s["mode"] == "rounded":
        warnings.append(
            "Обратная сторона недоступна сверху. Нужны дополнительные установки. Поднутрения не проверены."
        )
        return warnings
    if not s["maxDepth"]:
        warnings.append("Не задана допустимая глубина.")
    elif s["height"] > s["maxDepth"]:
        warnings.append(f"Перепад высот больше допуска {s['maxDepth']:g} мм.")
    dy, dx = s["y"] / (z.shape[0] - 1), s["x"] / (z.shape[1] - 1)
    radius = s["diameter"] / 2
    if max(dx, dy) > radius:
        warnings.append("Шаг слишком крупный для оценки мелких деталей.")
    else:
        # Can a circular cross-section fit into valleys on several horizontal slices?
        for level in (0.2, 0.4, 0.6, 0.8):
            valley = (z < level) & active
            fits = ndimage.distance_transform_edt(valley, sampling=(dy, dx)) >= radius
            narrow = (
                valley
                if not fits.any()
                else valley
                & (
                    ndimage.distance_transform_edt(~fits, sampling=(dy, dx))
                    > radius + max(dx, dy)
                )
            )
            if narrow.any():
                if folder is not None:
                    # Select only upper surface vertices; the flat bottom starts at Z=0.
                    flags = np.zeros(len(mesh.vertices), bool)
                    flags[mesh.vertices[:, 2] > 0] = narrow[active]
                    flags.astype("u1").tofile(folder / "narrow.bin")
                warnings.append(f"Возможны узкие впадины для Ø {2 * radius:g} мм.")
                break
    return warnings
