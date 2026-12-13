import hashlib
from collections.abc import Callable
from functools import partial
from typing import Protocol

import numpy as np
import psutil
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes

from .checks import envelope
from .export import export
from .geometry import selection
from .lettering import extract, placement, stamp
from .repair import finish, undercuts


class ImageTo3D(Protocol):
    def __call__(
        self, photo: Image.Image, resolution: int, device: str, progress: Callable
    ) -> np.ndarray:
        """Return an XYZ density field; positive values are inside the object."""
        ...


def prepare(source, mask, white=False, photo=None):
    matte = Image.fromarray(mask.astype("u1") * 255)
    bounds = matte.getbbox()
    if not bounds or mask.sum() < 64:
        raise ValueError(
            "Объект слишком мал. Поправьте маску или выберите другое фото."
        )
    photo = (photo or Image.open(source / "photo.png").convert("RGB")).crop(bounds)
    side = round(max(photo.size) / 0.85)
    canvas = Image.new("RGB", (side, side), "white" if white else (128, 128, 128))
    canvas.paste(
        photo,
        ((side - photo.width) // 2, (side - photo.height) // 2),
        matte.crop(bounds),
    )
    return canvas.resize((512, 512), Image.Resampling.LANCZOS)


def surface(field):
    if not np.isfinite(field).all():
        raise ValueError("Некорректная плотность объекта.")
    # Keep the largest connected solid and fill enclosed voids before meshing.
    labels, count = ndimage.label(field > 0)
    if not count:
        raise ValueError("Не найден объект. Проверьте контур и ракурс.")
    inside = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    del labels
    if inside.sum() < 100:
        raise ValueError("Слишком мало точек для создания объёма.")
    inside = ndimage.binary_fill_holes(inside)
    field[(field > 0) & ~inside] = -1
    field[(field <= 0) & inside] = 1
    # A negative exterior closes objects touching the edge of the sampling box.
    volume = np.pad(field, 1, constant_values=-1)
    vertices, faces, _, _ = marching_cubes(volume, level=0, allow_degenerate=False)
    if len(faces) > 1_500_000:
        raise ValueError("Слишком сложная поверхность. Уменьшите разрешение 3D.")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def predict(
    source, mask, resolution, progress, engine: ImageTo3D, white=False, photo=None
):
    import torch

    from .inference import device

    target, name = device()
    progress(9, "Устройство: " + name)
    field = engine(prepare(source, mask, white, photo), resolution, target, progress)
    if target == "cuda":
        print(
            f"Peak allocated CUDA: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
            flush=True,
        )
    progress(70, "Извлечение замкнутой поверхности")
    return surface(field)


def raw_mesh(source, s, progress):
    mask = selection(source, s)
    photo, letters = extract(source, mask, s) if s["letterBox"] else (None, None)
    signature = hashlib.sha256(mask.tobytes()).hexdigest() + str(s["resolution"])
    if photo:
        signature += hashlib.sha256(photo.tobytes()).hexdigest()
    mini = s["engine"] == "mini"
    if mini:
        signature += f":{s['steps']}:{s['seed']}"
    cache = source / (s["engine"] + ".npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                progress(65, "Повторное использование 3D-сетки")
                return trimesh.Trimesh(
                    saved["vertices"], saved["faces"], process=False
                ), letters
    progress(5, "Подготовка " + s["engine"])
    # The working-set budget includes torch, transformers and the CUDA context.
    # Check it before importing those, not after they have claimed their share.
    available = psutil.virtual_memory().available / 1024**3
    if available < 3.5:
        raise ValueError(
            f"Нужно 3,5 ГиБ свободной ОЗУ, доступно {available:.1f} ГиБ. "
            "Закройте лишние приложения и повторите построение."
        )
    if mini:
        from .mini import reconstruct as generate

        reconstruct = partial(generate, steps=s["steps"], seed=s["seed"])
    else:
        from .triposr import reconstruct

    mesh = predict(source, mask, s["resolution"], progress, reconstruct, mini, photo)
    tmp = source / "object-new.npz"
    np.savez(tmp, signature=signature, vertices=mesh.vertices, faces=mesh.faces)
    tmp.replace(cache)
    return mesh, letters


def orient_object(mesh, s):
    if s["up"] == "auto":
        # Mini is Y-up, facing +Z; TripoSR is Z-up, facing +X.
        angles = (np.pi / 2, 0, 0) if s["engine"] == "mini" else (0, 0, -np.pi / 2)
        mesh.apply_transform(trimesh.transformations.euler_matrix(*angles))


def build_object(source, folder, s, progress):
    layout = None
    edited = (folder / "original.bin").exists()
    if edited:
        progress(40, "Проверка правок кисти")
        with (folder / "original.bin").open("rb") as f:
            n = int.from_bytes(f.read(4), "little")
            before = np.fromfile(f, "<f4", n * 3).reshape(-1, 3)
            faces = np.fromfile(f, "<u4").reshape(-1, 3)
        points = np.fromfile(folder / "upload", "<f4").reshape(-1, 3)
        if (
            points.shape != before.shape
            or not np.isfinite(points).all()
            or np.abs(points).max() > 5000
        ):
            raise ValueError("Некорректные координаты кисти.")
        body = trimesh.Trimesh(points, faces, process=False)
        body.apply_translation(-body.bounds[0])
    else:
        mesh, letters = raw_mesh(source, s, progress)
        orient_object(mesh, s)
        progress(74, "Очистка, подрезка и упрощение сетки")
        if letters:
            progress(78, "Перенос исходных контуров на корпус")
            budget = int(s["faceLimit"] * 0.80)
            body = finish(mesh, {**s, "faceLimit": budget, "stand": "none"})
            layout = placement(body, letters, folder)
            body = stamp(body, letters, s)
            if s["stand"] != "none":
                from .repair import add_stand

                body = add_stand(body, s)
            if len(body.faces) > s["faceLimit"]:
                raise ValueError("Увеличьте лимит граней для букв.")
        else:
            body = finish(mesh, s)
    progress(86, "Проверка видимости сверху")
    flags, percent = undercuts(body)
    warnings = envelope(body, s)
    if s["letterBox"]:
        warnings.append("Проверьте все буквы на поверхности и толщину штрихов в CAM.")
    if percent > 0:
        flags.astype("u1").tofile(folder / "narrow.bin")
        warnings.append(
            f"Сверху скрыто около {percent:.1f}% площади без учёта плоского дна. Красным отмечены поднутрения."
        )
    warnings.append(
        "Невидимые стороны достроены нейросетью. Проверка по оси Z не учитывает диаметр и держатель."
    )
    progress(94, "Контроль STL и самопересечений")
    expected = body.extents.copy()
    if s["stand"] == "none" and not edited and not s["letterBox"]:
        expected[expected.argmax()] = s["objectSize"]
    result = export(body, folder, expected, s["origin"], check_intersections=True)
    result.update(
        mode="object",
        warnings=warnings,
        narrow=bool(percent),
        hidden=percent,
        settings=s,
        edited=edited,
        layout=layout,
    )
    return result
