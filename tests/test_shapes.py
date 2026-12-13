import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from backend.api import Settings
from backend.checks import report
from backend.export import export
from backend.geometry import build
from backend.stream import text_mesh


@pytest.fixture
def photo(tmp_path):
    y, x = np.mgrid[-40:41, -40:41]
    r = np.hypot(x, y)
    Image.fromarray(((r < 37) & (r > 9)).astype("u1") * 255).save(tmp_path / "mask.png")
    np.save(tmp_path / "depth.npy", x + y * 0.5)
    Image.fromarray((x + 55).astype("u1")).save(tmp_path / "photo.png")
    return tmp_path


@pytest.mark.parametrize(
    ("shape", "mode"),
    [("oval", "relief"), ("contour", "relief"), ("contour", "rounded")],
)
def test_shapes(photo, shape, mode):
    settings = Settings(
        shape=shape,
        mode=mode,
        x=36.2,
        y=25.6,
        step=0.6,
        height=7,
        base=4,
        limitX=30,
        maxDepth=3,
    ).model_dump()
    mesh, z, active = build(photo, settings)
    assert mesh.is_volume and mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.euler_number == (2 if shape == "oval" else 0)
    bottom = mesh.vertices[len(mesh.vertices) // 2 :, 2]
    assert (np.ptp(bottom) > 1) == (mode == "rounded")
    assert any("X:" in text for text in report(mesh, z, active, settings))
    export(mesh, photo, [36.2, 25.6, 11], "corner")
    for fmt in ("ascii.stl", "model.obj"):
        data = b"".join(text_mesh(photo, fmt))
        result = trimesh.load_mesh(io.BytesIO(data), file_type=fmt.split(".")[1])
        np.testing.assert_allclose(
            result.bounds, [[0, 0, 0], [36.2, 25.6, 11]], atol=0.001
        )
        assert result.is_volume and result.volume == pytest.approx(
            mesh.volume, rel=0.0001
        )


def test_inversion_and_mask(photo):
    s = Settings(signal="light", smooth=0).model_dump()
    _, positive, _ = build(photo, s)
    _, negative, _ = build(photo, {**s, "invert": True})
    np.testing.assert_allclose(positive + negative, 1)
    _, painted, _ = build(
        photo, {**s, "strokes": [{"add": True, "radius": 0.14, "points": [(0.5, 0.5)]}]}
    )
    assert painted[200, 200] > positive[200, 200]
