import numpy as np
import pytest
import trimesh
from PIL import Image

from backend.api import Settings
from backend.export import export
from backend.lettering import extract, stamp
from backend.objects import orient_object
from backend.repair import manifold


@pytest.mark.parametrize(
    "engine,top,front",
    [("mini", [0, 1, 0], [0, 0, 1]), ("triposr", [0, 0, 1], [1, 0, 0])],
)
def test_auto_orientation(engine, top, front):
    mesh = trimesh.Trimesh(
        vertices=[top, front, [0, 0, 0]], faces=[[0, 1, 2]], process=False
    )
    orient_object(mesh, Settings(engine=engine).model_dump())
    np.testing.assert_allclose(mesh.vertices[:2], [[0, 0, 1], [0, -1, 0]], atol=1e-8)
    raw = mesh.vertices.copy()
    orient_object(mesh, Settings(engine=engine, up="Z").model_dump())
    np.testing.assert_allclose(mesh.vertices, raw)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("engrave", [False, True])
def test_stamp_on_selected_side_only(tmp_path, axis, engrave):
    body = trimesh.creation.box(extents=[40] * 3)
    body.apply_translation([20] * 3)
    normal = np.eye(3)[axis]
    options = Settings(
        engrave=engrave,
        letterHeight=1,
        letterAnchor={
            "normal": normal.tolist(),
            "point": (0.5 + 0.5 * normal).tolist(),
            "scale": 0.75,
        },
    ).model_dump()
    ink = np.zeros((20, 20), bool)
    ink[5:15, 5:15] = True
    mesh = stamp(body, (ink, 0, 0, (0, 0, 20, 20)), options)
    export(mesh, tmp_path, mesh.extents.copy(), "corner", check_intersections=True)
    result = manifold(trimesh.load_mesh(tmp_path / "model.stl"))
    center = np.array([20.2, 20.3, 20.4])
    hits = result.ray_cast(center - normal * 30, center + normal * 30)
    assert [h.position[axis] for h in hits] == pytest.approx(
        [0, 39 if engrave else 41], abs=0.001
    )


@pytest.mark.parametrize("engrave", [True, False])
def test_curved_letter_counter_and_back(tmp_path, engrave):
    photo = np.full((100, 100), 50, dtype=np.uint8)
    photo[35:65, 35:65] = 255
    photo[44:56, 44:56] = 50
    Image.fromarray(photo).save(tmp_path / "photo.png")
    options = Settings(
        letterBox=(0.30, 0.30, 0.70, 0.70), engrave=engrave, letterHeight=1
    ).model_dump()
    cleaned, data = extract(tmp_path, np.ones_like(photo, dtype=bool), options)
    assert cleaned.getpixel((40, 40)) == (50, 50, 50)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=50)
    sphere.apply_translation([50, 50, 50])
    mesh = stamp(sphere, data, options)
    export(mesh, tmp_path, mesh.extents.copy(), "corner", check_intersections=True)
    result = manifold(trimesh.load_mesh(tmp_path / "model.stl"))

    def hits(solid, x):
        return np.array(
            [hit.position[1] for hit in solid.ray_cast((x, -10, 51), (x, 110, 51))]
        )

    # Align using the unchanged back because export translates to the bounding box.
    for x, delta in [(50, 0), (40, 1 if engrave else -1)]:
        shift = hits(result, x) - hits(manifold(sphere), x)
        assert shift[0] - shift[1] == pytest.approx(delta, abs=0.001)
