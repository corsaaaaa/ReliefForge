import numpy as np
import pytest
import trimesh

from backend.api import Settings
from backend.export import export
from backend.repair import finish, polish


def test_polish_smooths_noise_but_preserves_sharp_edges():
    cube = trimesh.creation.box()
    np.testing.assert_allclose(polish(cube, 8, 55).vertices, cube.vertices)
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.vertices[::9] *= 1.02
    result = polish(sphere, 5, 55)
    assert np.std(np.linalg.norm(result.vertices, axis=1)) < np.std(
        np.linalg.norm(sphere.vertices, axis=1)
    )
    assert result.is_volume and result.volume == pytest.approx(sphere.volume, rel=0.01)


@pytest.mark.parametrize("stand", ["round", "rect"])
def test_stand_preserves_hole_and_forms_one_solid(stand, tmp_path):
    mesh = trimesh.creation.torus(major_radius=10, minor_radius=2)
    settings = Settings(
        rotateX=90, polish=4, stand=stand, objectSize=60, standHeight=5, standMargin=2
    )
    model = finish(mesh, settings.model_dump())
    export(model, tmp_path, model.extents.copy(), check_intersections=True)
    restored = trimesh.load_mesh(tmp_path / "model.stl")
    assert (
        restored.is_volume and restored.body_count == 1 and restored.euler_number == 0
    )
    assert restored.bounds[0, 2] == pytest.approx(0)
    assert restored.extents[2] == pytest.approx(64.65, abs=0.05)
    assert restored.extents[0] >= 63.99
    if stand == "round":
        assert restored.extents[0] == pytest.approx(restored.extents[1])
    else:
        assert restored.extents[1] < 20


def test_export_rotation(tmp_path):
    model = finish(
        trimesh.creation.box(extents=[4, 2, 1]),
        Settings(rotateZ=90, objectSize=40).model_dump(),
    )
    export(model, tmp_path, [20, 40, 10], "corner")
    restored = trimesh.load_mesh(tmp_path / "model.stl")
    np.testing.assert_allclose(restored.bounds, [[0, 0, 0], [20, 40, 10]], atol=0.001)
