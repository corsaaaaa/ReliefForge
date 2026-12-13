import io
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from backend.api import Settings, app
from backend.objects import surface
from backend.repair import check_intersections, finish, undercuts


def test_closed_volume_and_overhang():
    x, y, z = np.mgrid[-20:21, -20:21, -20:21]
    field = (15.5 - np.sqrt(x * x + y * y + z * z)).astype("f4")
    field[0, 0, 0] = 1
    field[20, 20, 20] = -1
    mesh = surface(field)
    assert mesh.is_volume and mesh.body_count == 1
    shape = finish(
        mesh, Settings(objectSize=75, faceLimit=3500, cut=15, up="-Y").model_dump()
    )
    assert shape.is_volume and len(shape.faces) <= 3500
    assert shape.extents.max() == pytest.approx(75)
    assert shape.bounds[0, 2] == pytest.approx(0)
    flags, fraction = undercuts(shape)
    assert flags.any() and 10 < fraction < 55
    assert not undercuts(trimesh.creation.box())[0].any()


def test_intersecting_closed_shells():
    box = trimesh.creation.box()
    pair = trimesh.util.concatenate(
        [box, box.copy().apply_translation([0.25, 0.35, 0.45])]
    )
    assert pair.is_watertight
    with pytest.raises(ValueError, match="самопересечения"):
        check_intersections(pair)


def test_teapot_reconstruction():
    with TestClient(app) as client:

        def run(path, **kwargs):
            response = client.post(path, **kwargs)
            response.raise_for_status()
            key = response.json()["id"]
            deadline = time.monotonic() + 360
            while time.monotonic() < deadline:
                state = client.get(f"/api/jobs/{key}").json()
                if state["state"] != "running":
                    assert state["state"] == "done", state
                    print(path, state, flush=True)
                    return key, state
                time.sleep(0.2)
            pytest.fail("worker timeout")

        photo = Path(__file__).with_name("teapot.png").read_bytes()
        source, _ = run("/api/analyze", content=photo)
        for size, cut in [(110, 0), (65, 4)]:
            job, meta = run(
                f"/api/reconstruct/{source}",
                json={
                    "mode": "object",
                    "objectSize": size,
                    "faceLimit": 40000,
                    "resolution": 128,
                    "cut": cut,
                },
            )
            raw = client.get(f"/api/files/{job}/model.stl")
            model = trimesh.load_mesh(io.BytesIO(raw.content), file_type="stl")
            assert model.is_volume and model.is_watertight
            assert 0 < len(model.faces) <= 40000
            assert model.extents.max() == pytest.approx(size, abs=0.1)
            assert model.extents.min() > size * 0.15
            assert meta["hidden"] > 0 and meta["narrow"]
            assert client.get(f"/api/files/{job}/height.png").status_code == 404
