import io
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import app
from backend.export import export
from backend.geometry import solid


@pytest.mark.parametrize("shape", ["sphere", "step"])
def test_binary_roundtrip(shape, tmp_path):
    x, y = np.meshgrid(np.linspace(-10, 10, 101), np.linspace(-10, 10, 101))
    if shape == "sphere":
        z = np.sqrt(np.maximum(0, 100 - x * x - y * y))
        expected = 2 * np.pi * 1000 / 3
    else:
        z = np.where(x >= 0, 10, 0)
        expected = 2020
    mesh = solid(z + 2, 20, 20)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(expected + 800, rel=0.002)
    export(mesh, tmp_path, [20, 20, 12])
    data = (tmp_path / "model.stl").read_bytes()
    assert len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]
    restored = trimesh.load_mesh(io.BytesIO(data), file_type="stl")
    assert restored.is_volume and restored.is_watertight
    np.testing.assert_allclose(
        restored.bounds, [[-10, -10, 0], [10, 10, 12]], atol=0.001
    )


def wait(client, key):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        state = client.get(f"/api/jobs/{key}").json()
        if state["state"] != "running":
            assert state["state"] == "done", state
            return state
        time.sleep(0.15)
    pytest.fail("Worker timeout")


def test_photo_to_stl():
    with TestClient(app) as client:
        photo = Path(__file__).with_name("astronaut.png").read_bytes()
        start = time.monotonic()
        key = client.post("/api/analyze", content=photo).json()["id"]
        meta = wait(client, key)
        for name in ["mask", "depth"]:
            raw = client.get(f"/api/files/{key}/{name}.png").content
            low, high = Image.open(io.BytesIO(raw)).getextrema()
            assert high - low > 100
        for x in [100.37, 78.2]:
            build = client.post(
                f"/api/relief/{key}", json={"x": x, "y": 80.8, "step": 0.25}
            ).json()["id"]
            report = wait(client, build)
            print(
                meta["device"],
                report["faces"],
                "triangles",
                round(time.monotonic() - start, 2),
                "s",
            )
            data = client.get(f"/api/files/{build}/model.stl").content
            mesh = trimesh.load_mesh(io.BytesIO(data), file_type="stl")
            assert mesh.is_watertight and mesh.is_volume
            np.testing.assert_allclose(mesh.extents, [x, 80.8, 9], atol=0.1)
            assert len(mesh.faces) == report["faces"]
            png = client.get(f"/api/files/{build}/height.png")
            height = Image.open(io.BytesIO(png.content))
            assert height.getextrema() == (0, 65535)
            assert height.size == (int(np.ceil(x / 0.25)) + 1, 325)
            start = time.monotonic()


def test_upload_and_cancel():
    with TestClient(app) as client:
        assert client.post("/api/analyze", content=b"").status_code == 400
        assert (
            client.post("/api/analyze", content=b"x" * (20 * 1024**2 + 1)).status_code
            == 413
        )
        key = client.post("/api/analyze", content=b"not a photo").json()["id"]
        assert client.delete(f"/api/jobs/{key}").json()["state"] == "cancelled"
