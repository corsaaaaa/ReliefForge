import struct

import numpy as np
import trimesh


def export(mesh, folder, expected, origin="center", check_intersections=False):
    # Keep the full 3D surface. No projection onto a height field at export.
    mesh.apply_translation(-mesh.bounds[0])
    if origin == "center":
        mesh.apply_translation([-mesh.extents[0] / 2, -mesh.extents[1] / 2, 0])
    path = folder / "model.stl"
    mesh.export(path, file_type="stl")
    # Check the actual float32 STL, welding its duplicated vertices.
    check = trimesh.load_mesh(path)
    if not (
        check.is_volume
        and check.is_winding_consistent
        and check.is_watertight
        and check.nondegenerate_faces().all()
        and len(check.faces) == len(mesh.faces)
        and np.allclose(check.extents, expected, atol=0.099, rtol=0)
    ):
        raise ValueError("STL не прошёл проверку замкнутости, нормалей или размеров.")
    if check_intersections:
        from .repair import check_intersections as validate

        validate(check)
    write_preview(mesh, folder / "preview.bin")
    return {
        "size": check.extents.tolist(),
        "volume": float(check.volume),
        "faces": len(check.faces),
        "closed": True,
        "origin": origin,
    }


def write_preview(mesh, path):
    with path.open("wb") as stream:
        stream.write(struct.pack("<I", len(mesh.vertices)))
        mesh.vertices.astype("<f4").tofile(stream)
        mesh.faces.astype("<u4").tofile(stream)
