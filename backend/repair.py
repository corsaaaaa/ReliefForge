import manifold3d as m
import numpy as np
import trimesh
from scipy.sparse import csr_matrix


def manifold(mesh):
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    try:
        solid = m.Manifold(m.Mesh(vertices, faces))
    except RuntimeError as error:
        raise ValueError(
            "Незамкнутая геометрия. Измените разрешение или маску."
        ) from error
    if solid.is_empty() or solid.status() != m.Error.NoError:
        raise ValueError("Не удалось замкнуть поверхность. Измените разрешение 3D.")
    return solid


def largest(solid):
    parts = solid.decompose()
    if not parts:
        raise ValueError("Подрезка не оставила объёмного тела.")
    return max(parts, key=lambda part: part.volume())


def as_mesh(solid):
    data = solid.to_mesh()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)


def polish(mesh, passes, edge_angle):
    """Taubin smoothing with fixed vertices along sharp dihedral edges."""
    edges = mesh.face_adjacency_edges
    sharp = mesh.face_adjacency_angles >= np.deg2rad(edge_angle)
    n = len(mesh.vertices)
    a, b = edges.T
    rows, cols = np.r_[a, b], np.r_[b, a]
    degree = np.bincount(rows, minlength=n)
    averaging = csr_matrix((1.0 / degree[rows], (rows, cols)), shape=(n, n))
    fixed = np.zeros(n, dtype=bool)
    fixed[edges[sharp]] = True
    points = mesh.vertices.copy().view(np.ndarray)
    for _ in range(passes):
        for factor in (0.5, -0.53):
            delta = averaging @ points - points
            delta[fixed] = 0
            points += factor * delta
    return trimesh.Trimesh(points, mesh.faces, process=False)


def add_stand(body, s):
    """The size setting applies to the object alone; the stand adds mm."""
    height, margin = s["standHeight"], s["standMargin"]
    x, y, z = body.extents
    # A small overlap avoids joining two solids at a single point.
    overlap = min(0.35, height * 0.25, z * 0.05)
    body.apply_translation([-x / 2, -y / 2, height - overlap])
    if s["stand"] == "rect":
        base = m.Manifold.cube((x + 2 * margin, y + 2 * margin, height)).translate(
            (-x / 2 - margin, -y / 2 - margin, 0)
        )
    else:
        radius = np.linalg.norm(body.vertices[:, :2], axis=1).max() + margin
        base = m.Manifold.cylinder(height, radius / np.cos(np.pi / 128), quality=128)
    joined = (base + manifold(body)).remove_degenerates()
    if joined.is_empty() or len(joined.decompose()) != 1:
        raise ValueError("Не удалось присоединить подставку. Увеличьте подрезку низа.")
    return as_mesh(joined)


def finish(mesh, s):
    up = "Z" if s["up"] == "auto" else s["up"]
    axis = np.eye(3)["XYZ".index(up[-1])] * (-1 if up.startswith("-") else 1)
    mesh.apply_transform(trimesh.geometry.align_vectors(axis, [0, 0, 1]))
    angles = np.deg2rad([s["rotateX"], s["rotateY"], s["rotateZ"]])
    mesh.apply_transform(trimesh.transformations.euler_matrix(*angles, axes="sxyz"))
    mesh.apply_translation(-mesh.bounds[0])
    solid = largest(manifold(mesh).remove_degenerates())
    if s["polish"]:
        smoothed = polish(as_mesh(solid), s["polish"], s["edgeAngle"])
        solid = manifold(smoothed).remove_degenerates()
    if s["cut"]:
        bounds = solid.bounding_box()
        level = bounds[2] + (bounds[5] - bounds[2]) * s["cut"] / 100
        solid = largest(solid.trim_by_plane((0, 0, 1), level).remove_degenerates())
    body = as_mesh(solid)
    budget = s["faceLimit"] - {"none": 0, "rect": 32, "round": 540}[s["stand"]]
    if len(body.faces) > budget:
        simplified = body.simplify_quadric_decimation(face_count=budget)
        if not simplified.is_volume:
            raise ValueError("Упрощение нарушило сетку. Повысьте лимит треугольников.")
        body = as_mesh(largest(manifold(simplified).remove_degenerates()))
    if not body.is_volume or body.extents.min() < 1e-6:
        raise ValueError("Модель не образует корректный объём.")
    body.apply_scale(s["objectSize"] / body.extents.max())
    body.apply_translation(-body.bounds[0])
    if s["stand"] != "none":
        body = add_stand(body, s)
    if len(body.faces) > s["faceLimit"]:
        raise ValueError(
            "После объединения превышен лимит граней. Увеличьте его или подрежьте низ."
        )
    return body


def undercuts(body):
    # Sample each face centroid, including upward-facing surfaces below overhangs.
    solid = manifold(body)
    centers = body.triangles_center
    eps = body.extents.max() * 1e-5
    top = float(body.bounds[1, 2]) + 1
    active = centers[:, 2] > body.bounds[0, 2] + eps
    hidden = active & (body.face_normals[:, 2] < -1e-6)
    # Offset outwards so a vertical wall does not occlude itself at its upper edge.
    probes = centers + body.face_normals * eps
    for index in np.flatnonzero(active & ~hidden):
        x, y, z = probes[index]
        hidden[index] = bool(solid.ray_cast((x, y, top), (x, y, z + eps)))
    flags = np.zeros(len(body.vertices), bool)
    flags[body.faces[hidden]] = True
    return flags, 100 * float(
        body.area_faces[hidden].sum() / body.area_faces[active].sum()
    )


def check_intersections(mesh):
    import pymeshlab

    scene = pymeshlab.MeshSet()
    scene.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.array(mesh.vertices),
            face_matrix=np.array(mesh.faces, dtype=np.int32),
        )
    )
    scene.compute_selection_by_self_intersections_per_face()
    if scene.current_mesh().selected_face_number():
        raise ValueError(
            "STL содержит самопересечения. Увеличьте лимит граней или измените разрешение."
        )
