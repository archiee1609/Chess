"""Procedural 3D Staunton chess piece geometries, board, frame, and graveyard trays."""

from __future__ import annotations

from dataclasses import dataclass
import math
import chess
import numpy as np

from chess3d.graphics.math3d import BOARD_HALF_EXTENT

# Logical piece heights used both for geometry proportions and 3D raycast cylinder picking.
PIECE_HEIGHTS: dict[chess.PieceType, float] = {
    chess.PAWN: 0.94,
    chess.KNIGHT: 1.28,
    chess.BISHOP: 1.28,
    chess.ROOK: 1.08,
    chess.QUEEN: 1.46,
    chess.KING: 1.64,
}


@dataclass(slots=True)
class MeshData:
    """Interleaved vertex attributes `[px, py, pz, nx, ny, nz, u, v]` and triangle indices."""

    vertices: np.ndarray  # float32, shape (N, 8)
    indices: np.ndarray   # uint32, shape (M,)


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    zero_mask = (norms < 1e-8).ravel()
    safe_norms = np.where(norms < 1e-8, 1.0, norms)
    out = (arr / safe_norms).astype(np.float32)
    if np.any(zero_mask):
        out[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return out


def _merge_meshes(parts: list[MeshData]) -> MeshData:
    """Combine multiple `MeshData` parts into a single vertex/index buffer."""
    verts: list[np.ndarray] = []
    idxs: list[np.ndarray] = []
    offset = 0
    for part in parts:
        verts.append(part.vertices)
        idxs.append(part.indices + offset)
        offset += len(part.vertices)
    return MeshData(
        vertices=np.vstack(verts).astype(np.float32),
        indices=np.concatenate(idxs).astype(np.uint32),
    )


def _recompute_normals_from_triangles(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex normals from triangle geometry."""
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], face_n)
    np.add.at(normals, tris[:, 1], face_n)
    np.add.at(normals, tris[:, 2], face_n)
    return _normalize_rows(normals)


def _lathe_profile(
    profile: list[tuple[float, float]],
    radial_segments: int = 40,
    crease_cos: float = 0.65,
    vertex_modifier=None,
) -> MeshData:
    """Revolve a `(radius, y)` profile around the +Y axis with automatic crease splitting."""
    # Split profile into smooth sub-chains at sharp corners or duplicate points.
    chains: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = [profile[0]]

    for i in range(1, len(profile)):
        p_prev = profile[i - 1]
        p_curr = profile[i]
        # Explicit duplicate point denotes a sharp crease.
        if abs(p_curr[0] - p_prev[0]) < 1e-6 and abs(p_curr[1] - p_prev[1]) < 1e-6:
            if len(current) >= 2:
                chains.append(current)
            current = [p_curr]
            continue

        current.append(p_curr)
        if i < len(profile) - 1:
            p_next = profile[i + 1]
            if abs(p_next[0] - p_curr[0]) < 1e-6 and abs(p_next[1] - p_curr[1]) < 1e-6:
                continue
            d1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
            d2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
            l1 = math.hypot(d1[0], d1[1])
            l2 = math.hypot(d2[0], d2[1])
            if l1 > 1e-6 and l2 > 1e-6:
                cos_ang = (d1[0] * d2[0] + d1[1] * d2[1]) / (l1 * l2)
                if cos_ang < crease_cos:
                    chains.append(current)
                    current = [p_curr]

    if len(current) >= 2:
        chains.append(current)

    parts: list[MeshData] = []
    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segments + 1, dtype=np.float32)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    max_y = max(p[1] for p in profile) or 1.0

    for chain in chains:
        n_pts = len(chain)
        # Compute 2D profile normals `(nr, ny)` per vertex within this smooth chain.
        prof_normals: list[tuple[float, float]] = []
        for idx in range(n_pts):
            if idx == 0:
                dr = chain[1][0] - chain[0][0]
                dy = chain[1][1] - chain[0][1]
            elif idx == n_pts - 1:
                dr = chain[-1][0] - chain[-2][0]
                dy = chain[-1][1] - chain[-2][1]
            else:
                dr = chain[idx + 1][0] - chain[idx - 1][0]
                dy = chain[idx + 1][1] - chain[idx - 1][1]
            ln = math.hypot(dr, dy)
            if ln < 1e-7:
                prof_normals.append((0.0, 1.0))
            else:
                prof_normals.append((dy / ln, -dr / ln))

        verts = np.zeros((n_pts * (radial_segments + 1), 8), dtype=np.float32)
        for i, (r, y) in enumerate(chain):
            nr, ny = prof_normals[i]
            row_start = i * (radial_segments + 1)
            row_end = row_start + radial_segments + 1

            px = r * cos_t
            py = np.full_like(cos_t, y)
            pz = -r * sin_t

            if vertex_modifier is not None:
                px, py, pz = vertex_modifier(px, py, pz, thetas)

            nx = nr * cos_t
            nz = -nr * sin_t
            ny_arr = np.full_like(cos_t, ny)

            # Handle pole points cleanly.
            if r < 1e-5:
                nx[:] = 0.0
                nz[:] = 0.0
                ny_arr[:] = 1.0 if ny >= 0 else -1.0

            verts[row_start:row_end, 0] = px
            verts[row_start:row_end, 1] = py
            verts[row_start:row_end, 2] = pz
            verts[row_start:row_end, 3] = nx
            verts[row_start:row_end, 4] = ny_arr
            verts[row_start:row_end, 5] = nz
            verts[row_start:row_end, 6] = thetas / (2.0 * math.pi)
            verts[row_start:row_end, 7] = y / max_y

        indices: list[int] = []
        stride = radial_segments + 1
        for i in range(n_pts - 1):
            for j in range(radial_segments):
                a = i * stride + j
                b = a + 1
                c = a + stride + 1
                d = a + stride
                indices.extend((a, b, c, a, c, d))

        idx_arr = np.array(indices, dtype=np.uint32)
        if vertex_modifier is not None:
            recomp = _recompute_normals_from_triangles(verts[:, :3], idx_arr)
            # Weld seam normals across j=0 and j=radial_segments, and preserve pole normals.
            for i, (r, _y) in enumerate(chain):
                row_start = i * stride
                if r < 1e-4:
                    recomp[row_start : row_start + stride] = verts[row_start : row_start + stride, 3:6]
                else:
                    avg = recomp[row_start] + recomp[row_start + radial_segments]
                    ln = float(np.linalg.norm(avg))
                    if ln > 1e-7:
                        unit = (avg / ln).astype(np.float32)
                        recomp[row_start] = unit
                        recomp[row_start + radial_segments] = unit
            verts[:, 3:6] = recomp
        parts.append(MeshData(vertices=verts, indices=idx_arr))

    return _merge_meshes(parts)


def _create_box(
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    rot_y: float = 0.0,
) -> MeshData:
    """Create a solid axis-aligned (then Y-rotated) box centered at `(cx, cy, cz)`."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    # 6 faces * 4 vertices each for crisp flat normals.
    faces = [
        # (normal, [(x, y, z, u, v), ...]) CCW outward
        ((0, 0, 1), [(-hx, -hy, hz, 0, 0), (hx, -hy, hz, 1, 0), (hx, hy, hz, 1, 1), (-hx, hy, hz, 0, 1)]),
        ((0, 0, -1), [(hx, -hy, -hz, 0, 0), (-hx, -hy, -hz, 1, 0), (-hx, hy, -hz, 1, 1), (hx, hy, -hz, 0, 1)]),
        ((1, 0, 0), [(hx, -hy, hz, 0, 0), (hx, -hy, -hz, 1, 0), (hx, hy, -hz, 1, 1), (hx, hy, hz, 0, 1)]),
        ((-1, 0, 0), [(-hx, -hy, -hz, 0, 0), (-hx, -hy, hz, 1, 0), (-hx, hy, hz, 1, 1), (-hx, hy, -hz, 0, 1)]),
        ((0, 1, 0), [(-hx, hy, hz, 0, 0), (hx, hy, hz, 1, 0), (hx, hy, -hz, 1, 1), (-hx, hy, -hz, 0, 1)]),
        ((0, -1, 0), [(-hx, -hy, -hz, 0, 0), (hx, -hy, -hz, 1, 0), (hx, -hy, hz, 1, 1), (-hx, -hy, hz, 0, 1)]),
    ]
    c = math.cos(rot_y)
    s = math.sin(rot_y)

    verts: list[list[float]] = []
    idxs: list[int] = []
    for f_i, (norm, corners) in enumerate(faces):
        nx = norm[0] * c + norm[2] * s
        ny = norm[1]
        nz = -norm[0] * s + norm[2] * c
        base = f_i * 4
        for x, y, z, u, v in corners:
            rx = x * c + z * s + cx
            ry = y + cy
            rz = -x * s + z * c + cz
            verts.append([rx, ry, rz, nx, ny, nz, u, v])
        idxs.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    return MeshData(
        vertices=np.array(verts, dtype=np.float32),
        indices=np.array(idxs, dtype=np.uint32),
    )


def _create_wedge_prism(points_yz: list[tuple[float, float]], half_width: float) -> MeshData:
    """Create a bilaterally symmetric 3D prism extruded along X in `[-half_width, +half_width]`."""
    n = len(points_yz)
    parts: list[MeshData] = []
    # Side caps (+X and -X) built as triangle fan from centroid.
    cy = sum(p[0] for p in points_yz) / n
    cz = sum(p[1] for p in points_yz) / n

    for sign, nx in ((1.0, 1.0), (-1.0, -1.0)):
        x = sign * half_width
        verts = [[x, cy, cz, nx, 0.0, 0.0, 0.5, 0.5]]
        for y, z in points_yz:
            verts.append([x, y, z, nx, 0.0, 0.0, 0.5 + z, y])
        idxs = []
        for i in range(n):
            a = 1 + i
            b = 1 + ((i + 1) % n)
            if sign > 0:
                idxs.extend((0, a, b))
            else:
                idxs.extend((0, b, a))
        parts.append(MeshData(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32)))

    # Perimeter ribbon quads.
    for i in range(n):
        y0, z0 = points_yz[i]
        y1, z1 = points_yz[(i + 1) % n]
        dy, dz = y1 - y0, z1 - z0
        ln = math.hypot(dy, dz) or 1.0
        ny, nz = dz / ln, -dy / ln
        verts = np.array(
            [
                [-half_width, y0, z0, 0.0, ny, nz, 0.0, 0.0],
                [half_width, y0, z0, 0.0, ny, nz, 1.0, 0.0],
                [half_width, y1, z1, 0.0, ny, nz, 1.0, 1.0],
                [-half_width, y1, z1, 0.0, ny, nz, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        idxs = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        parts.append(MeshData(verts, idxs))

    merged = _merge_meshes(parts)
    merged.vertices[:, 3:6] = _recompute_normals_from_triangles(merged.vertices[:, :3], merged.indices)
    return merged


def _arc_points(
    cx: float,
    cy: float,
    r: float,
    start_deg: float,
    end_deg: float,
    steps: int,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        a = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
        pts.append((max(0.0, cx + r * math.cos(a)), cy + r * math.sin(a)))
    return pts


def _base_pedestal(radius: float, height_scale: float = 1.0) -> list[tuple[float, float]]:
    """Standard Staunton multi-tiered circular pedestal starting at (0, 0)."""
    r = radius
    h = height_scale
    return [
        (0.0, 0.0),
        (r, 0.0),
        (r, 0.045 * h),
        (r * 0.96, 0.065 * h),
        (r * 0.90, 0.080 * h),
        (r * 0.93, 0.115 * h),
        (r * 0.87, 0.145 * h),
        (r * 0.74, 0.190 * h),
        (r * 0.68, 0.215 * h),
    ]


def build_pawn_mesh() -> MeshData:
    """Build a classic Staunton Pawn mesh (height ~0.94)."""
    profile = _base_pedestal(0.33, 0.92) + [
        (0.21, 0.23),
        (0.18, 0.31),
        (0.15, 0.42),
        (0.13, 0.53),
        (0.125, 0.57),
        (0.205, 0.59),
        (0.21, 0.61),
        (0.135, 0.635),
    ]
    # Spherical head centered at y=0.77, radius=0.17 -> reaches y=0.94.
    head = _arc_points(0.0, 0.775, 0.168, -62.0, 90.0, 12)
    profile.extend(head[1:])
    return _lathe_profile(profile, radial_segments=38)


def build_rook_mesh() -> MeshData:
    """Build a Staunton Rook mesh with 6 carved battlements (height ~1.08)."""
    profile = _base_pedestal(0.36, 1.0) + [
        (0.245, 0.24),
        (0.225, 0.42),
        (0.205, 0.64),
        (0.195, 0.77),
        (0.245, 0.82),
        (0.275, 0.87),
        (0.275, 0.93),
        (0.215, 0.93),
        (0.215, 0.88),
        (0.0, 0.88),
    ]
    parts = [_lathe_profile(profile, radial_segments=42)]
    for i in range(6):
        ang = (2.0 * math.pi * i) / 6.0
        rm = 0.242
        mx = rm * math.cos(ang)
        mz = -rm * math.sin(ang)
        merlon = _create_box(mx, 1.005, mz, sx=0.068, sy=0.15, sz=0.13, rot_y=ang)
        parts.append(merlon)
    return _merge_meshes(parts)


def build_bishop_mesh() -> MeshData:
    """Build a Staunton Bishop with mitre cleft and top orb (height ~1.28)."""
    profile = _base_pedestal(0.36, 1.04) + [
        (0.23, 0.25),
        (0.185, 0.44),
        (0.155, 0.62),
        (0.140, 0.73),
        (0.225, 0.76),
        (0.230, 0.785),
        (0.155, 0.81),
        (0.185, 0.89),
        (0.200, 0.97),
        (0.175, 1.06),
        (0.115, 1.14),
        (0.055, 1.185),
    ]
    # Finial orb centered at y=1.23.
    orb = _arc_points(0.0, 1.23, 0.052, -70.0, 90.0, 8)
    profile.extend(orb[1:])

    def mitre_cleft(px, py, pz, _thetas):
        # Carve an angled V-notch cleft on the right-front side of the mitre dome.
        py_new = py.copy()
        px_new = px.copy()
        pz_new = pz.copy()
        for idx in range(len(px)):
            x, y, z = float(px[idx]), float(py[idx]), float(pz[idx])
            if 0.90 <= y <= 1.15 and x > 0.0:
                # Diagonal plane through (x=0.08, y=1.02): d = (y - 0.96) - 0.72 * x.
                d = (y - 0.99) - 0.65 * x
                if abs(d) < 0.038:
                    depth = (1.0 - abs(d) / 0.038) * 0.095
                    r_xy = math.hypot(x, z)
                    if r_xy > 0.04:
                        scale = max(0.35, (r_xy - depth) / r_xy)
                        px_new[idx] = x * scale
                        pz_new[idx] = z * scale
        return px_new, py_new, pz_new

    return _lathe_profile(profile, radial_segments=42, vertex_modifier=mitre_cleft)


def _create_crown_spike(
    cx: float,
    base_y: float,
    cz: float,
    base_r: float,
    height: float,
    tilt_out_rad: float,
    rot_y: float,
) -> MeshData:
    """Create a pointed 4-sided crown prong tilted slightly outward from center."""
    # Local 4-sided pyramid base at y=0, tip at y=height tilted outward along +X.
    tip_x = math.sin(tilt_out_rad) * height
    tip_y = math.cos(tilt_out_rad) * height
    b = base_r
    base_pts = [
        (b, 0.0, b),
        (b, 0.0, -b),
        (-b, 0.0, -b),
        (-b, 0.0, b),
    ]
    tip = (tip_x, tip_y, 0.0)
    c = math.cos(rot_y)
    s = math.sin(rot_y)

    def xform(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = pt
        return (x * c + z * s + cx, y + base_y, -x * s + z * c + cz)

    p_base = [xform(p) for p in base_pts]
    p_tip = xform(tip)

    verts: list[list[float]] = []
    idxs: list[int] = []
    # 4 triangular side faces.
    for i in range(4):
        p0 = p_base[i]
        p1 = p_base[(i + 1) % 4]
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        vt = np.array(p_tip, dtype=np.float32)
        n = np.cross(v1 - v0, vt - v0)
        ln = float(np.linalg.norm(n))
        n = (n / ln) if ln > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        base_i = len(verts)
        for pt_xyz, uv in ((p0, (0.0, 0.0)), (p1, (1.0, 0.0)), (p_tip, (0.5, 1.0))):
            verts.append([pt_xyz[0], pt_xyz[1], pt_xyz[2], float(n[0]), float(n[1]), float(n[2]), uv[0], uv[1]])
        idxs.extend((base_i, base_i + 1, base_i + 2))

    # Bottom cap.
    b_i = len(verts)
    for pt_xyz in p_base:
        verts.append([pt_xyz[0], pt_xyz[1], pt_xyz[2], 0.0, -1.0, 0.0, 0.5, 0.5])
    idxs.extend((b_i, b_i + 2, b_i + 1, b_i, b_i + 3, b_i + 2))
    return MeshData(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def _loft_stations(rings: list[np.ndarray], close_caps: bool = True) -> MeshData:
    """Loft a sequence of CCW vertex rings `(M+1, 3)` into a closed smooth mesh."""
    n_st = len(rings)
    stride = len(rings[0])
    ring_pts = stride - 1

    verts_list: list[list[float]] = []
    indices: list[int] = []
    for i, ring in enumerate(rings):
        v_coord = i / max(1, n_st - 1)
        for j in range(stride):
            p = ring[j]
            verts_list.append([float(p[0]), float(p[1]), float(p[2]), 0.0, 1.0, 0.0, j / ring_pts, v_coord])

    for i in range(n_st - 1):
        for j in range(ring_pts):
            a = i * stride + j
            b = a + 1
            c = a + stride + 1
            d = a + stride
            indices.extend((a, b, c, a, c, d))

    if close_caps:
        top_center = rings[-1][:-1].mean(axis=0)
        top_idx = len(verts_list)
        verts_list.append([float(top_center[0]), float(top_center[1]), float(top_center[2]), 0.0, 1.0, 0.0, 0.5, 1.0])
        last_base = (n_st - 1) * stride
        for j in range(ring_pts):
            indices.extend((last_base + j, last_base + j + 1, top_idx))

        bot_center = rings[0][:-1].mean(axis=0)
        bot_idx = len(verts_list)
        verts_list.append([float(bot_center[0]), float(bot_center[1]), float(bot_center[2]), 0.0, -1.0, 0.0, 0.5, 0.0])
        for j in range(ring_pts):
            indices.extend((bot_idx, j + 1, j))

    verts = np.array(verts_list, dtype=np.float32)
    idxs = np.array(indices, dtype=np.uint32)
    verts[:, 3:6] = _recompute_normals_from_triangles(verts[:, :3], idxs)
    # Weld seam normals across j=0 and j=ring_pts.
    for i in range(n_st):
        row = i * stride
        avg = verts[row, 3:6] + verts[row + ring_pts, 3:6]
        ln = float(np.linalg.norm(avg))
        if ln > 1e-7:
            unit = (avg / ln).astype(np.float32)
            verts[row, 3:6] = unit
            verts[row + ring_pts, 3:6] = unit
    return MeshData(verts, idxs)


def build_knight_mesh() -> MeshData:
    """Build a sculpted Staunton Knight with pedestal, arched neck, mane, jaw, muzzle, and ears."""
    pedestal = _lathe_profile(
        _base_pedestal(0.37, 1.05) + [(0.24, 0.25), (0.0, 0.25)],
        radial_segments=40,
    )

    ring_pts = 24
    phis = np.linspace(0.0, 2.0 * math.pi, ring_pts + 1, dtype=np.float32)

    # 1. Sculpted arched neck from chest (`y=0.22`) up to poll (`y=1.14`) with dorsal mane ridge.
    # Each tuple: `(y, z_front, z_back, half_width_x, mane_ridge)`
    neck_profile = [
        (0.22, -0.22, 0.22, 0.225, 0.00),
        (0.34, -0.20, 0.21, 0.195, 0.01),
        (0.48, -0.17, 0.22, 0.165, 0.025),
        (0.62, -0.12, 0.22, 0.140, 0.035),
        (0.76, -0.07, 0.20, 0.125, 0.042),
        (0.90, -0.06, 0.17, 0.118, 0.045),
        (1.03, -0.10, 0.11, 0.110, 0.038),
        (1.13, -0.13, 0.04, 0.092, 0.020),
    ]
    neck_rings: list[np.ndarray] = []
    for y, zf, zb, rx, mane in neck_profile:
        cz = 0.5 * (zf + zb)
        rz = 0.5 * (zb - zf)
        ring = np.zeros((ring_pts + 1, 3), dtype=np.float32)
        for j, phi in enumerate(phis):
            c_p = math.cos(phi)  # +1 = front (-Z), -1 = back mane (+Z)
            s_p = math.sin(phi)
            pinch = 1.0 - 0.34 * max(0.0, -c_p)
            lx = -rx * pinch * s_p
            lz = cz - rz * c_p
            if c_p < -0.70:
                lz += mane * ((-c_p - 0.70) / 0.30)
            ring[j] = [lx, y, lz]
        neck_rings.append(ring)
    neck_mesh = _loft_stations(neck_rings, close_caps=True)

    # 2. Projecting equine head, cheek/jawline, and tapered muzzle extending forward-down (`-Z`).
    # Stations along the head axis from back of cranium (`z=+0.05`) to nostril tip (`z=-0.42`).
    # `(cz, y_top, y_bot, half_width_x)`
    head_profile = [
        (0.04, 1.12, 0.90, 0.100),   # Anchored inside upper neck
        (-0.06, 1.14, 0.86, 0.116),  # Cheek / jaw angle
        (-0.16, 1.09, 0.85, 0.108),  # Brow / mid-cheek
        (-0.26, 1.01, 0.83, 0.086),  # Bridge of nose
        (-0.35, 0.93, 0.79, 0.068),  # Upper muzzle
        (-0.42, 0.88, 0.76, 0.055),  # Nostril tip
    ]
    head_rings: list[np.ndarray] = []
    for cz, yt, yb, rx in head_profile:
        cy = 0.5 * (yt + yb)
        ry = 0.5 * (yt - yb)
        ring = np.zeros((ring_pts + 1, 3), dtype=np.float32)
        for j, phi in enumerate(phis):
            c_p = math.cos(phi)  # +1 = top bridge of nose, -1 = bottom jaw
            s_p = math.sin(phi)
            # Slightly flatter across nose bridge and broader at cheek/jaw.
            w_mod = 1.0 - 0.22 * max(0.0, c_p)
            lx = -rx * w_mod * s_p
            ly = cy + ry * c_p
            ring[j] = [lx, ly, cz]
        head_rings.append(ring)

    # Note: reversing head_rings order so increasing station goes toward +Z (Wait: let's check winding!).
    # As station advances toward -Z: `D - A = (0, 0, -1)`.
    # At `phi = 0` (`ly = cy + ry`, top): `j -> j+1` moves toward `-X` (`B - A = (-1, 0, 0)`).
    # `(-1, 0, 0) x (0, 0, -1) = (0, -1, 0)` (inward!). Reversing station order makes `D - A = (0, 0, +1)`,
    # giving `(-1, 0, 0) x (0, 0, +1) = (0, +1, 0)` = OUTWARD!
    head_mesh = _loft_stations(list(reversed(head_rings)), close_caps=True)

    # 3. Twin pointed triangular ears atop the poll (`y = 1.10 .. 1.27`).
    parts = [pedestal, neck_mesh, head_mesh]
    for side_x in (-0.064, 0.064):
        ear = _create_wedge_prism([(1.09, -0.05), (1.27, -0.02), (1.11, 0.05)], half_width=0.024)
        ear.vertices[:, 0] += side_x
        parts.append(ear)

    return _merge_meshes(parts)


def build_queen_mesh() -> MeshData:
    """Build a Staunton Queen with fluted coronet, 8 pointed spikes, and finial (height ~1.46)."""
    profile = _base_pedestal(0.39, 1.08) + [
        (0.25, 0.26),
        (0.195, 0.48),
        (0.155, 0.72),
        (0.140, 0.90),
        (0.235, 0.94),
        (0.240, 0.97),
        (0.165, 1.00),
        (0.180, 1.09),
        (0.220, 1.17),
        (0.260, 1.24),
        (0.260, 1.275),
        (0.210, 1.275),
        (0.175, 1.32),
        (0.095, 1.375),
        (0.042, 1.395),
    ]
    finial = _arc_points(0.0, 1.428, 0.042, -70.0, 90.0, 10)
    profile.extend(finial[1:])
    parts = [_lathe_profile(profile, radial_segments=44)]

    # 8 outward-angled pointed crown spikes around the coronet rim.
    for i in range(8):
        ang = (2.0 * math.pi * i) / 8.0
        rm = 0.228
        cx = rm * math.cos(ang)
        cz = -rm * math.sin(ang)
        spike = _create_crown_spike(
            cx=cx,
            base_y=1.265,
            cz=cz,
            base_r=0.028,
            height=0.115,
            tilt_out_rad=0.22,
            rot_y=ang,
        )
        parts.append(spike)
    return _merge_meshes(parts)


def build_king_mesh() -> MeshData:
    """Build a Staunton King with imperial crown and 3D Latin Cross finial (height ~1.64)."""
    profile = _base_pedestal(0.41, 1.12) + [
        (0.265, 0.27),
        (0.215, 0.52),
        (0.175, 0.78),
        (0.160, 0.98),
        (0.255, 1.02),
        (0.265, 1.055),
        (0.180, 1.09),
        (0.200, 1.18),
        (0.245, 1.26),
        (0.280, 1.33),
        (0.280, 1.365),
        (0.230, 1.385),
        (0.130, 1.415),
        (0.0, 1.425),
    ]
    parts = [_lathe_profile(profile, radial_segments=44)]

    # 3D Latin Cross finial (`y = 1.41 .. 1.64`).
    v_post = _create_box(0.0, 1.525, 0.0, sx=0.055, sy=0.23, sz=0.048)
    h_arm = _create_box(0.0, 1.555, 0.0, sx=0.165, sy=0.052, sz=0.048)
    parts.extend((v_post, h_arm))
    return _merge_meshes(parts)


def build_all_piece_meshes() -> dict[chess.PieceType, MeshData]:
    """Generate and return `MeshData` for all 6 chess piece types."""
    return {
        chess.PAWN: build_pawn_mesh(),
        chess.ROOK: build_rook_mesh(),
        chess.KNIGHT: build_knight_mesh(),
        chess.BISHOP: build_bishop_mesh(),
        chess.QUEEN: build_queen_mesh(),
        chess.KING: build_king_mesh(),
    }


def build_board_surface_mesh() -> MeshData:
    """Create the 8x8 board block with top surface at `y = 0.0` and UVs `[0, 1]`."""
    h = BOARD_HALF_EXTENT  # 4.0
    depth = 0.26
    # Top face has exact UVs matching `generate_board_texture` (u: -4..+4, v: -4..+4).
    verts = [
        # Top face (y = 0, normal +Y)
        [-h, 0.0, h, 0.0, 1.0, 0.0, 0.0, 1.0],
        [h, 0.0, h, 0.0, 1.0, 0.0, 1.0, 1.0],
        [h, 0.0, -h, 0.0, 1.0, 0.0, 1.0, 0.0],
        [-h, 0.0, -h, 0.0, 1.0, 0.0, 0.0, 0.0],
        # Bottom face (y = -depth, normal -Y)
        [-h, -depth, -h, 0.0, -1.0, 0.0, 0.0, 0.0],
        [h, -depth, -h, 0.0, -1.0, 0.0, 1.0, 0.0],
        [h, -depth, h, 0.0, -1.0, 0.0, 1.0, 1.0],
        [-h, -depth, h, 0.0, -1.0, 0.0, 0.0, 1.0],
    ]
    idxs = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
    return MeshData(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def build_board_frame_mesh(frame_half: float = 4.65) -> MeshData:
    """Create a 4-sided hollow wooden picture frame surrounding the 8x8 board."""
    inner = BOARD_HALF_EXTENT  # 4.0
    outer = frame_half         # 4.65
    top_y = 0.015
    bot_y = -0.34
    parts: list[MeshData] = []

    def add_strip(x0: float, x1: float, z0: float, z1: float) -> None:
        cx = (x0 + x1) * 0.5
        cz = (z0 + z1) * 0.5
        cy = (top_y + bot_y) * 0.5
        box = _create_box(cx, cy, cz, x1 - x0, top_y - bot_y, z1 - z0)
        # Re-map UVs linearly across `[-outer, +outer]` so the coordinate frame texture aligns cleanly.
        box.vertices[:, 6] = (box.vertices[:, 0] + outer) / (2.0 * outer)
        box.vertices[:, 7] = (box.vertices[:, 2] + outer) / (2.0 * outer)
        parts.append(box)

    # North (-Z) and South (+Z) full-width strips.
    add_strip(-outer, outer, -outer, -inner)
    add_strip(-outer, outer, inner, outer)
    # West (-X) and East (+X) side strips between inner Z bounds.
    add_strip(-outer, -inner, -inner, inner)
    add_strip(inner, outer, -inner, inner)

    # Solid lower base plinth underneath the board.
    plinth = _create_box(0.0, -0.34, 0.0, outer * 2.04, 0.12, outer * 2.04)
    plinth.vertices[:, 6] = 0.05
    plinth.vertices[:, 7] = 0.05
    parts.append(plinth)

    return _merge_meshes(parts)


def build_graveyard_tray_meshes(side_x: float) -> tuple[MeshData, MeshData]:
    """Build `(outer_frame, inner_felt)` meshes for a captured-piece side tray."""
    outer = _create_box(side_x, -0.27, 0.0, 1.56, 0.14, 7.6)
    felt = _create_box(side_x, -0.195, 0.0, 1.38, 0.02, 7.35)
    return outer, felt


def build_square_quad_mesh(size: float = 0.96) -> MeshData:
    """Build a unit-centered horizontal quad at `y = 0` for board highlights."""
    h = size * 0.5
    verts = np.array(
        [
            [-h, 0.0, h, 0.0, 1.0, 0.0, 0.0, 1.0],
            [h, 0.0, h, 0.0, 1.0, 0.0, 1.0, 1.0],
            [h, 0.0, -h, 0.0, 1.0, 0.0, 1.0, 0.0],
            [-h, 0.0, -h, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    idxs = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return MeshData(verts, idxs)
