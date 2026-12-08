"""3D vector/matrix math, raycasting, and chess board coordinate transforms."""

from __future__ import annotations

import math
import chess
import numpy as np

SQUARE_SIZE = 1.0
BOARD_HALF_EXTENT = 4.0 * SQUARE_SIZE


def normalize(v: np.ndarray) -> np.ndarray:
    """Return unit-length vector (or zero vector if degenerate)."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def mat4_identity() -> np.ndarray:
    """Return a 4x4 float32 identity matrix."""
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    """Return a 4x4 translation matrix."""
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    """Return a 4x4 scale matrix."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rotate_y(angle_rad: float) -> np.ndarray:
    """Return a 4x4 rotation matrix around the +Y axis."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def mat4_rotate_x(angle_rad: float) -> np.ndarray:
    """Return a 4x4 rotation matrix around the +X axis."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def mat4_trs(
    pos: tuple[float, float, float],
    rot_y: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Compose Translate * RotateY * Scale."""
    t = mat4_translate(*pos)
    r = mat4_rotate_y(rot_y)
    s = mat4_scale(scale, scale, scale)
    return (t @ r @ s).astype(np.float32)


def mat4_perspective(
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    ndc_offset_x: float = 0.0,
) -> np.ndarray:
    """Right-handed OpenGL perspective projection with optional horizontal NDC shift."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[0, 2] = -ndc_offset_x
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(
    left: float,
    right: float,
    bottom: float,
    top: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Right-handed OpenGL orthographic projection matrix."""
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    m[3, 3] = 1.0
    return m


def mat4_look_at(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Build a right-handed OpenGL look-at view matrix."""
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    if float(np.linalg.norm(s)) < 1e-6:
        # Handle vertical top-down view cleanly.
        alt_up = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        s = normalize(np.cross(f, alt_up))
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat4_bytes(m: np.ndarray) -> bytes:
    """Serialize a 4x4 row-major numpy matrix into OpenGL column-major float32 bytes."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


def unproject_ray(
    screen_x: float,
    screen_y: float,
    viewport_w: int,
    viewport_h: int,
    view: np.ndarray,
    proj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space ray `(origin, direction)` through screen pixel `(screen_x, screen_y)`."""
    w = max(1, viewport_w)
    h = max(1, viewport_h)
    ndc_x = (2.0 * screen_x) / w - 1.0
    ndc_y = 1.0 - (2.0 * screen_y) / h

    inv_vp = np.linalg.inv((proj @ view).astype(np.float64))
    near_clip = np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64)
    far_clip = np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)

    near_world = inv_vp @ near_clip
    far_world = inv_vp @ far_clip
    near_xyz = (near_world[:3] / near_world[3]).astype(np.float32)
    far_xyz = (far_world[:3] / far_world[3]).astype(np.float32)
    return near_xyz, normalize(far_xyz - near_xyz)


def intersect_ray_plane_y(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    plane_y: float = 0.0,
) -> np.ndarray | None:
    """Intersect ray with horizontal plane `y = plane_y`, returning hit point or None."""
    dy = float(ray_dir[1])
    if abs(dy) < 1e-6:
        return None
    t = (plane_y - float(ray_origin[1])) / dy
    if t < 0.0:
        return None
    return (ray_origin + t * ray_dir).astype(np.float32)


def intersect_ray_cylinder(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    center_x: float,
    center_z: float,
    radius: float,
    height: float,
    base_y: float = 0.0,
) -> float | None:
    """Return distance `t >= 0` to a vertical capped cylinder, or None if missed."""
    ox = float(ray_origin[0]) - center_x
    oy = float(ray_origin[1]) - base_y
    oz = float(ray_origin[2]) - center_z
    dx = float(ray_dir[0])
    dy = float(ray_dir[1])
    dz = float(ray_dir[2])

    best_t: float | None = None

    # Side wall intersection: (ox + t*dx)^2 + (oz + t*dz)^2 = radius^2.
    a = dx * dx + dz * dz
    b = 2.0 * (ox * dx + oz * dz)
    c = ox * ox + oz * oz - radius * radius
    if a > 1e-8:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            for t in ((-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)):
                if t >= 0.0:
                    y_hit = oy + t * dy
                    if 0.0 <= y_hit <= height:
                        if best_t is None or t < best_t:
                            best_t = t

    # Top and bottom cap disks.
    if abs(dy) > 1e-6:
        for cap_y in (height, 0.0):
            t = (cap_y - oy) / dy
            if t >= 0.0:
                hx = ox + t * dx
                hz = oz + t * dz
                if hx * hx + hz * hz <= radius * radius:
                    if best_t is None or t < best_t:
                        best_t = t

    return best_t


def square_to_world(square: chess.Square, y: float = 0.0) -> tuple[float, float, float]:
    """Convert a chess square index (0..63) to world-space `(x, y, z)` center."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    x = (file_idx - 3.5) * SQUARE_SIZE
    z = (3.5 - rank_idx) * SQUARE_SIZE
    return (x, y, z)


def world_to_square(x: float, z: float) -> chess.Square | None:
    """Convert world-space `(x, z)` coordinates to a chess square, or None if outside."""
    file_idx = int(math.floor(x / SQUARE_SIZE + 4.0))
    rank_idx = int(math.floor(4.0 - z / SQUARE_SIZE))
    if 0 <= file_idx < 8 and 0 <= rank_idx < 8:
        return chess.square(file_idx, rank_idx)
    return None


def ease_in_out_cubic(t: float) -> float:
    """Smooth cubic easing for move and camera animations (`t` in [0, 1])."""
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
