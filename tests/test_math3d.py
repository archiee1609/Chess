"""Tests for 3D transforms, projections, raycasting, and square picking."""

import chess
import numpy as np

from chess3d.graphics.camera import Camera
from chess3d.graphics.math3d import (
    intersect_ray_cylinder,
    intersect_ray_plane_y,
    square_to_world,
    unproject_ray,
    world_to_square,
)


def test_square_world_round_trip_all_64():
    for sq in chess.SQUARES:
        wx, wy, wz = square_to_world(sq)
        assert wy == 0.0
        assert world_to_square(wx, wz) == sq

    assert world_to_square(-4.5, 0.0) is None
    assert world_to_square(0.0, 4.5) is None


def test_unproject_hits_every_square_with_sidebar_offset():
    cam = Camera()
    cam.yaw = 22.0
    cam.pitch = 48.0
    cam.distance = 13.0

    w, h, sidebar_w = 1280, 800, 316
    view = cam.view_matrix()
    proj = cam.projection_matrix(w, h, sidebar_w=sidebar_w)
    vp = proj @ view

    for sq in chess.SQUARES:
        wx, wy, wz = square_to_world(sq)
        clip = vp @ np.array([wx, wy, wz, 1.0], dtype=np.float32)
        ndc = clip[:3] / clip[3]
        sx = (ndc[0] + 1.0) * 0.5 * w
        sy = (1.0 - ndc[1]) * 0.5 * h

        ray_o, ray_d = unproject_ray(sx, sy, w, h, view, proj)
        hit = intersect_ray_plane_y(ray_o, ray_d, 0.0)
        assert hit is not None
        assert world_to_square(float(hit[0]), float(hit[2])) == sq


def test_ray_cylinder_intersection():
    origin = np.array([0.0, 0.5, 5.0], dtype=np.float32)
    dir_hit = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    t = intersect_ray_cylinder(origin, dir_hit, 0.0, 0.0, radius=0.4, height=1.2)
    assert t is not None
    assert abs(t - 4.6) < 1e-4

    dir_miss = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert intersect_ray_cylinder(origin, dir_miss, 0.0, 0.0, radius=0.4, height=1.2) is None
