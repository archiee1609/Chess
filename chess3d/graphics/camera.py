"""Smooth orbital 3D camera with presets and sidebar-aware projection framing."""

from __future__ import annotations

from enum import Enum
import math
import numpy as np

from chess3d.graphics.math3d import mat4_look_at, mat4_perspective


class CameraPreset(str, Enum):
    """Named ergonomic viewing angles."""

    THREE_QUARTER = "3D View"
    TOP_DOWN = "Top View"
    CINEMATIC = "Low View"


def _shortest_angle_delta(current_deg: float, target_deg: float) -> float:
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


class Camera:
    """Orbital camera rotating smoothly around the board center."""

    def __init__(self) -> None:
        self.yaw: float = 0.0
        self.target_yaw: float = 0.0
        self.pitch: float = 43.0
        self.target_pitch: float = 43.0
        self.distance: float = 13.6
        self.target_distance: float = 13.6
        self.target: np.ndarray = np.array([0.0, 0.25, 0.0], dtype=np.float32)
        self.fov_y_deg: float = 42.0
        self.min_pitch: float = 18.0
        self.max_pitch: float = 86.0
        self.min_distance: float = 7.2
        self.max_distance: float = 20.5

    def orbit(self, delta_yaw_deg: float, delta_pitch_deg: float) -> None:
        """Apply incremental orbital rotation from mouse or keyboard input."""
        self.target_yaw = (self.target_yaw + delta_yaw_deg) % 360.0
        self.target_pitch = max(
            self.min_pitch, min(self.max_pitch, self.target_pitch + delta_pitch_deg)
        )

    def zoom(self, delta_distance: float) -> None:
        """Adjust orbital zoom distance."""
        self.target_distance = max(
            self.min_distance, min(self.max_distance, self.target_distance + delta_distance)
        )

    def flip_side(self) -> None:
        """Rotate smoothly 180 degrees to view from the opposite side."""
        self.target_yaw = (self.target_yaw + 180.0) % 360.0

    def face_color(self, is_white: bool) -> None:
        """Smoothly align camera yaw to face White (0 deg) or Black (180 deg)."""
        self.target_yaw = 0.0 if is_white else 180.0

    def apply_preset(self, preset: CameraPreset) -> None:
        """Snap target pitch/distance to a curated camera preset."""
        if preset == CameraPreset.THREE_QUARTER:
            self.target_pitch = 43.0
            self.target_distance = 13.6
        elif preset == CameraPreset.TOP_DOWN:
            self.target_pitch = 84.0
            self.target_distance = 12.0
        elif preset == CameraPreset.CINEMATIC:
            self.target_pitch = 26.0
            self.target_distance = 11.8

    def update(self, dt: float) -> None:
        """Exponentially damp camera position toward its targets."""
        factor = 1.0 - math.exp(-11.0 * max(0.0, min(dt, 0.1)))
        dyaw = _shortest_angle_delta(self.yaw, self.target_yaw)
        self.yaw = (self.yaw + dyaw * factor) % 360.0
        self.pitch += (self.target_pitch - self.pitch) * factor
        self.distance += (self.target_distance - self.distance) * factor

    def position(self) -> np.ndarray:
        """Compute current world-space camera eye coordinates."""
        yaw_rad = math.radians(self.yaw)
        pitch_rad = math.radians(self.pitch)
        horiz = self.distance * math.cos(pitch_rad)
        x = float(self.target[0]) + horiz * math.sin(yaw_rad)
        y = float(self.target[1]) + self.distance * math.sin(pitch_rad)
        z = float(self.target[2]) + horiz * math.cos(yaw_rad)
        return np.array([x, y, z], dtype=np.float32)

    def view_matrix(self) -> np.ndarray:
        """Return the 4x4 look-at view matrix."""
        return mat4_look_at(self.position(), self.target)

    def projection_matrix(self, viewport_w: int, viewport_h: int, sidebar_w: int = 0) -> np.ndarray:
        """Return perspective projection shifted left of any right-side HUD panel."""
        w = max(1, viewport_w)
        h = max(1, viewport_h)
        ndc_offset_x = -float(sidebar_w) / float(w) if sidebar_w > 0 else 0.0
        return mat4_perspective(
            self.fov_y_deg,
            float(w) / float(h),
            near=0.3,
            far=65.0,
            ndc_offset_x=ndc_offset_x,
        )
