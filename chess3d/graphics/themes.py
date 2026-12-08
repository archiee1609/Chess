"""Curated 3D material and lighting themes for the board, pieces, and studio."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VisualTheme:
    """Color palette and surface material parameters for a 3D chess set."""

    name: str
    short_name: str
    bg_top: tuple[float, float, float]
    bg_bottom: tuple[float, float, float]
    # Board square colors (light/dark) and frame/trim colors.
    light_square_a: tuple[int, int, int]
    light_square_b: tuple[int, int, int]
    dark_square_a: tuple[int, int, int]
    dark_square_b: tuple[int, int, int]
    frame_color: tuple[int, int, int]
    frame_grain: tuple[int, int, int]
    coord_text_color: tuple[int, int, int, int]
    trim_color: tuple[float, float, float]
    tray_felt_color: tuple[float, float, float]
    board_pattern: str  # "wood" | "marble" | "slate"
    # Piece base RGB, specular strength, shininess, rim strength.
    white_piece_color: tuple[float, float, float]
    white_spec: float
    white_shininess: float
    black_piece_color: tuple[float, float, float]
    black_spec: float
    black_shininess: float
    board_spec: float
    board_shininess: float


THEMES: list[VisualTheme] = [
    VisualTheme(
        name="Classic Staunton Wood",
        short_name="Wood",
        bg_top=(0.11, 0.13, 0.17),
        bg_bottom=(0.04, 0.05, 0.07),
        light_square_a=(226, 198, 154),
        light_square_b=(208, 175, 128),
        dark_square_a=(114, 70, 44),
        dark_square_b=(92, 54, 33),
        frame_color=(64, 36, 22),
        frame_grain=(48, 26, 15),
        coord_text_color=(222, 192, 134, 240),
        trim_color=(0.76, 0.61, 0.30),
        tray_felt_color=(0.11, 0.25, 0.17),
        board_pattern="wood",
        white_piece_color=(0.94, 0.89, 0.77),
        white_spec=0.55,
        white_shininess=56.0,
        black_piece_color=(0.16, 0.12, 0.10),
        black_spec=0.62,
        black_shininess=68.0,
        board_spec=0.25,
        board_shininess=28.0,
    ),
    VisualTheme(
        name="Royal Marble",
        short_name="Marble",
        bg_top=(0.10, 0.14, 0.18),
        bg_bottom=(0.04, 0.06, 0.09),
        light_square_a=(236, 234, 229),
        light_square_b=(202, 200, 196),
        dark_square_a=(52, 78, 72),
        dark_square_b=(32, 54, 49),
        frame_color=(36, 40, 45),
        frame_grain=(56, 62, 68),
        coord_text_color=(215, 205, 175, 240),
        trim_color=(0.78, 0.78, 0.82),
        tray_felt_color=(0.13, 0.19, 0.22),
        board_pattern="marble",
        white_piece_color=(0.95, 0.94, 0.91),
        white_spec=0.80,
        white_shininess=96.0,
        black_piece_color=(0.14, 0.17, 0.19),
        black_spec=0.82,
        black_shininess=96.0,
        board_spec=0.65,
        board_shininess=84.0,
    ),
    VisualTheme(
        name="Obsidian & Gold",
        short_name="Obsidian",
        bg_top=(0.08, 0.07, 0.12),
        bg_bottom=(0.02, 0.02, 0.04),
        light_square_a=(186, 178, 168),
        light_square_b=(155, 148, 140),
        dark_square_a=(44, 46, 56),
        dark_square_b=(28, 30, 38),
        frame_color=(22, 23, 29),
        frame_grain=(35, 37, 46),
        coord_text_color=(228, 188, 92, 245),
        trim_color=(0.85, 0.67, 0.25),
        tray_felt_color=(0.17, 0.10, 0.15),
        board_pattern="slate",
        white_piece_color=(0.90, 0.82, 0.60),
        white_spec=0.85,
        white_shininess=88.0,
        black_piece_color=(0.13, 0.14, 0.18),
        black_spec=0.90,
        black_shininess=108.0,
        board_spec=0.45,
        board_shininess=60.0,
    ),
]
