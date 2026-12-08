"""Procedural board, coordinate frame, and highlight textures using Pillow and NumPy."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chess3d.graphics.themes import VisualTheme


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _grain_field(
    size: int,
    seed: int,
    pattern: str,
    freq_x: float,
    freq_y: float,
) -> np.ndarray:
    """Return a normalized [0, 1] procedural grain/vein array of shape `(size, size)`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = xx / size
    ny = yy / size

    if pattern == "marble":
        turbulence = (
            np.sin(nx * 13.0 + ny * 9.0 + rng.uniform(0, 6.28)) * 0.5
            + np.sin(nx * 29.0 - ny * 21.0 + rng.uniform(0, 6.28)) * 0.25
            + np.sin(nx * 53.0 + ny * 47.0) * 0.125
        )
        veins = np.abs(np.sin((nx * 3.5 + ny * 2.2 + turbulence * 0.65) * np.pi))
        field = np.power(veins, 0.35)
    elif pattern == "slate":
        fine = rng.normal(0.5, 0.08, (size // 4, size // 4)).astype(np.float32)
        fine_img = Image.fromarray(np.clip(fine * 255.0, 0, 255).astype(np.uint8), mode="L")
        fine_up = np.asarray(fine_img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        wave = 0.5 + 0.5 * np.sin((nx * 6.0 + ny * 4.0) * np.pi)
        field = np.clip(fine_up * 0.75 + wave * 0.25, 0.0, 1.0)
    else:  # "wood"
        wave = np.sin(
            (nx * freq_x + ny * freq_y) * np.pi * 2.0
            + 1.3 * np.sin(nx * 5.0 + ny * 3.2)
            + 0.4 * np.sin(ny * 17.0)
        )
        fine = rng.normal(0.0, 0.06, (size, size)).astype(np.float32)
        field = np.clip(0.5 + 0.42 * wave + fine, 0.0, 1.0)

    return field


def generate_board_texture(theme: VisualTheme, size: int = 1024) -> Image.Image:
    """Create a 1024x1024 RGBA texture for the 8x8 inlaid chess squares."""
    sq_px = size // 8
    img_arr = np.zeros((size, size, 4), dtype=np.uint8)
    img_arr[:, :, 3] = 255

    light_a = np.array(theme.light_square_a, dtype=np.float32)
    light_b = np.array(theme.light_square_b, dtype=np.float32)
    dark_a = np.array(theme.dark_square_a, dtype=np.float32)
    dark_b = np.array(theme.dark_square_b, dtype=np.float32)

    for row in range(8):
        rank = 7 - row  # Top of image (v=0, z=-4) is rank 8.
        for col in range(8):
            file_idx = col  # Left of image (u=0, x=-4) is file A.
            is_light = ((file_idx + rank) % 2) == 1
            seed = 1000 + row * 17 + col * 31
            # Alternate grain orientation slightly per tile for inlaid craftsmanship.
            fx, fy = (1.5, 9.0) if ((row + col) % 2 == 0) else (8.5, 1.8)
            grain = _grain_field(sq_px, seed=seed, pattern=theme.board_pattern, freq_x=fx, freq_y=fy)

            c_a, c_b = (light_a, light_b) if is_light else (dark_a, dark_b)
            tile_rgb = c_a[None, None, :] * grain[:, :, None] + c_b[None, None, :] * (1.0 - grain[:, :, None])

            # Subtle bevel/grout darkening on square edges.
            border = 2
            tile_rgb[:border, :, :] *= 0.88
            tile_rgb[-border:, :, :] *= 0.88
            tile_rgb[:, :border, :] *= 0.88
            tile_rgb[:, -border:, :] *= 0.88

            y0, y1 = row * sq_px, (row + 1) * sq_px
            x0, x1 = col * sq_px, (col + 1) * sq_px
            img_arr[y0:y1, x0:x1, :3] = np.clip(tile_rgb, 0, 255).astype(np.uint8)

    return Image.fromarray(img_arr, mode="RGBA")


def generate_frame_texture(
    theme: VisualTheme,
    size: int = 1024,
    board_half: float = 4.0,
    frame_half: float = 4.65,
) -> Image.Image:
    """Create the outer beveled frame texture with engraved A-H and 1-8 coordinates."""
    grain = _grain_field(size, seed=4242, pattern="wood", freq_x=2.0, freq_y=12.0)
    c_a = np.array(theme.frame_color, dtype=np.float32)
    c_b = np.array(theme.frame_grain, dtype=np.float32)
    rgb = c_a[None, None, :] * grain[:, :, None] + c_b[None, None, :] * (1.0 - grain[:, :, None])

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    img = Image.fromarray(rgba, mode="RGBA")

    draw = ImageDraw.Draw(img)
    font_size = max(18, int(size * 0.025))
    font = _load_font(font_size)

    # Map world [-frame_half, +frame_half] to pixel [0, size].
    def world_to_px(w: float) -> float:
        return (w + frame_half) / (2.0 * frame_half) * size

    inner_min = world_to_px(-board_half)
    inner_max = world_to_px(board_half)
    mid_margin_pos = (inner_max + size) * 0.5
    mid_margin_neg = inner_min * 0.5

    # Draw subtle metallic inlay line around the inner perimeter.
    trim_rgb = tuple(int(c * 255) for c in theme.trim_color) + (210,)
    pad = 5
    draw.rectangle(
        [inner_min - pad, inner_min - pad, inner_max + pad, inner_max + pad],
        outline=trim_rgb,
        width=3,
    )

    def draw_centered_char(char: str, cx: float, cy: float, rotate_deg: int = 0) -> None:
        bbox = draw.textbbox((0, 0), char, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_box = 8
        glyph = Image.new("RGBA", (tw + pad_box * 2, th + pad_box * 2), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glyph)
        gdraw.text(
            (pad_box - bbox[0], pad_box - bbox[1]),
            char,
            font=font,
            fill=theme.coord_text_color,
        )
        if rotate_deg != 0:
            glyph = glyph.rotate(rotate_deg, expand=True, resample=Image.Resampling.BICUBIC)
        gx, gy = glyph.size
        img.alpha_composite(glyph, (int(round(cx - gx * 0.5)), int(round(cy - gy * 0.5))))

    files = "ABCDEFGH"
    for f in range(8):
        wx = (f - 3.5)
        px = world_to_px(wx)
        draw_centered_char(files[f], px, mid_margin_pos, 0)
        draw_centered_char(files[f], px, mid_margin_neg, 180)

    ranks = "12345678"
    for r in range(8):
        wz = (3.5 - r)
        py = world_to_px(wz)
        draw_centered_char(ranks[r], mid_margin_neg, py, 0)
        draw_centered_char(ranks[r], mid_margin_pos, py, 180)

    return img


def generate_solid_texture(color_rgb: tuple[float, float, float], size: int = 64) -> Image.Image:
    """Create a subtle micro-textured swatch for trays and trims."""
    rng = np.random.default_rng(99)
    noise = rng.normal(1.0, 0.025, (size, size, 1)).astype(np.float32)
    base = np.array(color_rgb, dtype=np.float32)[None, None, :] * 255.0
    rgb = np.clip(base * noise, 0, 255).astype(np.uint8)
    alpha = np.full((size, size, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([rgb, alpha], axis=2), mode="RGBA")
