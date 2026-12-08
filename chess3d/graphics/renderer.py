"""ModernGL 3D renderer with shadow mapping, piece animations, highlights, and HUD composite."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import chess
import moderngl
import numpy as np
from PIL import Image

from chess3d.graphics.camera import Camera
from chess3d.graphics.math3d import (
    mat4_bytes,
    mat4_identity,
    mat4_look_at,
    mat4_ortho,
    mat4_trs,
    square_to_world,
)
from chess3d.graphics.meshes import (
    MeshData,
    build_all_piece_meshes,
    build_board_frame_mesh,
    build_board_surface_mesh,
    build_graveyard_tray_meshes,
    build_square_quad_mesh,
)
from chess3d.graphics.shaders import (
    BACKDROP_FRAGMENT,
    BACKDROP_VERTEX,
    HIGHLIGHT_FRAGMENT,
    HIGHLIGHT_VERTEX,
    HUD_FRAGMENT,
    HUD_VERTEX,
    SCENE_FRAGMENT,
    SCENE_VERTEX,
    SHADOW_FRAGMENT,
    SHADOW_VERTEX,
)
from chess3d.graphics.textures import (
    generate_board_texture,
    generate_frame_texture,
    generate_solid_texture,
)
from chess3d.graphics.themes import THEMES, VisualTheme


@dataclass(slots=True)
class PieceVisual:
    """Single 3D chess piece instance positioned in world space."""

    piece_type: chess.PieceType
    color: chess.Color
    pos: tuple[float, float, float]
    rot_y: float
    scale: float = 1.0
    alpha: float = 1.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(slots=True)
class RenderState:
    """Snapshot of board, piece instances, and square highlights for one rendered frame."""

    pieces: list[PieceVisual]
    selected_square: chess.Square | None = None
    hover_square: chess.Square | None = None
    last_move_squares: tuple[chess.Square, chess.Square] | None = None
    legal_quiet_squares: list[chess.Square] | None = None
    legal_capture_squares: list[chess.Square] | None = None
    check_square: chess.Square | None = None
    show_hints: bool = True


@dataclass(slots=True)
class _GPUMesh:
    vbo: moderngl.Buffer
    ibo: moderngl.Buffer
    scene_vao: moderngl.VertexArray
    shadow_vao: moderngl.VertexArray

    def release(self) -> None:
        self.scene_vao.release()
        self.shadow_vao.release()
        self.vbo.release()
        self.ibo.release()


def graveyard_slot_position(color: chess.Color, index: int) -> tuple[float, float, float]:
    """Compute world-space `(x, y, z)` on the left/right side tray for captured piece `index`."""
    # Captured White pieces rest on the left tray (-X); Black pieces on the right tray (+X).
    col = index // 8
    row = index % 8
    base_x = -5.55 if color == chess.WHITE else 5.55
    offset_x = (-0.36 if col == 0 else 0.36) if color == chess.WHITE else (0.36 if col == 0 else -0.36)
    z = (3.15 - row * 0.90) if color == chess.WHITE else (-3.15 + row * 0.90)
    return (base_x + offset_x, -0.185, z)


class ChessRenderer:
    """Owns all ModernGL GPU resources and renders the 3D chess scene + 2D HUD."""

    SHADOW_RES = 2048

    def __init__(
        self,
        ctx: moderngl.Context,
        theme: VisualTheme | None = None,
    ) -> None:
        self.ctx = ctx
        self.theme: VisualTheme = theme or THEMES[0]
        self._start_time = time.perf_counter()

        # Compile shader programs.
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VERTEX, fragment_shader=SHADOW_FRAGMENT)
        self.scene_prog = ctx.program(vertex_shader=SCENE_VERTEX, fragment_shader=SCENE_FRAGMENT)
        self.hl_prog = ctx.program(vertex_shader=HIGHLIGHT_VERTEX, fragment_shader=HIGHLIGHT_FRAGMENT)
        self.bg_prog = ctx.program(vertex_shader=BACKDROP_VERTEX, fragment_shader=BACKDROP_FRAGMENT)
        self.hud_prog = ctx.program(vertex_shader=HUD_VERTEX, fragment_shader=HUD_FRAGMENT)

        # Shadow map depth texture & FBO.
        self.shadow_depth = ctx.depth_texture((self.SHADOW_RES, self.SHADOW_RES))
        self.shadow_depth.compare_func = ""
        self.shadow_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_depth.repeat_x = False
        self.shadow_depth.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_depth)

        # Light view-projection matrix covering board + side trays.
        self.light_dir = np.array([-0.42, 0.82, 0.39], dtype=np.float32)
        light_eye = self.light_dir * 16.0
        light_view = mat4_look_at(light_eye, np.array([0.0, 0.0, 0.0], dtype=np.float32))
        light_proj = mat4_ortho(-8.2, 8.2, -7.2, 7.2, 2.0, 34.0)
        self.light_vp = (light_proj @ light_view).astype(np.float32)

        # Build GPU meshes.
        self.piece_meshes: dict[chess.PieceType, _GPUMesh] = {
            ptype: self._upload_mesh(mdata)
            for ptype, mdata in build_all_piece_meshes().items()
        }
        self.board_mesh = self._upload_mesh(build_board_surface_mesh())
        self.frame_mesh = self._upload_mesh(build_board_frame_mesh())
        left_frame, left_felt = build_graveyard_tray_meshes(-5.55)
        right_frame, right_felt = build_graveyard_tray_meshes(5.55)
        self.tray_frame_meshes = [self._upload_mesh(left_frame), self._upload_mesh(right_frame)]
        self.tray_felt_meshes = [self._upload_mesh(left_felt), self._upload_mesh(right_felt)]

        # Highlight square quad VAO.
        hl_data = build_square_quad_mesh(0.95)
        self._hl_vbo = ctx.buffer(hl_data.vertices.tobytes())
        self._hl_ibo = ctx.buffer(hl_data.indices.tobytes())
        self._hl_vao = ctx.vertex_array(
            self.hl_prog,
            [(self._hl_vbo, "3f 12x 2f", "in_pos", "in_uv")],
            index_buffer=self._hl_ibo,
        )

        # Backdrop fullscreen quad.
        bg_verts = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        quad_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        self._bg_vbo = ctx.buffer(bg_verts.tobytes())
        self._quad_ibo = ctx.buffer(quad_idx.tobytes())
        self._bg_vao = ctx.vertex_array(
            self.bg_prog,
            [(self._bg_vbo, "2f", "in_pos")],
            index_buffer=self._quad_ibo,
        )

        # HUD quad (`v=0` at top `y=+1`, `v=1` at bottom `y=-1` matching pygame byte order).
        hud_verts = np.array(
            [
                -1.0, -1.0, 0.0, 1.0,
                1.0, -1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 0.0,
                -1.0, 1.0, 0.0, 0.0,
            ],
            dtype=np.float32,
        )
        self._hud_vbo = ctx.buffer(hud_verts.tobytes())
        self._hud_vao = ctx.vertex_array(
            self.hud_prog,
            [(self._hud_vbo, "2f 2f", "in_pos", "in_uv")],
            index_buffer=self._quad_ibo,
        )
        self._hud_tex: moderngl.Texture | None = None
        self._hud_size: tuple[int, int] = (0, 0)

        # Theme textures.
        self.board_tex: moderngl.Texture | None = None
        self.frame_tex: moderngl.Texture | None = None
        self.felt_tex: moderngl.Texture | None = None
        self.set_theme(self.theme)

    def _upload_mesh(self, mesh: MeshData) -> _GPUMesh:
        vbo = self.ctx.buffer(np.ascontiguousarray(mesh.vertices, dtype=np.float32).tobytes())
        ibo = self.ctx.buffer(np.ascontiguousarray(mesh.indices, dtype=np.uint32).tobytes())
        scene_vao = self.ctx.vertex_array(
            self.scene_prog,
            [(vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")],
            index_buffer=ibo,
        )
        shadow_vao = self.ctx.vertex_array(
            self.shadow_prog,
            [(vbo, "3f 20x", "in_pos")],
            index_buffer=ibo,
        )
        return _GPUMesh(vbo=vbo, ibo=ibo, scene_vao=scene_vao, shadow_vao=shadow_vao)

    def _image_to_texture(self, image: Image.Image, mipmap: bool = True) -> moderngl.Texture:
        rgba = image.convert("RGBA")
        tex = self.ctx.texture(rgba.size, 4, rgba.tobytes())
        if mipmap:
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.anisotropy = min(8.0, float(self.ctx.info.get("GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT", 1.0)))
        else:
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def set_theme(self, theme: VisualTheme) -> None:
        """Rebuild procedural board/frame/felt textures for the selected visual theme."""
        self.theme = theme
        for old in (self.board_tex, self.frame_tex, self.felt_tex):
            if old is not None:
                old.release()
        self.board_tex = self._image_to_texture(generate_board_texture(theme, size=1024))
        self.frame_tex = self._image_to_texture(generate_frame_texture(theme, size=1024))
        self.felt_tex = self._image_to_texture(generate_solid_texture(theme.tray_felt_color))

    def upload_hud_bytes(self, width: int, height: int, rgba_bytes: bytes) -> None:
        """Update the GPU HUD texture from an RGBA byte buffer of size `(width, height)`."""
        if self._hud_tex is None or self._hud_size != (width, height):
            if self._hud_tex is not None:
                self._hud_tex.release()
            self._hud_tex = self.ctx.texture((width, height), 4, rgba_bytes)
            self._hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._hud_size = (width, height)
        else:
            self._hud_tex.write(rgba_bytes)

    def _render_shadow_pass(self, pieces: list[PieceVisual]) -> None:
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "front"  # Helps eliminate self-shadow acne on curved pieces.
        self.shadow_prog["u_light_vp"].write(mat4_bytes(self.light_vp))

        ident = mat4_bytes(mat4_identity())
        self.shadow_prog["u_model"].write(ident)
        self.board_mesh.shadow_vao.render()
        self.frame_mesh.shadow_vao.render()
        for m in self.tray_frame_meshes:
            m.shadow_vao.render()

        for piece in pieces:
            if piece.alpha < 0.2:
                continue
            model = mat4_trs(piece.pos, piece.rot_y, piece.scale)
            self.shadow_prog["u_model"].write(mat4_bytes(model))
            self.piece_meshes[piece.piece_type].shadow_vao.render()

        self.ctx.cull_face = "back"

    def _draw_highlights(self, state: RenderState, view_b: bytes, proj_b: bytes) -> None:
        self.ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST)
        self.ctx.depth_mask = False
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.hl_prog["u_view"].write(view_b)
        self.hl_prog["u_proj"].write(proj_b)

        pulse = 0.5 + 0.5 * math.sin((time.perf_counter() - self._start_time) * 5.0)
        self.hl_prog["u_pulse"].value = pulse

        def draw_sq(sq: chess.Square, kind: int, color: tuple[float, float, float, float], y_off: float) -> None:
            wx, _, wz = square_to_world(sq)
            model = mat4_trs((wx, y_off, wz), 0.0, 1.0)
            self.hl_prog["u_model"].write(mat4_bytes(model))
            self.hl_prog["u_kind"].value = kind
            self.hl_prog["u_color"].value = color
            self._hl_vao.render()

        if state.last_move_squares is not None:
            for sq in state.last_move_squares:
                draw_sq(sq, 0, (0.95, 0.76, 0.25, 0.60), 0.0025)

        if state.check_square is not None:
            draw_sq(state.check_square, 3, (0.95, 0.14, 0.16, 0.92), 0.0032)

        if state.selected_square is not None:
            draw_sq(state.selected_square, 0, (0.24, 0.80, 0.95, 0.82), 0.0038)

        if state.show_hints:
            for sq in state.legal_quiet_squares or ():
                draw_sq(sq, 1, (0.24, 0.88, 0.56, 0.88), 0.0044)
            for sq in state.legal_capture_squares or ():
                draw_sq(sq, 2, (0.98, 0.34, 0.26, 0.92), 0.0046)

        if state.hover_square is not None:
            draw_sq(state.hover_square, 4, (1.0, 1.0, 1.0, 0.82), 0.0052)

        self.ctx.depth_mask = True

    def render(
        self,
        target_fbo: moderngl.Framebuffer,
        viewport_w: int,
        viewport_h: int,
        camera: Camera,
        state: RenderState,
        sidebar_w: int = 0,
        draw_hud: bool = True,
    ) -> None:
        """Render shadow pass, 3D studio backdrop, board, pieces, highlights, and HUD."""
        self._render_shadow_pass(state.pieces)

        target_fbo.use()
        self.ctx.viewport = (0, 0, viewport_w, viewport_h)
        target_fbo.clear(0.04, 0.05, 0.07, 1.0, depth=1.0)

        # 1. Backdrop gradient (depth write disabled).
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self.bg_prog["u_bg_top"].value = self.theme.bg_top
        self.bg_prog["u_bg_bottom"].value = self.theme.bg_bottom
        self._bg_vao.render()

        # 2. Lit 3D board, frame, trays, and pieces.
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "back"
        view = camera.view_matrix()
        proj = camera.projection_matrix(viewport_w, viewport_h, sidebar_w=sidebar_w)
        view_b = mat4_bytes(view)
        proj_b = mat4_bytes(proj)
        ident_b = mat4_bytes(mat4_identity())

        self.scene_prog["u_view"].write(view_b)
        self.scene_prog["u_proj"].write(proj_b)
        self.scene_prog["u_light_vp"].write(mat4_bytes(self.light_vp))
        self.scene_prog["u_cam_pos"].value = tuple(float(v) for v in camera.position())
        self.scene_prog["u_light_dir"].value = tuple(float(v) for v in self.light_dir)
        self.scene_prog["u_tex"].value = 0
        self.scene_prog["u_shadow_map"].value = 1
        self.shadow_depth.use(location=1)

        # Board 8x8 surface.
        self.board_tex.use(location=0)
        self.scene_prog["u_model"].write(ident_b)
        self.scene_prog["u_use_tex"].value = 1
        self.scene_prog["u_color"].value = (1.0, 1.0, 1.0)
        self.scene_prog["u_emissive"].value = (0.0, 0.0, 0.0)
        self.scene_prog["u_spec_strength"].value = self.theme.board_spec
        self.scene_prog["u_shininess"].value = self.theme.board_shininess
        self.scene_prog["u_rim_strength"].value = 0.04
        self.scene_prog["u_alpha"].value = 1.0
        self.board_mesh.scene_vao.render()

        # Frame + coordinates.
        self.frame_tex.use(location=0)
        self.scene_prog["u_spec_strength"].value = 0.25
        self.scene_prog["u_shininess"].value = 28.0
        self.frame_mesh.scene_vao.render()
        for m in self.tray_frame_meshes:
            m.scene_vao.render()

        # Felt inserts on side trays.
        self.felt_tex.use(location=0)
        self.scene_prog["u_spec_strength"].value = 0.04
        self.scene_prog["u_shininess"].value = 8.0
        for m in self.tray_felt_meshes:
            m.scene_vao.render()

        # 3. Translucent square highlights before solid pieces so bases sit cleanly atop them.
        self._draw_highlights(state, view_b, proj_b)

        # 4. Chess pieces (opaque first, then any fading captured pieces).
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.scene_prog["u_use_tex"].value = 0

        opaque = [p for p in state.pieces if p.alpha >= 0.99]
        translucent = [p for p in state.pieces if p.alpha < 0.99]

        for group, is_blend in ((opaque, False), (translucent, True)):
            if not group:
                continue
            if is_blend:
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            else:
                self.ctx.disable(moderngl.BLEND)

            for piece in group:
                is_white = piece.color == chess.WHITE
                self.scene_prog["u_color"].value = (
                    self.theme.white_piece_color if is_white else self.theme.black_piece_color
                )
                self.scene_prog["u_spec_strength"].value = (
                    self.theme.white_spec if is_white else self.theme.black_spec
                )
                self.scene_prog["u_shininess"].value = (
                    self.theme.white_shininess if is_white else self.theme.black_shininess
                )
                self.scene_prog["u_rim_strength"].value = 0.14 if is_white else 0.28
                self.scene_prog["u_emissive"].value = piece.emissive
                self.scene_prog["u_alpha"].value = piece.alpha

                model = mat4_trs(piece.pos, piece.rot_y, piece.scale)
                self.scene_prog["u_model"].write(mat4_bytes(model))
                self.piece_meshes[piece.piece_type].scene_vao.render()

        # 5. 2D HUD overlay composite.
        if draw_hud and self._hud_tex is not None:
            self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._hud_tex.use(location=0)
            self.hud_prog["u_hud_tex"].value = 0
            self._hud_vao.render()

    def release(self) -> None:
        """Free GPU buffers, textures, and shader programs."""
        for mesh in self.piece_meshes.values():
            mesh.release()
        self.board_mesh.release()
        self.frame_mesh.release()
        for m in self.tray_frame_meshes + self.tray_felt_meshes:
            m.release()
        for obj in (
            self._hl_vao,
            self._hl_vbo,
            self._hl_ibo,
            self._bg_vao,
            self._bg_vbo,
            self._quad_ibo,
            self._hud_vao,
            self._hud_vbo,
            self.shadow_fbo,
            self.shadow_depth,
            self.board_tex,
            self.frame_tex,
            self.felt_tex,
            self._hud_tex,
            self.shadow_prog,
            self.scene_prog,
            self.hl_prog,
            self.bg_prog,
            self.hud_prog,
        ):
            if obj is not None:
                obj.release()
