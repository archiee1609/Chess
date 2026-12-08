"""Offscreen ModernGL integration tests for shaders, shadow map, HUD, and themes."""

import math
import chess
import moderngl
import numpy as np
import pygame

from chess3d.engine.ai import Difficulty
from chess3d.engine.game import GameState
from chess3d.graphics.camera import Camera
from chess3d.graphics.math3d import square_to_world
from chess3d.graphics.renderer import ChessRenderer, PieceVisual, RenderState
from chess3d.graphics.themes import THEMES
from chess3d.ui import ChessHUD, UIStateSnapshot


def test_offscreen_render_all_themes_and_hud():
    pygame.init()
    ctx = moderngl.create_standalone_context()
    try:
        w, h = 960, 600
        color_att = ctx.texture((w, h), 4)
        depth_att = ctx.depth_renderbuffer((w, h))
        fbo = ctx.framebuffer(color_attachments=[color_att], depth_attachment=depth_att)

        renderer = ChessRenderer(ctx, theme=THEMES[0])
        hud = ChessHUD(w, h)
        camera = Camera()
        camera.update(1.0)

        game = GameState()
        game.make_move(chess.E2, chess.E4)
        game.make_move(chess.E7, chess.E5)

        pieces = [
            PieceVisual(
                piece_type=p.piece_type,
                color=p.color,
                pos=square_to_world(sq),
                rot_y=0.0 if p.color == chess.WHITE else math.pi,
            )
            for sq, p in game.board.piece_map().items()
        ]
        state = RenderState(
            pieces=pieces,
            selected_square=chess.G1,
            hover_square=chess.F3,
            last_move_squares=(chess.E7, chess.E5),
            legal_quiet_squares=[chess.F3, chess.H3, chess.E2],
            legal_capture_squares=[],
        )

        snap = UIStateSnapshot(
            game=game,
            difficulty=Difficulty.MEDIUM,
            theme_index=0,
            show_hints=True,
            sound_enabled=True,
            auto_flip_pvp=False,
            ai_thinking=False,
            sidebar_open=True,
            show_help=False,
            promotion_pending=None,
            hover_square=chess.F3,
        )
        changed, hud_bytes = hud.render_if_needed(snap, (100, 100), force=True)
        assert changed and hud_bytes is not None
        renderer.upload_hud_bytes(w, h, hud_bytes)

        for idx, theme in enumerate(THEMES):
            renderer.set_theme(theme)
            renderer.render(fbo, w, h, camera, state, sidebar_w=316, draw_hud=True)
            assert ctx.error == "GL_NO_ERROR"

            raw = fbo.read(components=4)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
            assert float(arr[:, :, :3].std()) > 15.0, f"Theme {idx} rendered flat/blank image"

        renderer.release()
        fbo.release()
        color_att.release()
        depth_att.release()
    finally:
        ctx.release()
        pygame.quit()
